use super::*;
use crate::db::package::{Declarations, Existing};
use coordinode_core::schema::definition::{PropertyDef, PropertyType, SchemaMode};
use coordinode_query::executor::runner::CatalogObject;

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    (db, dir)
}

fn user_definition() -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_property(PropertyDef::new("email", PropertyType::String));
    schema.add_property(PropertyDef::new("age", PropertyType::Int));
    schema
}

fn declare(name: &str, property: &str, kind: ConstraintKind) -> ConstraintDeclaration {
    ConstraintDeclaration {
        name: Some(name.into()),
        label: "User".into(),
        properties: vec![property.into()],
        kind,
        if_not_exists: false,
        wait: None,
        on_duplicate_rename: None,
        scope: None,
    }
}

/// A property type may nest arrays up to the engine's bound and not one
/// deeper, on a label and on an edge type: the deeper definition is refused
/// before anything is published, so no type past the bound is stored.
#[test]
fn a_definition_nesting_arrays_past_the_bound_is_refused() {
    use coordinode_core::schema::definition::{EdgeTypeSchema, MAX_ARRAY_NESTING};
    let (db, _dir) = open();
    let nested = |depth| PropertyType::in_arrays(PropertyType::Int, depth);

    let mut fits = LabelSchema::new_node_id("Grid");
    fits.add_property(PropertyDef::new("cells", nested(MAX_ARRAY_NESTING)));
    db.define_label(fits).expect("nesting at the bound");

    let mut deep = LabelSchema::new_node_id("Deep");
    deep.add_property(PropertyDef::new("cells", nested(MAX_ARRAY_NESTING + 1)));
    let refused = db.define_label(deep).expect_err("one past the bound");
    assert!(
        matches!(&refused, DatabaseError::CatalogRefused(m) if m.contains("cells")),
        "{refused:?}"
    );

    let mut edge = EdgeTypeSchema::new("LINKS");
    edge.add_property(PropertyDef::new("path", nested(MAX_ARRAY_NESTING + 1)));
    let refused = db.define_edge_type(edge).expect_err("one past the bound");
    assert!(
        matches!(&refused, DatabaseError::CatalogRefused(m) if m.contains("path")),
        "{refused:?}"
    );
    assert!(
        db.label_schemas()
            .expect("labels")
            .iter()
            .all(|l| l.name != "Deep"),
        "nothing of the refused definition was stored"
    );
}

fn constraint_names(db: &Database) -> Vec<String> {
    db.constraints()
        .expect("list constraints")
        .into_iter()
        .map(|c| c.constraint.name)
        .collect()
}

/// A created uniqueness constraint is listed active, bound to the index it
/// owns; dropping it removes both, and a second drop finds nothing.
#[test]
fn a_constraint_is_listed_with_its_index_and_dropped_with_it() {
    let (db, _dir) = open();
    db.define_label(user_definition()).expect("define");

    let created = db
        .create_constraint(declare("user_email", "email", ConstraintKind::Unique))
        .expect("create");
    assert_eq!(created.label, "User");
    assert_eq!(created.constraint.state, ConstraintState::Active);
    assert_eq!(created.backing_index.as_deref(), Some("user_email"));
    assert_eq!(db.constraints().expect("list"), vec![created]);

    let not_null = db
        .create_constraint(declare("user_age", "age", ConstraintKind::NotNull))
        .expect("create NOT NULL");
    assert_eq!(not_null.backing_index, None, "NOT NULL owns no index");

    assert!(db.drop_constraint("user_email", false).expect("drop"));
    assert_eq!(constraint_names(&db), vec!["user_age".to_string()]);
    assert!(
        db.index_registry.get("user_email").is_none(),
        "the owned index goes with the constraint"
    );
    assert!(matches!(
        db.drop_constraint("user_email", false).unwrap_err(),
        DatabaseError::CatalogObjectMissing {
            object: CatalogObject::Constraint,
            ..
        }
    ));
    assert!(!db.drop_constraint("user_email", true).expect("IF EXISTS"));
}

/// Replacing a label's type facts keeps every constraint it has, with its
/// state and the exact index it owns, at the next revision.
#[test]
fn replacing_a_definition_keeps_its_constraints_and_their_indexes() {
    let (db, _dir) = open();
    let first = db.define_label(user_definition()).expect("define");
    db.create_constraint(declare("user_email", "email", ConstraintKind::Unique))
        .expect("unique");
    db.create_constraint(declare("user_age", "age", ConstraintKind::NotNull))
        .expect("not null");
    let before = db.constraints().expect("list");

    let mut replacement = user_definition();
    replacement.add_property(PropertyDef::new("bio", PropertyType::String));
    let revision = db.create_label_schema(replacement).expect("replace");

    assert!(revision > first);
    assert_eq!(db.constraints().expect("list"), before);
    let schema = db
        .label_schemas()
        .expect("labels")
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User");
    assert!(schema.get_property("bio").is_some());
    assert_eq!(schema.schema_revision, revision);
}

/// A definition equal to the label's current one publishes nothing: the call
/// returns the current revision and the catalog keeps it as the current one,
/// constraints included. Declaring the same schema on every open must not
/// grow the catalog by a revision each time.
#[test]
fn an_identical_label_definition_publishes_nothing() {
    let (db, _dir) = open();
    let first = db.create_label_schema(user_definition()).expect("define");
    db.create_constraint(declare("user_age", "age", ConstraintKind::NotNull))
        .expect("not null");
    let with_constraint = db
        .label_schemas()
        .expect("labels")
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User");
    assert!(with_constraint.schema_revision > first);

    let again = db
        .create_label_schema(user_definition())
        .expect("declare again");

    assert_eq!(again, with_constraint.schema_revision, "no new revision");
    let schema = db
        .label_schemas()
        .expect("labels")
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User");
    assert_eq!(
        schema, with_constraint,
        "the stored definition is untouched"
    );
}

/// The same for an edge type: an equal definition returns the current
/// revision and publishes none.
#[test]
fn an_identical_edge_type_definition_publishes_nothing() {
    let (db, _dir) = open();
    let mut knows = EdgeTypeSchema::new("KNOWS");
    knows.add_property(PropertyDef::new("since", PropertyType::Int));
    let first = db.create_edge_type_schema(knows.clone()).expect("define");

    let again = db.create_edge_type_schema(knows).expect("declare again");

    assert_eq!(again, first, "no new revision");
    let stored = db
        .edge_type_schemas()
        .expect("edge types")
        .into_iter()
        .find(|s| s.name == "KNOWS")
        .expect("KNOWS");
    assert_eq!(stored.schema_revision, first);
}

/// A catalog change made through the API holds its staging and index work to
/// the same memory limit a statement making it would: the session's query
/// memory limit. Without one, the parts a change of what a type implies
/// proposes and the definitions it walks were held to no bound at all.
#[test]
fn a_catalog_change_is_held_to_the_query_memory_limit() {
    let (mut db, _dir) = open();
    db.set_query_memory_limit(48 << 20).expect("limit");
    let txn = db.begin_catalog_txn();
    let budget = txn.write_budget().expect("a catalog change has a budget");
    assert_eq!(budget.memory_limit(), 48 << 20);
}

/// A definition replaced while a constraint is created concurrently does not
/// publish over it: the replacement read the definition the constraint's
/// commit changed, so its own commit is refused and the constraint stays.
#[test]
fn a_replacement_racing_a_constraint_creation_does_not_lose_it() {
    let (db, _dir) = open();
    db.define_label(user_definition()).expect("define");

    let mut txn = db.begin_catalog_txn();
    let mut replacement = user_definition();
    replacement.add_property(PropertyDef::new("nick", PropertyType::String));
    let staged = db
        .stage_declarations(
            &mut txn,
            &Declarations {
                labels: vec![(replacement, Existing::Replace)],
                ..Declarations::default()
            },
        )
        .expect("stage the replacement");
    // NOT NULL: a uniqueness constraint's backfill would wait for the staged
    // transaction above to end, which is the point of that wait.
    db.create_constraint(declare("user_age", "age", ConstraintKind::NotNull))
        .expect("the concurrent constraint commits first");

    assert!(matches!(
        db.finish_publication(txn, staged).unwrap_err(),
        DatabaseError::TransactionConflict {
            transaction: None,
            ..
        }
    ));
    assert_eq!(constraint_names(&db), vec!["user_age".to_string()]);
}

/// The reverse race: a constraint dropped while a replacement that read it
/// is in flight is not brought back by that replacement.
#[test]
fn a_replacement_racing_a_constraint_drop_does_not_bring_it_back() {
    let (db, _dir) = open();
    db.define_label(user_definition()).expect("define");
    db.create_constraint(declare("user_age", "age", ConstraintKind::NotNull))
        .expect("create");

    let mut txn = db.begin_catalog_txn();
    let mut replacement = user_definition();
    replacement.add_property(PropertyDef::new("nick", PropertyType::String));
    let staged = db
        .stage_declarations(
            &mut txn,
            &Declarations {
                labels: vec![(replacement, Existing::Replace)],
                ..Declarations::default()
            },
        )
        .expect("stage the replacement");
    assert_eq!(
        staged.objects[0].disposition,
        super::super::Disposition::Changed,
        "the replacement is staged over the definition carrying the constraint"
    );
    assert!(db.drop_constraint("user_age", false).expect("drop"));

    assert!(matches!(
        db.finish_publication(txn, staged).unwrap_err(),
        DatabaseError::TransactionConflict {
            transaction: None,
            ..
        }
    ));
    assert!(constraint_names(&db).is_empty());
}

/// A replacement a kept constraint cannot hold under is refused as a whole:
/// the previous definition and its constraints stay as they were.
#[test]
fn a_replacement_its_constraints_cannot_hold_under_is_refused_atomically() {
    let (db, _dir) = open();
    db.define_label(user_definition()).expect("define");
    db.create_constraint(declare(
        "user_email_type",
        "email",
        ConstraintKind::Type(PropertyType::String),
    ))
    .expect("type constraint");
    let user = |db: &Database| {
        db.label_schemas()
            .expect("labels")
            .into_iter()
            .find(|s| s.name == "User")
            .expect("User")
    };
    let before_schema = user(&db);
    let before = db.constraints().expect("list");

    let mut replacement = user_definition();
    replacement.add_property(PropertyDef::new("email", PropertyType::Int));
    assert!(matches!(
        db.create_label_schema(replacement).unwrap_err(),
        DatabaseError::CatalogRefused(_)
    ));

    assert_eq!(user(&db), before_schema);
    assert_eq!(db.constraints().expect("list"), before);
}

/// A replacement the stored nodes break is not put in force, and the
/// previous definition with its constraints stays. Its candidate was
/// published and withdrawn, two revisions carrying the same rules.
#[test]
fn a_replacement_stored_nodes_break_leaves_the_previous_definition() {
    let (mut db, _dir) = open();
    db.define_label(user_definition()).expect("define");
    db.create_constraint(declare("user_email", "email", ConstraintKind::Unique))
        .expect("unique");
    db.execute_cypher("CREATE (:User {email: 'a@x'})")
        .expect("a node without an age");
    let before_schema = db
        .label_schemas()
        .expect("labels")
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User");
    let before = db.constraints().expect("list");

    let mut replacement = user_definition();
    replacement.add_property(PropertyDef::new("age", PropertyType::Int).not_null());
    let refused = db.create_label_schema(replacement).unwrap_err();
    assert!(
        matches!(refused, DatabaseError::SchemaViolation(_)),
        "{refused:?}"
    );

    let mut after_schema = db
        .label_schemas()
        .expect("labels")
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User");
    assert!(after_schema.schema_revision > before_schema.schema_revision);
    after_schema.schema_revision = before_schema.schema_revision;
    assert_eq!(after_schema, before_schema, "the same rules are in force");
    assert_eq!(db.constraints().expect("list"), before);
}

/// A type definition never declares a constraint, and defining a label twice
/// is refused rather than replacing the first.
#[test]
fn a_definition_carrying_constraints_or_defined_twice_is_refused() {
    let (db, _dir) = open();

    let mut carrying = user_definition();
    carrying.add_constraint(NodeConstraint {
        name: "smuggled".into(),
        properties: vec!["email".into()],
        kind: ConstraintKind::Unique,
        state: ConstraintState::Active,
        scope: None,
    });
    assert!(matches!(
        db.create_label_schema(carrying).unwrap_err(),
        DatabaseError::CatalogRefused(_)
    ));
    assert!(
        db.label_schemas().expect("labels").is_empty(),
        "neither refused definition was published"
    );

    db.define_label(user_definition()).expect("define");
    assert!(matches!(
        db.define_label(user_definition()).unwrap_err(),
        DatabaseError::CatalogObjectExists {
            object: CatalogObject::Label,
            ..
        }
    ));
}

/// A constraint that could never hold under the label's definition is
/// refused at creation, through the same check a replacement runs.
#[test]
fn a_constraint_the_definition_contradicts_is_refused() {
    let (db, _dir) = open();
    db.define_label(user_definition()).expect("define");
    assert!(matches!(
        db.create_constraint(declare(
            "user_age_type",
            "age",
            ConstraintKind::Type(PropertyType::String),
        ))
        .unwrap_err(),
        DatabaseError::CatalogRefused(_)
    ));
    assert!(constraint_names(&db).is_empty());
}

/// Defining an edge type the catalog already knows is refused.
#[test]
fn an_edge_type_is_defined_once() {
    let (db, _dir) = open();
    db.define_edge_type(EdgeTypeSchema::new("KNOWS"))
        .expect("define");
    assert!(matches!(
        db.define_edge_type(EdgeTypeSchema::new("KNOWS"))
            .unwrap_err(),
        DatabaseError::CatalogObjectExists {
            object: CatalogObject::EdgeType,
            ..
        }
    ));
    assert_eq!(
        db.edge_type_names().expect("names"),
        vec!["KNOWS".to_string()]
    );
}

/// What identifies an edge is fixed when its type is created: a replacement
/// naming another discriminator, or none, is refused and the published one
/// stays; a replacement keeping it is accepted. A temporal definition handed
/// over unresolved is resolved by the catalog to the start-identified
/// shorthand. One handed over resolved is held to its properties as they are
/// then, not as they were when it was resolved.
#[test]
fn a_replacement_cannot_change_what_identifies_an_edge() {
    let (db, _dir) = open();
    let knows = |discriminator: Option<&str>| {
        let mut schema = EdgeTypeSchema::new("KNOWS");
        schema.add_property(PropertyDef::new("context", PropertyType::String).not_null());
        schema.add_property(PropertyDef::new("kind", PropertyType::String).not_null());
        schema.resolve_identity(discriminator).expect("resolve");
        schema
    };
    db.create_edge_type_schema(knows(Some("context")))
        .expect("define");

    for other in [Some("kind"), None] {
        let error = db.create_edge_type_schema(knows(other)).unwrap_err();
        assert!(
            matches!(error, DatabaseError::CatalogRefused(ref why)
                if why.contains("fixed when it is created")),
            "{other:?}"
        );
    }
    db.create_edge_type_schema(knows(Some("context")))
        .expect("same identity");
    let stored = db.edge_type_schemas().expect("types");
    assert_eq!(
        stored[0].discriminator().map(|d| d.column.as_str()),
        Some("context")
    );

    let mut works_at = EdgeTypeSchema::new("WORKS_AT");
    works_at.set_temporal(true);
    db.define_edge_type(works_at).expect("unresolved temporal");
    let works_at = db
        .edge_type_schemas()
        .expect("types")
        .into_iter()
        .find(|s| s.name == "WORKS_AT")
        .expect("defined");
    assert!(works_at.is_start_identified());
    // The shorthand declares no start and is published again as it is, with
    // another property too.
    let mut with_role = works_at.clone();
    with_role.add_property(PropertyDef::new("role", PropertyType::String));
    db.create_edge_type_schema(with_role)
        .expect("the shorthand stands");

    // A definition identified by BINARY is published as declared, and a
    // property beside its discriminator can change.
    let mut asserts = EdgeTypeSchema::new("ASSERTS");
    asserts.set_temporal(true);
    asserts.add_property(PropertyDef::new("fact_id", PropertyType::Binary).not_null());
    asserts.add_property(PropertyDef::new("valid_to", PropertyType::Timestamp));
    asserts.resolve_identity(Some("fact_id")).expect("resolve");
    db.create_edge_type_schema(asserts).expect("define");
    let stored = |name: &str| {
        db.edge_type_schemas()
            .expect("types")
            .into_iter()
            .find(|s| s.name == name)
            .expect("defined")
    };
    let mut noted = stored("ASSERTS");
    noted.add_property(PropertyDef::new("note", PropertyType::String));
    db.create_edge_type_schema(noted).expect("same identity");
    let published = stored("ASSERTS");
    assert_eq!(
        published
            .discriminator()
            .map(|d| (d.column.as_str(), &d.value_type)),
        Some(("fact_id", &PropertyType::Binary))
    );

    // The properties of a resolved definition changed under its identity:
    // refused, the published definition and its revision as they were.
    type Change = fn(&mut EdgeTypeSchema);
    let changes: [(Change, &str); 4] = [
        (
            |s| {
                s.remove_property("fact_id");
            },
            "does not declare",
        ),
        (
            |s| s.add_property(PropertyDef::new("fact_id", PropertyType::Binary)),
            "NOT NULL",
        ),
        (
            |s| s.add_property(PropertyDef::new("fact_id", PropertyType::String).not_null()),
            "another type",
        ),
        (
            |s| s.add_property(PropertyDef::new("valid_to", PropertyType::Binary)),
            "'valid_to' is a TIMESTAMP",
        ),
    ];
    for (change, why) in changes {
        let mut changed = published.clone();
        change(&mut changed);
        // A type new to the catalog is held to it as a replacement is.
        let mut other = changed.clone();
        other.name = "OTHER".into();
        for refused in [
            db.create_edge_type_schema(changed).unwrap_err(),
            db.define_edge_type(other).unwrap_err(),
        ] {
            assert!(
                matches!(&refused, DatabaseError::CatalogRefused(m) if m.contains(why)),
                "{why}: {refused:?}"
            );
        }
        assert_eq!(stored("ASSERTS"), published, "{why}");
        assert!(
            !db.edge_type_names()
                .expect("names")
                .contains(&"OTHER".to_string()),
            "{why}"
        );
    }
}
