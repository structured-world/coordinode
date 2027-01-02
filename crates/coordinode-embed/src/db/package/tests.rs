use core::time::Duration;

use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, EdgeTypeSchema, LabelSchema, PropertyDef, PropertyType,
    SchemaMode,
};
use coordinode_query::executor::runner::CatalogObject;

use super::{
    Disposition, EdgeTypeDeclaration, Intent, LabelDeclaration, MAX_SCHEMA_PACKAGE_DECLARATIONS,
    PackageConstraint, Readiness, SchemaPackage,
};
use crate::db::{Database, DatabaseError};

mod implied;

const WAIT: Duration = Duration::from_secs(30);

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    (db, dir)
}

/// Run `change`, a proved one, beside a commit held in flight: it is
/// answered once its proof puts it in force, and not only once a view holds
/// it, which that commit keeps from happening.
fn put_in_force_beside(db: &Database, change: &str) {
    let options = crate::db::StatementOptions {
        read_concern: Some(coordinode_core::txn::read_concern::ReadConcern {
            readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
            ..Default::default()
        }),
        ..Default::default()
    };
    let changed = db
        .execute_cypher_shared_with(change, None, None, &options)
        .expect(change);
    assert_eq!(
        changed.rows[0].get("operation"),
        Some(&coordinode_core::graph::types::Value::Null),
        "in force, not still being proved: {:?}",
        changed.rows
    );
}

fn user(extra: Option<&str>) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_property(PropertyDef::new("email", PropertyType::String));
    schema.add_property(PropertyDef::new("handle", PropertyType::String));
    if let Some(name) = extra {
        schema.add_property(PropertyDef::new(name, PropertyType::Int));
    }
    schema
}

fn constraint(name: &str, property: &str, kind: ConstraintKind) -> PackageConstraint {
    PackageConstraint {
        name: Some(name.into()),
        label: "User".into(),
        properties: vec![property.into()],
        kind,
        scope: None,
        on_duplicate_rename: None,
    }
}

/// A label, an edge type and two uniqueness constraints on the label, the
/// shape a host declares at every open.
fn package() -> SchemaPackage {
    SchemaPackage {
        // Constraints first: a constraint finds its label in the package
        // whatever the declaration order.
        constraints: vec![
            constraint("user_email", "email", ConstraintKind::Unique),
            constraint("user_handle", "handle", ConstraintKind::Unique),
        ],
        labels: vec![LabelDeclaration {
            schema: user(None),
            intent: Intent::Ensure,
        }],
        edge_types: vec![EdgeTypeDeclaration {
            schema: EdgeTypeSchema::new("FOLLOWS"),
            intent: Intent::Ensure,
        }],
    }
}

/// A fresh package publishes everything in one commit: one revision of the
/// label carrying both of its new constraints, each validating with its
/// build started, all ready after the wait.
#[test]
fn a_fresh_package_publishes_every_declaration_in_one_revision() {
    let (db, _dir) = open();
    let published = db.publish_schema(package()).expect("publish");
    assert!(published.committed);
    let dispositions: Vec<_> = published
        .objects
        .iter()
        .map(|o| (o.object, o.name.as_str(), o.disposition, o.revision))
        .collect();
    assert_eq!(
        dispositions,
        vec![
            (CatalogObject::Label, "User", Disposition::Created, 1),
            (CatalogObject::EdgeType, "FOLLOWS", Disposition::Created, 1),
            (
                CatalogObject::Constraint,
                "user_email",
                Disposition::Created,
                1
            ),
            (
                CatalogObject::Constraint,
                "user_handle",
                Disposition::Created,
                1
            ),
        ]
    );
    for object in &published.objects[2..] {
        assert_eq!(object.state, Some(ConstraintState::Validating));
        assert!(object.operation.is_some(), "{object:?}");
    }

    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
    let schema = db
        .label_schemas()
        .unwrap()
        .into_iter()
        .find(|s| s.name == "User")
        .unwrap();
    // Acceptance is one revision; each build activates its constraint in a
    // revision of its own.
    assert_eq!(schema.schema_revision, 3, "each build activates its own");
    assert!(
        schema
            .constraints()
            .iter()
            .all(|c| c.state == ConstraintState::Active)
    );
    assert_eq!(db.edge_type_schemas().unwrap().len(), 1);
}

/// The same package again changes nothing: no commit, no revision, no
/// build. Every object is reported retained with its current revision and
/// state.
#[test]
fn an_unchanged_package_commits_nothing() {
    let (db, _dir) = open();
    let first = db.publish_schema(package()).expect("publish");
    db.await_schema(&first, WAIT).expect("await");
    let builds = db.index_build_status().unwrap().len();

    let again = db.publish_schema(package()).expect("publish again");
    assert!(!again.committed);
    assert!(
        again
            .objects
            .iter()
            .all(|o| o.disposition == Disposition::Retained),
        "{again:?}"
    );
    let revisions: Vec<_> = again.objects.iter().map(|o| o.revision).collect();
    assert_eq!(revisions, vec![3, 1, 3, 3]);
    assert!(
        again.objects[2..]
            .iter()
            .all(|o| o.state == Some(ConstraintState::Active))
    );
    assert_eq!(db.index_build_status().unwrap().len(), builds);
    assert!(db.await_schema(&again, WAIT).unwrap().all_ready());
}

/// A declaration differing from the definition in place, without asking
/// for the change, refuses the whole package: the new edge type it also
/// declares is not published either.
#[test]
fn a_differing_declaration_refuses_the_whole_package() {
    let (db, _dir) = open();
    db.publish_schema(package()).expect("publish");

    let mut changed = package();
    changed.labels[0].schema = user(Some("age"));
    changed.edge_types.push(EdgeTypeDeclaration {
        schema: EdgeTypeSchema::new("BLOCKS"),
        intent: Intent::Ensure,
    });
    let refused = db.publish_schema(changed).unwrap_err();
    assert!(
        matches!(
            refused,
            DatabaseError::CatalogObjectDiffers {
                object: CatalogObject::Label,
                ref name,
                ..
            } if name == "User"
        ),
        "{refused:?}"
    );
    let edges: Vec<_> = db
        .edge_type_schemas()
        .unwrap()
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert_eq!(edges, vec!["FOLLOWS".to_string()]);
}

/// A change names the revision it was read at: at that revision it is
/// published as the next one and keeps the label's constraints; at another
/// it is refused with the revision the label is at.
#[test]
fn a_change_is_published_only_at_the_expected_revision() {
    let (db, _dir) = open();
    let first = db.publish_schema(package()).expect("publish");
    db.await_schema(&first, WAIT).expect("await");

    let stale = SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: user(Some("age")),
            intent: Intent::Change {
                expected_revision: 1,
            },
        }],
        ..SchemaPackage::default()
    };
    let refused = db.publish_schema(stale).unwrap_err();
    assert!(
        matches!(
            refused,
            DatabaseError::CatalogRevisionMismatch {
                expected: 1,
                current: Some(3),
                ..
            }
        ),
        "{refused:?}"
    );

    let change = SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: user(Some("age")),
            intent: Intent::Change {
                expected_revision: 3,
            },
        }],
        ..SchemaPackage::default()
    };
    let changed = db.publish_schema(change).expect("change");
    assert!(changed.committed);
    assert_eq!(changed.objects[0].disposition, Disposition::Changed);
    assert_eq!(changed.objects[0].revision, 4);
    let schema = db
        .label_schemas()
        .unwrap()
        .into_iter()
        .find(|s| s.name == "User")
        .unwrap();
    assert!(schema.properties.contains_key("age"));
    assert_eq!(schema.constraints().len(), 2, "omission drops nothing");
}

/// A change of an object that does not exist is refused: there is no
/// revision it could be at.
#[test]
fn a_change_of_an_absent_label_is_refused() {
    let (db, _dir) = open();
    let change = SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: user(None),
            intent: Intent::Change {
                expected_revision: 1,
            },
        }],
        ..SchemaPackage::default()
    };
    assert!(matches!(
        db.publish_schema(change).unwrap_err(),
        DatabaseError::CatalogRevisionMismatch { current: None, .. }
    ));
    assert!(db.label_schemas().unwrap().is_empty());
}

/// A constraint whose name holds another requirement is a conflict, not
/// the constraint asked for.
#[test]
fn a_constraint_name_holding_another_requirement_is_a_conflict() {
    let (db, _dir) = open();
    db.publish_schema(package()).expect("publish");
    let mut other = package();
    other.constraints[0].properties = vec!["handle".into()];
    other.constraints.truncate(1);
    assert!(matches!(
        db.publish_schema(other).unwrap_err(),
        DatabaseError::CatalogObjectDiffers {
            object: CatalogObject::Constraint,
            ..
        }
    ));
}

/// A package naming an object twice, or larger than the bound, is refused
/// before anything is read or written.
#[test]
fn a_malformed_package_is_refused_before_publication() {
    let (db, _dir) = open();
    let mut twice = package();
    twice
        .constraints
        .push(constraint("user_email", "handle", ConstraintKind::Unique));
    assert!(matches!(
        db.publish_schema(twice).unwrap_err(),
        DatabaseError::CatalogRefused(ref why) if why.contains("twice")
    ));

    let oversize = SchemaPackage {
        edge_types: (0..=MAX_SCHEMA_PACKAGE_DECLARATIONS)
            .map(|i| EdgeTypeDeclaration {
                schema: EdgeTypeSchema::new(format!("E{i}")),
                intent: Intent::Ensure,
            })
            .collect(),
        ..SchemaPackage::default()
    };
    assert!(matches!(
        db.publish_schema(oversize).unwrap_err(),
        DatabaseError::CatalogRefused(ref why) if why.contains("at most")
    ));
    assert!(db.label_schemas().unwrap().is_empty());
    assert!(db.edge_type_schemas().unwrap().is_empty());
}

/// Stored duplicates fail the build of a uniqueness after publication: the
/// wait reports it failed and the constraint is withdrawn, while the rest
/// of the package stays published.
#[test]
fn a_failed_build_leaves_the_rest_of_the_package_published() {
    let (mut db, _dir) = open();
    db.execute_cypher(
        "CREATE (:User {email: 'a@x', handle: 'a'}), (:User {email: 'a@x', handle: 'b'})",
    )
    .expect("seed");
    let published = db.publish_schema(package()).expect("publish");
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(
        matches!(
            readiness.of(CatalogObject::Constraint, "user_email"),
            Some(Readiness::Failed(_))
        ),
        "{readiness:?}"
    );
    assert_eq!(
        readiness.of(CatalogObject::Constraint, "user_handle"),
        Some(&Readiness::Ready)
    );
    let schema = db
        .label_schemas()
        .unwrap()
        .into_iter()
        .find(|s| s.name == "User")
        .unwrap();
    let names: Vec<_> = schema
        .constraints()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, vec!["user_handle"]);
    assert_eq!(db.edge_type_schemas().unwrap().len(), 1);
}

/// A presence constraint is proved over the stored nodes in the background,
/// enforced on writes meanwhile: one the stored nodes break is withdrawn
/// by its proof, with its name released, and the rest of the package stays.
#[test]
fn a_presence_constraint_broken_by_stored_nodes_is_withdrawn() {
    let (mut db, _dir) = open();
    db.execute_cypher("CREATE (:User {email: 'a@x'})")
        .expect("seed");
    let mut broken = package();
    broken.constraints.push(constraint(
        "user_handle_present",
        "handle",
        ConstraintKind::NotNull,
    ));
    let published = db
        .publish_schema(broken)
        .expect("acceptance is not readiness");
    let presence = published
        .objects
        .iter()
        .find(|o| o.name == "user_handle_present")
        .expect("published");
    assert_eq!(presence.state, Some(ConstraintState::Validating));
    assert!(presence.operation.is_some());

    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(
        matches!(
            readiness.of(CatalogObject::Constraint, "user_handle_present"),
            Some(Readiness::Failed(why)) if why.contains("breaks it")
        ),
        "{readiness:?}"
    );
    let names: Vec<_> = db
        .constraints()
        .unwrap()
        .into_iter()
        .map(|c| c.constraint.name)
        .collect();
    assert!(!names.contains(&"user_handle_present".to_string()));
    assert_eq!(db.edge_type_schemas().unwrap().len(), 1);
    // The name is free again.
    db.execute_cypher("CREATE (:User {email: 'b@x', handle: 'b'})")
        .expect("write");
}

/// One certification proves every label a package publishes a candidate
/// for, each on its own outcome: the label the stored nodes satisfy is put
/// in force, the one they break withdrawn, neither rolling back the other.
#[test]
fn one_certification_settles_each_label_on_its_own() {
    let (mut db, _dir) = open();
    db.execute_cypher("CREATE (:User {email: 'a@x'}), (:Org {name: 'o', loose: 1})")
        .expect("seed");
    let mut org = LabelSchema::new_node_id("Org");
    org.set_mode(SchemaMode::Strict);
    org.add_property(PropertyDef::new("name", PropertyType::String));
    let mut package = strict_user();
    package.labels.push(LabelDeclaration {
        schema: org,
        intent: Intent::Ensure,
    });
    let published = db.publish_schema(package).expect("publish");
    assert_eq!(
        published.objects[0].operation, published.objects[1].operation,
        "one operation for both"
    );
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert_eq!(
        readiness.of(CatalogObject::Label, "User"),
        Some(&Readiness::Ready)
    );
    assert!(matches!(
        readiness.of(CatalogObject::Label, "Org"),
        Some(Readiness::Failed(_))
    ));
    let schemas = db.label_schemas().unwrap();
    let mode = |name: &str| schemas.iter().find(|s| s.name == name).unwrap().mode;
    assert_eq!(mode("User"), SchemaMode::Strict);
    assert_eq!(mode("Org"), SchemaMode::Flexible);
}

/// A STRICT `User` declaring only `email`.
fn strict_user() -> SchemaPackage {
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Strict);
    schema.add_property(PropertyDef::new("email", PropertyType::String));
    SchemaPackage {
        labels: vec![LabelDeclaration {
            schema,
            intent: Intent::Ensure,
        }],
        ..SchemaPackage::default()
    }
}

fn user_schema(db: &Database) -> LabelSchema {
    db.label_schemas()
        .unwrap()
        .into_iter()
        .find(|s| s.name == "User")
        .expect("User")
}

/// A definition that could refuse stored nodes is published as a candidate
/// and proved in the background; stored nodes satisfying it put it in
/// force, after which it holds every write. Declaring it again changes
/// nothing.
#[test]
fn a_definition_the_stored_nodes_satisfy_is_put_in_force() {
    let (mut db, _dir) = open();
    db.execute_cypher("CREATE (:User {email: 'a@x'})")
        .expect("seed");
    let published = db.publish_schema(strict_user()).expect("publish");
    assert!(published.committed);
    let label = &published.objects[0];
    assert_eq!(label.disposition, Disposition::Created);
    assert!(label.operation.is_some(), "{label:?}");

    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
    let schema = user_schema(&db);
    assert_eq!(schema.mode, SchemaMode::Strict);
    assert!(schema.candidate().is_none());
    assert!(
        db.execute_cypher("CREATE (:User {email: 'b@x', nick: 'b'})")
            .is_err(),
        "STRICT is in force: an undeclared property is refused"
    );

    let again = db.publish_schema(strict_user()).expect("again");
    assert!(!again.committed);
    assert_eq!(again.objects[0].disposition, Disposition::Retained);
    assert_eq!(again.objects[0].operation, None);
}

/// A definition stored nodes break is withdrawn by its proof: the rules in
/// force before stay, and declaring it again is a conflict, not a retry
/// that recreates the withdrawn candidate.
#[test]
fn a_definition_stored_nodes_break_is_withdrawn() {
    let (mut db, _dir) = open();
    db.execute_cypher("CREATE (:User {email: 'a@x', nick: 'a'})")
        .expect("seed");
    let published = db.publish_schema(strict_user()).expect("publish");
    assert!(published.committed, "acceptance is not readiness");

    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(
        matches!(
            readiness.of(CatalogObject::Label, "User"),
            Some(Readiness::Failed(why)) if why.contains("breaks it")
        ),
        "{readiness:?}"
    );
    let schema = user_schema(&db);
    assert_eq!(schema.mode, SchemaMode::Flexible, "the rules before stay");
    assert!(schema.candidate().is_none());
    db.execute_cypher("CREATE (:User {nick: 'b'})")
        .expect("nothing more than before holds writes");

    assert!(matches!(
        db.publish_schema(strict_user()).unwrap_err(),
        DatabaseError::CatalogObjectDiffers {
            object: CatalogObject::Label,
            ..
        }
    ));
}

/// Keep the next certification waiting: the executor runs one job at a
/// time, and the build of a uniqueness on another label takes that seat and
/// waits for a transaction the caller opened before calling, until it ends.
fn occupy_the_only_seat(db: &Database) {
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        max_running: 1,
        ..db.index_build_config()
    });
    let blocker = SchemaPackage {
        constraints: vec![PackageConstraint {
            name: Some("org_name".into()),
            label: "Org".into(),
            properties: vec!["name".into()],
            kind: ConstraintKind::Unique,
            scope: None,
            on_duplicate_rename: None,
        }],
        ..SchemaPackage::default()
    };
    db.publish_schema(blocker).expect("the blocking build");
    // Seated and waiting before the caller publishes what must queue behind
    // it: a build accepted but not yet seated could lose the seat to it.
    let deadline = std::time::Instant::now() + WAIT;
    while !db
        .index_build_status()
        .expect("builds")
        .iter()
        .any(|s| s.phase == Some(coordinode_query::index::BuildPhase::AwaitingOlderTransactions))
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the blocking build never took the seat"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// While a candidate is proved, a write is held to it as well as to the
/// rules in force: the proof scans what was stored before, never what is
/// written after. A conforming write lands, and the proof puts the
/// candidate in force once it runs.
#[test]
fn a_write_during_certification_is_held_to_the_candidate() {
    let (db, _dir) = open();
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let published = db.publish_schema(strict_user()).expect("publish");
    let pending = db.await_schema(&published, Duration::ZERO).expect("look");
    assert_eq!(
        pending.of(CatalogObject::Label, "User"),
        Some(&Readiness::Pending)
    );
    assert_eq!(user_schema(&db).mode, SchemaMode::Flexible);

    let refused = db
        .execute_cypher_shared(
            "CREATE (:User {email: 'a@x', nick: 'a'})",
            None,
            None,
            None,
            None,
        )
        .expect_err("the candidate refuses an undeclared property");
    assert!(refused.to_string().contains("being certified"), "{refused}");
    db.execute_cypher_shared("CREATE (:User {email: 'b@x'})", None, None, None, None)
        .expect("a write the candidate admits");

    drop(older);
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
    assert_eq!(user_schema(&db).mode, SchemaMode::Strict);
}

/// A certification the closing process never finished is taken up by the
/// next opening, which puts the candidate in force: acceptance survives the
/// restart as the same operation, never a second candidate.
#[test]
fn an_interrupted_certification_finishes_after_a_restart() {
    let dir = tempfile::tempdir().expect("tempdir");
    let operation = {
        let db = Database::open(dir.path()).expect("open");
        // Never ended: the blocking build, and the proof queued behind it,
        // wait until the process closes.
        db.begin_transaction().expect("begin");
        occupy_the_only_seat(&db);
        let published = db.publish_schema(strict_user()).expect("publish");
        let pending = db.await_schema(&published, Duration::ZERO).expect("look");
        assert_eq!(
            pending.of(CatalogObject::Label, "User"),
            Some(&Readiness::Pending)
        );
        published.objects[0].operation.expect("operation")
    };

    let db = Database::open(dir.path()).expect("reopen");
    let schema = user_schema(&db);
    assert_eq!(schema.mode, SchemaMode::Strict, "put in force on reopen");
    assert!(schema.candidate().is_none());
    let again = db.publish_schema(strict_user()).expect("again");
    assert!(!again.committed);
    assert!(
        matches!(
            db.index_builds
                .wait(operation, Some(Duration::ZERO))
                .unwrap(),
            Some(coordinode_query::index::IndexBuildOutcome::Published { .. })
        ),
        "the record carries the outcome of the same operation"
    );
}

/// A change of what a type implies interrupted before its proof ran keeps
/// the implication in force while closed, and the next open reconciles the
/// stored carriers, puts it in force and folds what it kept apart.
#[test]
fn an_interrupted_implication_change_finishes_after_a_restart() {
    use coordinode_modality::IndexStore as _;
    let dir = tempfile::tempdir().expect("tempdir");
    let members = |db: &mut Database| {
        db.execute_cypher("MATCH (n:Thing) RETURN n")
            .expect("scan")
            .len()
    };
    {
        let mut db = Database::open(dir.path()).expect("open");
        for ddl in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE NODE TYPE Task WITH (title: STRING)",
            "CREATE INDEX thing_title ON :Thing(title)",
            "CREATE (:Task {title: 'a'}), (:Task {title: 'b'}), (:Thing {title: 'a'})",
        ] {
            db.execute_cypher(ddl).expect(ddl);
        }
        db.begin_transaction().expect("begin");
        occupy_the_only_seat(&db);
        let mut task = db
            .label_schemas()
            .expect("schemas")
            .into_iter()
            .find(|s| s.name == "Task")
            .expect("task");
        let revision = task.schema_revision;
        task.set_implies(vec!["Thing".into()]);
        let published = db
            .publish_schema(SchemaPackage {
                labels: vec![LabelDeclaration {
                    schema: task,
                    intent: Intent::Change {
                        expected_revision: revision,
                    },
                }],
                ..SchemaPackage::default()
            })
            .expect("publish");
        let pending = db.await_schema(&published, Duration::ZERO).expect("look");
        assert_eq!(
            pending.of(CatalogObject::Label, "Task"),
            Some(&Readiness::Pending)
        );
        assert_eq!(members(&mut db), 1, "the implication in force stays");
    }

    let mut db = Database::open(dir.path()).expect("reopen");
    let deadline = std::time::Instant::now() + WAIT;
    while members(&mut db) != 3 {
        assert!(std::time::Instant::now() < deadline, "not put in force");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        db.execute_cypher("MATCH (n:Thing {title: 'a'}) RETURN n")
            .expect("through the index")
            .len(),
        2
    );
    while coordinode_modality::LocalIndexStore::new(db.engine())
        .list_definitions()
        .expect("definitions")
        .iter()
        .any(|def| !def.selection.is_empty())
    {
        assert!(std::time::Instant::now() < deadline, "parts left unfolded");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Writes while a change of what a type implies is proved move the count
/// the change brings with it: tasks created and deleted then are counted
/// under Thing once it is put in force and folded, so the label's counter
/// answers the count a scan gives, through every step.
#[test]
fn writes_during_an_implication_change_are_counted_once_it_is_in_force() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE (:Task {title: 'a'}), (:Task {title: 'b'}), (:Thing {title: 'c'})",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let run = |db: &Database, query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
    };
    let counted = |db: &Database| {
        let rows = run(db, "MATCH (n:Thing) RETURN count(n) AS c").rows;
        let scanned = run(db, "MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n")
            .rows
            .len();
        (rows[0].get("c").cloned(), scanned)
    };
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let published = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("publish");
    for write in [
        "CREATE (:Task {title: 'd'}), (:Task {title: 'e'})",
        "MATCH (n:Task {title: 'a'}) DELETE n",
        "MATCH (n:Task {title: 'e'}) DELETE n",
    ] {
        run(&db, write);
    }
    assert_eq!(
        counted(&db),
        (Some(Value::Int(1)), 1),
        "the facts in force while proved"
    );

    drop(older);
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
    // Thing, b and d.
    assert_eq!(counted(&db), (Some(Value::Int(3)), 3), "in force");
    let deadline = std::time::Instant::now() + WAIT;
    {
        use coordinode_modality::IndexStore as _;
        while coordinode_modality::LocalIndexStore::new(db.engine())
            .list_definitions()
            .expect("definitions")
            .iter()
            .any(|def| !def.selection.is_empty())
        {
            assert!(std::time::Instant::now() < deadline, "parts left unfolded");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    assert_eq!(counted(&db), (Some(Value::Int(3)), 3), "folded");
}

/// One package changes what two types imply: Task comes to imply Thing and
/// Job comes to imply Gadget. Both labels' carriers are placed in the one
/// label lookup by the same certification, so once it is in force a scan
/// of each label finds its stored carriers, and each label's counter
/// agrees. Before, the certification placed the carriers of the first
/// label it found in the lookup only, and the other label lost its
/// stored carriers.
#[test]
fn one_certification_places_every_label_it_changes() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Gadget WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE NODE TYPE Job WITH (title: STRING)",
        "CREATE (:Task {title: 'a'}), (:Job {title: 'b'}), (:Thing {title: 'c'})",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let mut labels = Vec::new();
    for (name, implies) in [("Task", "Thing"), ("Job", "Gadget")] {
        let mut schema = user_named(&db, name);
        let revision = schema.schema_revision;
        schema.set_implies(vec![implies.into()]);
        labels.push(LabelDeclaration {
            schema,
            intent: Intent::Change {
                expected_revision: revision,
            },
        });
    }
    let published = db
        .publish_schema(SchemaPackage {
            labels,
            ..SchemaPackage::default()
        })
        .expect("publish");
    drop(older);
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");

    for (label, members) in [("Thing", 2), ("Gadget", 1)] {
        let scanned = db
            .execute_cypher(&format!(
                "MATCH (n:{label}) WHERE n.title + '' <> '' RETURN n"
            ))
            .expect("scan")
            .len();
        let rows = db
            .execute_cypher(&format!("MATCH (n:{label}) RETURN count(n) AS c"))
            .expect("count");
        assert_eq!(
            (scanned, rows[0].get("c").cloned()),
            (members, Some(Value::Int(members as i64))),
            ":{label}"
        );
    }
}

/// The placement and the fold of an implication change take their pages
/// from the build settings: with a page of one row and one entry, the
/// change crosses many commits, and once it is in force and folded every
/// carrier is placed exactly once, by scan, by counter and by the label's
/// one scope.
#[test]
fn an_implication_change_crosses_pages_of_one() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        reconcile_page: 1,
        fold_page: 1,
        ..db.index_build_config()
    });
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE (:Task {title: 'a'}), (:Task {title: 'b'}), (:Task {title: 'c'}), \
         (:Thing {title: 'd'})",
        "ALTER NODE TYPE Task SET IMPLIES (Thing)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let deadline = std::time::Instant::now() + WAIT;
    {
        use coordinode_modality::IndexStore as _;
        while coordinode_modality::LocalIndexStore::new(db.engine())
            .list_definitions()
            .expect("definitions")
            .iter()
            .any(|def| !def.selection.is_empty())
        {
            assert!(std::time::Instant::now() < deadline, "parts left unfolded");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let scanned = db
        .execute_cypher("MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n")
        .expect("scan")
        .len();
    let rows = db
        .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
        .expect("count");
    assert_eq!(
        (scanned, rows[0].get("c").cloned()),
        (4, Some(Value::Int(4)))
    );
}

/// A RETYPE NODE between a type placed by node id and one placed by the
/// value of a property would move the node to another shard, which is not
/// available: the statement is refused before anything of it takes effect,
/// and the node keeps its type and properties. Both directions.
#[test]
fn a_retype_across_placements_is_refused_without_effects() {
    use coordinode_core::schema::definition::PlacementPolicy;
    let (mut db, _dir) = open();
    let mut doc = LabelSchema::new("Doc", PlacementPolicy::Hash("key".into()));
    doc.set_mode(SchemaMode::Flexible);
    db.publish_schema(SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: doc,
            intent: Intent::Ensure,
        }],
        ..SchemaPackage::default()
    })
    .expect("declare Doc");
    db.execute_cypher("CREATE (:Thing {title: 't'}), (:Doc {key: 'k'})")
        .expect("nodes");

    for (statement, stays) in [
        (
            "MATCH (n:Thing) RETYPE NODE n TO Doc SET n.key = 'x'",
            "MATCH (n:Thing {title: 't'}) WHERE n.key IS NULL RETURN n",
        ),
        (
            "MATCH (n:Doc) RETYPE NODE n TO Thing SET n.title = 'y'",
            "MATCH (n:Doc {key: 'k'}) WHERE n.title IS NULL RETURN n",
        ),
    ] {
        let err = db
            .execute_cypher(statement)
            .expect_err("a move between placements is refused");
        assert!(
            matches!(err, DatabaseError::SchemaViolation(_)),
            "{statement}: {err:?}"
        );
        assert_eq!(
            db.execute_cypher(stays).expect("read").len(),
            1,
            "{statement}: the node is as it was"
        );
    }
}

/// A change of what a type implies is cancelled while it waits to be
/// proved, after a write to a carrier it would gain: the implication in
/// force stays, the label's scan and counter answer it once the parts are
/// folded back, nothing the change kept apart is left behind, and the same
/// change made afterwards goes through and counts every carrier once.
#[test]
fn a_cancelled_implication_change_leaves_the_facts_in_force() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE INDEX thing_title ON :Thing(title)",
        "CREATE (:Task {title: 'a'}), (:Thing {title: 'c'})",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let run = |db: &Database, query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
            .rows
    };
    let state = |db: &Database| {
        let rows = run(db, "MATCH (n:Thing) RETURN count(n) AS c");
        (
            run(db, "MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n").len(),
            rows[0].get("c").cloned(),
            run(db, "MATCH (n:Thing {title: 'b'}) RETURN n").len(),
        )
    };
    let folded = |db: &Database| {
        use coordinode_modality::IndexStore as _;
        let deadline = std::time::Instant::now() + WAIT;
        while coordinode_modality::LocalIndexStore::new(db.engine())
            .list_definitions()
            .expect("definitions")
            .iter()
            .any(|def| !def.selection.is_empty())
        {
            assert!(std::time::Instant::now() < deadline, "parts left unfolded");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let published = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("publish");
    run(&db, "CREATE (:Task {title: 'b'})");
    let operation = published.objects[0].operation.expect("operation");
    assert!(db.cancel_index_build(operation).expect("cancel"));
    drop(older);
    folded(&db);
    assert!(user_named(&db, "Task").implies().is_empty(), "still none");
    assert_eq!(
        state(&db),
        (1, Some(Value::Int(1)), 0),
        "the facts in force"
    );

    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("the same change afterwards");
    folded(&db);
    assert_eq!(
        state(&db),
        (3, Some(Value::Int(3)), 1),
        "every carrier once"
    );
}

/// The fold of a change put in force, moving entries a page of one at a
/// time, is stopped after its third step, as a close there stops it: a part
/// with entries in it is left. Reads stay exact over the unfolded parts
/// before the close and after the reopen, which folds the rest: every
/// carrier is counted once by scan and by counter, and an index lookup finds
/// each one.
#[test]
fn a_fold_interrupted_by_a_close_finishes_after_a_reopen() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let state = |db: &mut Database| {
        let scanned = db
            .execute_cypher("MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n")
            .expect("scan")
            .len();
        let rows = db
            .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
            .expect("count");
        let looked_up = db
            .execute_cypher("MATCH (n:Thing {title: 't7'}) RETURN n")
            .expect("lookup")
            .len();
        (scanned, rows[0].get("c").cloned(), looked_up)
    };
    let tasks = 40;
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
            fold_page: 1,
            ..db.index_build_config()
        });
        for ddl in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE NODE TYPE Task WITH (title: STRING)",
            "CREATE INDEX thing_title ON :Thing(title)",
            "CREATE (:Thing {title: 'c'})",
        ] {
            db.execute_cypher(ddl).expect(ddl);
        }
        for n in 0..tasks {
            db.execute_cypher(&format!("CREATE (:Task {{title: 't{n}'}})"))
                .expect("task");
        }
        // The fold stops after its third step that leaves a part with
        // entries still in it, as a close at that point would stop it.
        let (stopped, at_stop) = std::sync::mpsc::channel::<()>();
        let mut steps = 0;
        *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() =
            Some(Box::new(move |emptied| {
                if emptied {
                    return false;
                }
                steps += 1;
                let stop = steps == 3;
                if stop {
                    let _ = stopped.send(());
                }
                stop
            }));
        db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
            .expect("alter");
        at_stop
            .recv_timeout(WAIT)
            .expect("the fold stopped mid-way");
        *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = None;
        // Interrupted indeed: a part is left, with entries still in it.
        {
            use coordinode_modality::IndexStore as _;
            let store = coordinode_modality::LocalIndexStore::new(db.engine());
            let unfolded: Vec<_> = store
                .list_definitions()
                .expect("definitions")
                .into_iter()
                .flat_map(|def| def.selection)
                .collect();
            assert!(!unfolded.is_empty(), "parts are left at the stop");
            let held = unfolded.iter().any(|part| {
                let [(start, end), (lstart, lend)] =
                    coordinode_core::index::encoding::generation_ranges(part.part);
                let has = |s: &[u8], e: &[u8]| {
                    db.engine()
                        .range_scan(coordinode_storage::engine::partition::Partition::Idx, s, e)
                        .expect("scan")
                        .next()
                        .is_some()
                };
                has(&start, &end) || has(&lstart, &lend)
            });
            assert!(held, "a part left at the stop still holds entries");
        }
        // Exact while the fold is interrupted.
        assert_eq!(
            state(&mut db),
            (tasks + 1, Some(Value::Int(tasks as i64 + 1)), 1),
            "before the close"
        );
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(
        state(&mut db),
        (tasks + 1, Some(Value::Int(tasks as i64 + 1)), 1),
        "after the reopen"
    );
    let deadline = std::time::Instant::now() + WAIT;
    {
        use coordinode_modality::IndexStore as _;
        while coordinode_modality::LocalIndexStore::new(db.engine())
            .list_definitions()
            .expect("definitions")
            .iter()
            .any(|def| !def.selection.is_empty())
        {
            assert!(std::time::Instant::now() < deadline, "parts left unfolded");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    assert_eq!(
        state(&mut db),
        (tasks + 1, Some(Value::Int(tasks as i64 + 1)), 1),
        "folded"
    );
}

/// A change making Task imply Thing is proved and then stopped, before it
/// places or concludes anything, as a close there stops it. Until the close
/// every read answers the implication in force, Task alone; the reopen takes
/// the certification again and puts the change in force: every task is a
/// thing by scan, by counter and through Thing's index, the type implies
/// Thing, and no part is left behind.
#[test]
fn a_change_stopped_after_its_proof_concludes_after_a_reopen() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let state = |db: &mut Database| {
        let scanned = db
            .execute_cypher("MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n")
            .expect("scan")
            .len();
        let rows = db
            .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
            .expect("count");
        let looked_up = db
            .execute_cypher("MATCH (n:Thing {title: 't7'}) RETURN n")
            .expect("lookup")
            .len();
        (scanned, rows[0].get("c").cloned(), looked_up)
    };
    let tasks = 20;
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
            statement_wait: Duration::from_millis(200),
            ..db.index_build_config()
        });
        for ddl in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE NODE TYPE Task WITH (title: STRING)",
            "CREATE INDEX thing_title ON :Thing(title)",
            "CREATE (:Thing {title: 'c'})",
        ] {
            db.execute_cypher(ddl).expect(ddl);
        }
        for n in 0..tasks {
            db.execute_cypher(&format!("CREATE (:Task {{title: 't{n}'}})"))
                .expect("task");
        }
        coordinode_query::index::lifecycle::STOP_AFTER_PROOF
            .store(true, std::sync::atomic::Ordering::Release);
        let rows = db
            .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
            .expect("alter");
        // Answered while still being proved: the implication in force is
        // the one before, with the operation to wait on.
        assert!(
            matches!(rows[0].get("operation"), Some(Value::Int(_))),
            "an unfinished change names its operation: {rows:?}"
        );
        assert!(
            !coordinode_query::index::lifecycle::STOP_AFTER_PROOF
                .load(std::sync::atomic::Ordering::Acquire),
            "the certification reached its proof and stopped there"
        );
        assert_eq!(
            state(&mut db),
            (1, Some(Value::Int(1)), 0),
            "the implication in force is Task alone until the change concludes"
        );
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        // Refused while the change is still being certified; once it is in
        // force, setting it again changes nothing.
        let implies = db
            .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
            .ok()
            .and_then(|rows| rows.into_iter().next());
        let concluded = implies
            .as_ref()
            .is_some_and(|row| row.get("changed") == Some(&Value::Bool(false)));
        let unfolded = {
            use coordinode_modality::IndexStore as _;
            coordinode_modality::LocalIndexStore::new(db.engine())
                .list_definitions()
                .expect("definitions")
                .iter()
                .any(|def| !def.selection.is_empty())
        };
        if concluded && !unfolded {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the reopen did not conclude the change: implies {implies:?}, parts left {unfolded}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        state(&mut db),
        (tasks + 1, Some(Value::Int(tasks as i64 + 1)), 1),
        "in force after the reopen"
    );
}

/// While a change making Task imply Thing waits to be proved, under a
/// uniqueness on Thing's title, two transactions take one title at once: one
/// as a thing, the other as a task, each from a view without the other.
/// Under the change both would be things holding that title. Either one of
/// them is refused, or the change is; never both in force with the change.
#[test]
fn a_unique_value_taken_on_both_sides_of_a_change_is_held_once() {
    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS UNIQUE",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let published = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("publish");

    let thing = db.begin_transaction().expect("begin");
    let task_tx = db.begin_transaction().expect("begin");
    let thing_ok = db
        .execute_in_transaction(thing, "CREATE (:Thing {title: 'v'})", None)
        .is_ok();
    let task_ok = db
        .execute_in_transaction(task_tx, "CREATE (:Task {title: 'v'})", None)
        .is_ok();
    let thing_committed = thing_ok && db.commit_transaction(thing).is_ok();
    let task_committed = task_ok && db.commit_transaction(task_tx).is_ok();

    drop(older);
    let _ = db.await_schema(&published, WAIT).expect("await");
    let in_force = user_named(&db, "Task").implies() == ["Thing"];
    let holders = db
        .execute_cypher("MATCH (n:Thing {title: 'v'}) RETURN n")
        .expect("lookup")
        .len();
    assert!(
        !(thing_committed && task_committed && in_force),
        "both holders committed and the change is in force: {holders} things hold 'v'"
    );
    assert!(holders <= 1, "{holders} things hold 'v'");
}

/// A change making a type imply another, published while an unrelated
/// commit of the same namespace is in flight, is taken, proved and put in
/// force without waiting for that commit, and an admin stored before that
/// commit is a user through it. The commit's one effect is a node row outside
/// every shard. Bugs prevented: the certification's moves read below the
/// commit, missed the record published above it and failed with "kept moving
/// while it was being taken"; and its pages judged the stored nodes by a
/// catalog without the change, leaving the admin out of the users.
#[test]
fn a_change_published_behind_an_unrelated_commit_reaches_its_carriers() {
    use coordinode_core::graph::types::Value;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE User WITH (email: STRING)",
        "CREATE NODE TYPE Admin WITH (email: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let rows = db
        .execute_cypher("CREATE (n:Admin {email: 'a@x'}) RETURN id(n) AS id")
        .expect("store an admin");
    let admin = rows[0].get("id").cloned().expect("the admin's id");
    let pending = std::sync::Arc::clone(db.engine().pending_commits());
    let (held_at, unrelated) = pending
        .admit(
            || db.oracle.next().as_raw(),
            vec![(db.engine().tree_id(Partition::Node), b"unrelated".to_vec())],
            Vec::new(),
            (
                EffectOwner::Namespace(db.engine().namespace()),
                Footprint::SinglePoint,
            ),
            AdmissionWait::Refuse,
            None,
        )
        .expect("hold an unrelated key");
    put_in_force_beside(&db, "ALTER NODE TYPE Admin SET IMPLIES (User)");
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        use coordinode_modality::IndexStore as _;
        let unfolded = coordinode_modality::LocalIndexStore::new(db.engine())
            .list_definitions()
            .expect("definitions")
            .iter()
            .any(|def| !def.selection.is_empty());
        if user_named(&db, "Admin").implies() == ["User"] && !unfolded {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the change never took force"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        pending.in_flight_at(
            held_at,
            coordinode_storage::engine::pending::ViewScope::Deployment
        ),
        Some(held_at),
        "the change waited for the unrelated commit"
    );
    drop(unrelated);

    let users = db
        .execute_cypher("MATCH (n:User) RETURN id(n) AS id")
        .expect("read the users");
    assert_eq!(users.len(), 1, "{users:?}");
    assert_eq!(users[0].get("id"), Some(&admin));
    let counted = db
        .execute_cypher("MATCH (n:User) RETURN count(n) AS c")
        .expect("count the users");
    assert_eq!(counted[0].get("c"), Some(&Value::Int(1)));
}

/// Two admins holding one email, users through a change put in force after
/// an unrelated commit went in flight, refuse a uniqueness on users' email
/// created while that commit is still in flight: the build meets the second
/// as a duplicate of the first, judging the first by the catalog of the view
/// it read both at, and the uniqueness is never in force. Bug prevented: the
/// first holder's labels were judged under a catalog read below the commit
/// in flight, without the change, so it looked stale and the second was
/// taken for the only holder.
#[test]
fn a_unique_build_judges_a_holder_by_the_catalog_of_its_own_view() {
    use coordinode_core::graph::types::Value;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE User WITH (email: STRING)",
        "CREATE NODE TYPE Admin WITH (email: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    // A commit in flight in another namespace of the deployment: it holds
    // nothing of this namespace back, but a catalog read across the whole
    // deployment stays below it.
    let elsewhere = db
        .engine()
        .create_namespace("elsewhere")
        .expect("another namespace");
    let pending = std::sync::Arc::clone(db.engine().pending_commits());
    let (held_at, unrelated) = pending
        .admit(
            || db.oracle.next().as_raw(),
            vec![(
                coordinode_storage::engine::scope::TreeId::namespace(elsewhere, Partition::Node),
                b"unrelated".to_vec(),
            )],
            Vec::new(),
            (EffectOwner::Namespace(elsewhere), Footprint::SinglePoint),
            AdmissionWait::Refuse,
            None,
        )
        .expect("hold a key of another namespace");
    db.execute_cypher("ALTER NODE TYPE Admin SET IMPLIES (User)")
        .expect("admins are users");
    let deadline = std::time::Instant::now() + WAIT;
    while user_named(&db, "Admin").implies() != ["User"] {
        assert!(
            std::time::Instant::now() < deadline,
            "the change never took force"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let id = |db: &mut Database| {
        let rows = db
            .execute_cypher("CREATE (n:Admin {email: 'a@x'}) RETURN id(n) AS id")
            .expect("write an admin");
        match rows[0].get("id") {
            Some(Value::Int(id)) => *id,
            other => panic!("no id: {other:?}"),
        }
    };
    let first = id(&mut db);
    let second = id(&mut db);

    let (outcome, finished, still_held) = std::thread::scope(|scope| {
        let create = scope.spawn(|| {
            db.execute_cypher_shared(
                "CREATE CONSTRAINT user_email FOR (n:User) REQUIRE n.email IS UNIQUE",
                None,
                None,
                None,
                None,
            )
            .map(drop)
        });
        // A guard against a hang only: the commit is released after it.
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !create.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let finished = create.is_finished();
        let still_held = pending.in_flight_at(
            held_at,
            coordinode_storage::engine::pending::ViewScope::Deployment,
        ) == Some(held_at);
        drop(unrelated);
        (
            create.join().expect("the creating thread"),
            finished,
            still_held,
        )
    });
    assert!(
        finished,
        "the creation returned while the commit was in flight"
    );
    assert!(
        still_held,
        "the commit was still in flight when it returned"
    );
    // The value's holder is the first admin: the second is the duplicate.
    let holder = |id: i64| {
        coordinode_core::graph::node::NodeId::from_raw(u64::try_from(id).expect("an id"))
            .to_element_id()
    };
    match outcome {
        Err(crate::db::DatabaseError::UniqueViolation {
            index, element_id, ..
        }) => {
            assert_eq!(index, "user_email");
            assert_eq!(
                element_id,
                holder(first),
                "not the first admin; second is {}",
                holder(second)
            );
        }
        other => panic!("not a duplicate of the first holder: {other:?}"),
    }
    {
        use coordinode_modality::IndexStore as _;
        assert_eq!(
            coordinode_modality::LocalIndexStore::new(db.engine())
                .resolve_name("user_email")
                .expect("resolve"),
            None,
            "the uniqueness's index kept its name"
        );
    }
    assert!(
        user_named(&db, "User").constraints().is_empty(),
        "the uniqueness is in force: {:?}",
        user_named(&db, "User").constraints()
    );
}

/// The same race once the change's proof has run: the certification pauses
/// between its proof and its conclusion, and two transactions, each from a
/// view without the other, take one title, one as a thing (written to the
/// index's own entries) and one as a task (written to the part the change
/// gains). The proof saw neither. Both being admitted would leave two
/// things holding the title once the change is put in force, so one of the
/// two commits is refused. Before, the two writes touched different keys
/// and both committed.
#[test]
fn a_unique_value_taken_on_both_sides_after_the_proof_is_held_once() {
    use coordinode_core::graph::types::Value;
    use std::sync::mpsc;
    let (mut db, dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS UNIQUE",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let (reached, at_hook) = mpsc::channel::<()>();
    let (resume, go_on) = mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        let _ = reached.send(());
        let _ = go_on.recv_timeout(WAIT);
    }));
    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let published = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("publish");
    at_hook.recv_timeout(WAIT).expect("the proof ran");

    let thing = db.begin_transaction().expect("begin");
    let task_tx = db.begin_transaction().expect("begin");
    // Both statements stage their entries, each from a view without the
    // other; the first commit is admitted and the second refused as a write
    // conflict on the value's ownership revision, which the attempt may
    // retry.
    db.execute_in_transaction(thing, "CREATE (:Thing {title: 'v'})", None)
        .expect("the thing stages the title");
    db.execute_in_transaction(task_tx, "CREATE (:Task {title: 'v'})", None)
        .expect("the task stages the title");
    db.commit_transaction(thing)
        .expect("the first commit is admitted");
    match db.commit_transaction(task_tx) {
        Err(DatabaseError::TransactionConflict { .. }) => {}
        other => panic!("the second commit must be refused as a conflict: {other:?}"),
    }
    resume.send(()).expect("resume");

    // The change itself goes through: what the transactions left holds the
    // title once under both interpretations.
    let outcome = db.await_schema(&published, WAIT).expect("await");
    assert!(
        user_named(&db, "Task").implies() == ["Thing"],
        "the change is put in force: {outcome:?}"
    );
    let titled = |db: &mut Database| -> Vec<String> {
        db.execute_cypher("MATCH (n:Thing {title: 'v'}) RETURN labels(n)[0] AS kind")
            .expect("lookup")
            .iter()
            .map(|row| match row.get("kind") {
                Some(Value::String(kind)) => kind.clone(),
                other => panic!("kind {other:?}"),
            })
            .collect()
    };
    assert_eq!(
        titled(&mut db),
        ["Thing"],
        "the thing holds the title alone"
    );

    // Once the index keeps no parts, the title is held through one entry, by
    // the thing, and a task taking it is refused for the uniqueness.
    use coordinode_modality::IndexStore as _;
    let deadline = std::time::Instant::now() + WAIT;
    while coordinode_modality::LocalIndexStore::new(db.engine())
        .list_definitions()
        .expect("definitions")
        .iter()
        .any(|def| !def.selection.is_empty())
    {
        assert!(std::time::Instant::now() < deadline, "parts left unfolded");
        std::thread::sleep(Duration::from_millis(10));
    }
    match db.execute_cypher("CREATE (:Task {title: 'v'})") {
        Err(DatabaseError::UniqueViolation { .. }) => {}
        other => panic!("a task taking the title is a duplicate now: {other:?}"),
    }
    assert_eq!(titled(&mut db), ["Thing"], "and after the refusal");

    // A reopened store holds the same: one owner, and the title still taken.
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(titled(&mut db), ["Thing"], "after a reopen");
    match db.execute_cypher("CREATE (:Thing {title: 'v'})") {
        Err(DatabaseError::UniqueViolation { .. }) => {}
        other => panic!("the title stays taken after a reopen: {other:?}"),
    }
}

/// A definition answers with the revision its proof put in force above a
/// shared commit still in flight: the certification pauses after its proof,
/// the commit is admitted from the same clock, and the proof then puts the
/// definition in force above it. The answer is given once that commit lands,
/// and the next read shows the same revision. Bug prevented: the answer was
/// read from a catalog view below the commit in flight, which showed the
/// candidate's revision rather than the one in force.
#[test]
fn a_definition_answers_the_revision_its_proof_put_in_force() {
    use crate::db::CAUSAL_WAIT_SLEEPS;
    use crate::db::tests::sleeps_in_a_wait;
    use coordinode_storage::engine::partition::Partition;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;

    let (db, _dir) = open();
    let (reached, at_proof) = mpsc::channel::<()>();
    let (resume, go_on) = mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        reached.send(()).expect("the test waits at the proof");
        go_on
            .recv_timeout(WAIT)
            .expect("the test let the certification go on");
    }));
    // Told once the proof has concluded, before the definition is.
    let (concluded, conclusion) = mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_CERTIFICATION.lock() =
        Some(Box::new(move || concluded.send(()).unwrap_or_default()));
    let pending = std::sync::Arc::clone(db.engine().pending_commits());
    let revision = std::thread::scope(|scope| {
        let asleep = CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst);
        let defining = scope.spawn(|| db.create_label_schema(LabelSchema::new_node_id("Person")));
        at_proof.recv_timeout(WAIT).expect("the proof ran");
        let (held_at, in_flight) = pending
            .admit_allocated(
                || db.oracle.next().as_raw(),
                vec![(db.engine().tree_id(Partition::Node), b"unrelated".to_vec())],
                Vec::new(),
                None,
            )
            .expect("hold a shared commit");
        resume.send(()).expect("resume the certification");
        conclusion.recv_timeout(WAIT).expect("the proof concluded");
        // The record as it stands, every view being below the commit held.
        let catalog = coordinode_modality::LocalSchemaStore::new(db.engine());
        let activated = catalog
            .label_changed_at("Person")
            .expect("the record")
            .expect("the name is bound");
        assert!(activated > held_at, "{activated} above {held_at}");
        let in_force = catalog
            .load_label_written_by("Person", activated)
            .expect("load")
            .expect("the activation bound a definition");
        assert!(in_force.candidate().is_none(), "{in_force:?}");
        let waits = sleeps_in_a_wait(&defining, asleep);
        drop(in_flight);
        let revision = defining
            .join()
            .expect("the caller's thread")
            .expect("the definition");
        assert!(waits, "answered before a view held the definition");
        assert_eq!(
            revision, in_force.schema_revision,
            "the revision in force, not the candidate's"
        );
        revision
    });
    let next = user_named(&db, "Person");
    assert!(next.candidate().is_none(), "{next:?}");
    assert_eq!(next.schema_revision, revision);
}

/// An executor of a cancelled change, resumed while the next change of the
/// same implication is being certified, writes nothing: the change `Task`
/// implies `Thing` is published, its executor holds after its proof, and it
/// is cancelled; the same change is published again and its own executor
/// holds after its proof, its parts proposed. The first executor then runs
/// on: it finds none of its parts and its record cancelled, and neither
/// places a node into the second change's parts nor concludes anything. The
/// second change goes in force with the label scan, its counter and the
/// B-tree lookup exact, the parts folded, before and after a reopen.
#[test]
fn a_resumed_executor_of_a_cancelled_change_changes_nothing() {
    use std::sync::mpsc;
    let (mut db, dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE INDEX thing_title ON :Thing(title)",
        "CREATE (:Thing {title: 'a'}), (:Task {title: 'b'})",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let hold = || {
        let (reached, at_hook) = mpsc::channel::<()>();
        let (resume, go_on) = mpsc::channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            let _ = reached.send(());
            let _ = go_on.recv_timeout(WAIT);
        }));
        (at_hook, resume)
    };
    let imply = |db: &Database| {
        let mut task = user_named(db, "Task");
        let revision = task.schema_revision;
        task.set_implies(vec!["Thing".into()]);
        db.publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("publish")
    };

    let (first_held, resume_first) = hold();
    let first = imply(&db);
    first_held.recv_timeout(WAIT).expect("the first proof ran");
    let operation = first.objects[0].operation.expect("certified");
    assert!(
        db.cancel_index_build(operation).expect("cancel"),
        "the first change is cancelled"
    );
    assert!(user_named(&db, "Task").implies().is_empty());

    let (second_held, resume_second) = hold();
    let second = imply(&db);
    second_held
        .recv_timeout(WAIT)
        .expect("the second proof ran");
    // The stale executor runs to its end while the second change keeps its
    // parts proposed, and only then does the second go on.
    let (ended, first_ended) = mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_CERTIFICATION.lock() = Some(Box::new(move || {
        let _ = ended.send(());
    }));
    resume_first.send(()).expect("resume the first");
    first_ended
        .recv_timeout(WAIT)
        .expect("the stale executor ended");
    resume_second.send(()).expect("resume the second");
    db.await_schema(&second, WAIT).expect("await");
    assert_eq!(user_named(&db, "Task").implies(), ["Thing"]);

    let exact = |db: &mut Database, what: &str| {
        use coordinode_core::graph::types::Value;
        assert_eq!(
            db.execute_cypher("MATCH (n:Thing) RETURN n")
                .expect("scan")
                .len(),
            2,
            "{what}: label scan"
        );
        let counted = db
            .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
            .expect("count");
        assert_eq!(counted[0].get("c"), Some(&Value::Int(2)), "{what}: counter");
        assert_eq!(
            db.execute_cypher("MATCH (n:Thing {title: 'b'}) RETURN n")
                .expect("lookup")
                .len(),
            1,
            "{what}: B-tree lookup"
        );
    };
    exact(&mut db, "in force");
    use coordinode_modality::IndexStore as _;
    let deadline = std::time::Instant::now() + WAIT;
    while coordinode_modality::LocalIndexStore::new(db.engine())
        .list_definitions()
        .expect("definitions")
        .iter()
        .any(|def| !def.selection.is_empty())
    {
        assert!(std::time::Instant::now() < deadline, "parts left unfolded");
        std::thread::sleep(Duration::from_millis(10));
    }
    exact(&mut db, "folded");

    // Closing joins every executor, the stale one among them.
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(user_named(&db, "Task").implies(), ["Thing"]);
    exact(&mut db, "reopened");
}

/// The schema of label `name` as the catalog holds it.
#[track_caller]
fn user_named(db: &Database, name: &str) -> LabelSchema {
    db.label_schemas()
        .expect("schemas")
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("the catalog lists no {name}"))
}

/// A publication under a client operation takes effect once: retrying it
/// after a lost reply answers with the operation's outcome instead of a
/// revision conflict, another package under the same number is told
/// apart, and an unchanged package records nothing under its operation.
#[test]
fn a_publication_retried_under_its_operation_answers_with_its_outcome() {
    use crate::operation::{IssuerId, OperationOutcome, Resolve};
    let (db, _dir) = open();
    let first = db.publish_schema(package()).expect("publish");
    db.await_schema(&first, WAIT).expect("await");
    let issuer = db.enroll_issuer(IssuerId([0x41; 16])).expect("enroll");

    let mut change = package();
    change.labels[0].schema = user(Some("age"));
    change.labels[0].intent = Intent::Change {
        expected_revision: user_schema(&db).schema_revision,
    };
    change.constraints.clear();
    change.edge_types.clear();
    let descriptor = issuer.next().expect("descriptor");
    let changed = db
        .publish_schema_as(change.clone(), &descriptor)
        .expect("change");
    assert!(changed.committed);

    // The reply was lost: the same call again changes nothing and says how
    // the first one ended.
    match db.publish_schema_as(change.clone(), &descriptor) {
        Err(DatabaseError::OperationSettled {
            outcome,
            intent_differs,
            ..
        }) => {
            assert!(
                matches!(outcome, OperationOutcome::Committed { .. }),
                "{outcome:?}"
            );
            assert!(!intent_differs);
        }
        other => panic!("expected the settled operation, got {other:?}"),
    }
    let mut other = change;
    other.labels[0].schema = user(Some("level"));
    other.labels[0].intent = Intent::Change {
        expected_revision: changed.objects[0].revision,
    };
    assert!(matches!(
        db.publish_schema_as(other, &descriptor),
        Err(DatabaseError::OperationSettled {
            intent_differs: true,
            ..
        })
    ));

    let unchanged = issuer.next().expect("descriptor");
    let mut same = package();
    same.labels[0].schema = user(Some("age"));
    assert!(
        !db.publish_schema_as(same, &unchanged)
            .expect("no-op")
            .committed
    );
    assert_eq!(
        db.resolve_operation(&unchanged, Resolve::Lookup)
            .expect("resolve"),
        OperationOutcome::Unknown,
        "nothing was committed under the operation"
    );
}

/// A publication overlapping a change whose fold a commit in flight holds
/// back waits for it and commits once, under its one operation; what it
/// proves is not waited for.
/// Bug prevented: it was refused, or not, by whether a commit was in flight.
#[test]
fn a_publication_waits_for_the_fold_it_overlaps() {
    use crate::operation::{IssuerId, OperationOutcome};
    use std::sync::mpsc::channel;

    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE NODE TYPE Chore WITH (title: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let engine = db.engine_shared();
    let (admitted, admission) = channel();
    let (end, ended) = channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        std::thread::spawn(move || {
            let oracle = engine.oracle().expect("oracle");
            let (_, held) = engine
                .pending_commits()
                .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                .expect("hold a commit in flight");
            admitted.send(()).expect("the proof waits for it");
            ended.recv().unwrap_or_default();
            drop(held);
        });
        admission.recv().expect("the commit is admitted");
    }));
    put_in_force_beside(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");

    let issuer = db.enroll_issuer(IssuerId([0x42; 16])).expect("enroll");
    let descriptor = issuer.next().expect("descriptor");
    let mut chore = user_named(&db, "Chore");
    let expected_revision = chore.schema_revision;
    chore.set_implies(vec!["Thing".into()]);
    let change = SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: chore,
            intent: Intent::Change { expected_revision },
        }],
        ..SchemaPackage::default()
    };
    let (parked, waits) = channel();
    *coordinode_query::index::lifecycle::ON_FOLD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    let published = std::thread::scope(|scope| {
        let publishing = scope.spawn(|| db.publish_schema_as(change.clone(), &descriptor));
        waits.recv_timeout(WAIT).expect("it waits");
        let beside = db.publish_schema(package()).expect("shares nothing");
        assert!(beside.committed, "published beside the wait: {beside:?}");
        assert!(!publishing.is_finished(), "the overlapping one still waits");
        end.send(()).expect("the commit is in flight");
        publishing.join().expect("the publication ends")
    })
    .expect("publish");
    assert!(published.committed);
    db.await_schema(&published, WAIT).expect("await");
    assert_eq!(user_named(&db, "Chore").implies(), ["Thing"]);

    match db.publish_schema_as(change, &descriptor) {
        Err(DatabaseError::OperationSettled {
            outcome: OperationOutcome::Committed { .. },
            intent_differs: false,
            ..
        }) => {}
        other => panic!("published again: {other:?}"),
    }
}

/// A type implying a label another type implies too commits at its first
/// attempt, though the other's implication came into view between the
/// opening of its transaction and its admission: the two share a parent and
/// nothing else.
/// Bug prevented: admission found the other type in the newer catalog, read
/// it in the older view, and the commit was refused for a revision the new
/// type does not depend on.
#[test]
fn a_sibling_put_in_force_beside_a_definition_does_not_refuse_it() {
    use coordinode_core::graph::types::Value;
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    use std::sync::mpsc::channel;

    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    // A commit held in flight across the activation of Task's implication
    // keeps that activation out of every view opened meanwhile.
    let engine = db.engine_shared();
    let (admitted, admission) = channel();
    let (end, ended) = channel::<()>();
    let (released, release) = channel();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        std::thread::spawn(move || {
            let oracle = engine.oracle().expect("oracle");
            let (_, held) = engine
                .pending_commits()
                .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                .expect("hold a commit in flight");
            admitted.send(()).expect("the proof waits for it");
            ended.recv().unwrap_or_default();
            drop(held);
            released.send(()).unwrap_or_default();
        });
        admission.recv().expect("the commit is admitted");
    }));
    put_in_force_beside(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");

    let mut errand = LabelSchema::new_node_id("Errand");
    errand.add_property(PropertyDef::new("title", PropertyType::String));
    errand.set_implies(vec!["Thing".into()]);
    db.bind_declared_labels(None, std::iter::once(&errand), std::iter::empty())
        .expect("bind");
    let mut txn = db.begin_catalog_txn();
    // Asked of another transaction of the same view: a read in the
    // definition's own would be a dependency the product did not state.
    let task = LocalSchemaStore::new(db.engine())
        .load_label_txn(&mut db.begin_catalog_txn(), "Task", None)
        .expect("read Task")
        .expect("Task is declared");
    assert!(
        task.implies().is_empty() && task.candidate_changes_implies(),
        "the definition's view holds the implication as a candidate: {task:?}"
    );

    end.send(()).expect("the commit is in flight");
    release.recv_timeout(WAIT).expect("the commit ended");
    assert_eq!(
        user_named(&db, "Task").implies(),
        ["Thing"],
        "in force for whoever reads the catalog now"
    );

    let staged = db
        .stage_declarations(
            &mut txn,
            &super::Declarations {
                labels: vec![(errand, super::Existing::Refuse)],
                ..super::Declarations::default()
            },
        )
        .unwrap_or_else(|_| panic!("the definition is not admitted"));
    // Another commit in flight below the definition's own, as the fold of
    // Task's change may be: the definition commits beside it, and the views
    // stay below both until it ends.
    let (held_at, in_flight) = db
        .engine()
        .pending_commits()
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("hold a commit in flight");
    let published = db
        .finish_publication(txn, staged)
        .unwrap_or_else(|refused| panic!("the first attempt was refused: {refused:?}"));
    let defined_at = published.report.in_force_ts.expect("committed");
    assert!(defined_at > held_at, "{defined_at} above {held_at}");
    let in_view = published.in_view.as_ref().expect("a commit to view");
    assert!(!in_view.is_met(), "a view holds what is above the commit");
    let listed: Vec<_> = db
        .label_schemas()
        .expect("schemas")
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert_eq!(listed, ["Task", "Thing"], "the view below the definition");
    drop(in_flight);
    let readiness = db.await_schema(&published.report, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");

    assert_eq!(user_named(&db, "Task").implies(), ["Thing"]);
    assert_eq!(user_named(&db, "Errand").implies(), ["Thing"]);
    for create in [
        "CREATE (:Task {title: 't'})",
        "CREATE (:Errand {title: 'e'})",
    ] {
        db.execute_cypher(create).expect(create);
    }
    let titles: Vec<_> = db
        .execute_cypher("MATCH (n:Thing) RETURN n.title AS title ORDER BY title")
        .expect("members")
        .iter()
        .map(|row| row.get("title").cloned())
        .collect();
    assert_eq!(
        titles,
        ["e", "t"].map(|title| Some(Value::String(title.into()))),
        "one node of each type is carried by the label both imply"
    );
}

/// A definition whose label is defined by another between its staging and its
/// commit is refused as a conflict to run again; run again it is refused as
/// already defined, and the other definition stands.
/// Bug prevented: definitions share the database, so the loser no longer
/// meets the winner before its own commit; an untyped refusal there would
/// read as a failure of the store.
#[test]
fn a_definition_meeting_another_of_its_label_at_the_commit_conflicts() {
    let (db, _dir) = open();
    let declared = super::Declarations {
        labels: vec![(user(None), super::Existing::Refuse)],
        ..super::Declarations::default()
    };
    let mut other = 0;
    let lost = db.attempt_publication(&declared, db.default_budget(), || {
        other = db.define_label(user(Some("age")))?;
        Ok(())
    });
    match lost {
        Err(DatabaseError::TransactionConflict {
            transaction: None, ..
        }) => {}
        Err(refused) => panic!("refused as something else: {refused:?}"),
        Ok(_) => panic!("both definitions were made"),
    }
    let stands = user_named(&db, "User");
    assert_eq!(stands.schema_revision, other);
    assert!(stands.properties.contains_key("age"));
    match db.define_label(user(None)) {
        Err(DatabaseError::CatalogObjectExists {
            object: CatalogObject::Label,
            name,
        }) => assert_eq!(name, "User"),
        answered => panic!("defined twice: {answered:?}"),
    }
}

/// Equal packages published at once converge on one set of objects: each
/// call either publishes, keeps what the other published, or meets a
/// retriable conflict; the catalog ends with one label, one constraint
/// and one build for it, never a hidden duplicate. A different package
/// published at once over the same names is refused, never merged.
#[test]
fn concurrent_publications_converge_or_conflict() {
    let (db, _dir) = open();
    let db = std::sync::Arc::new(db);
    let outcomes: Vec<_> = (0..4)
        .map(|i| {
            let db = std::sync::Arc::clone(&db);
            std::thread::spawn(move || {
                let mut package = package();
                if i == 3 {
                    package.labels[0].schema = user(Some("age"));
                }
                db.publish_schema(package)
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().expect("thread"))
        .collect();
    for (i, outcome) in outcomes.iter().enumerate() {
        match outcome {
            Ok(_) => {}
            Err(
                DatabaseError::TransactionConflict { .. }
                | DatabaseError::InvariantRefused { .. }
                | DatabaseError::CatalogObjectDiffers { .. },
            ) => {}
            Err(other) => panic!("publication {i}: {other:?}"),
        }
    }
    let settled = db.publish_schema(package());
    let settled = match settled {
        Ok(p) => p,
        // The differing package won: the equal one now differs from it.
        Err(DatabaseError::CatalogObjectDiffers { .. }) => {
            let mut other = package();
            other.labels[0].schema = user(Some("age"));
            db.publish_schema(other)
                .expect("the winner's package is in place")
        }
        Err(e) => panic!("{e:?}"),
    };
    db.await_schema(&settled, WAIT).expect("await");
    assert_eq!(db.label_schemas().unwrap().len(), 1);
    let constraints = db.constraints().unwrap();
    let names: Vec<_> = constraints
        .iter()
        .map(|c| c.constraint.name.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["user_email", "user_handle"],
        "no duplicate constraint"
    );
    let builds: Vec<_> = db
        .index_build_status()
        .unwrap()
        .into_iter()
        // Every store keeps its built-in label lookup besides.
        .filter(|b| !b.index.as_ref().is_some_and(|i| i.builtin))
        .collect();
    assert_eq!(builds.len(), 2, "one build per constraint: {builds:?}");
}

/// A real competing writer still meets a conflict: publication A stages its
/// declaration of a label from one catalog read, publication B commits a
/// different declaration of the same name meanwhile, and A's commit is
/// refused as a retriable conflict. B's declaration stays, not silently
/// overwritten by what A read before it.
#[test]
fn a_publication_staged_before_a_competing_commit_is_refused() {
    let (db, _dir) = open();
    let declared = super::Declarations {
        labels: vec![(user(None), super::Existing::from(Intent::Ensure))],
        ..super::Declarations::default()
    };
    db.bind_declared_labels(
        None,
        declared.labels.iter().map(|(schema, _)| schema),
        std::iter::empty(),
    )
    .expect("bind");
    let mut txn = db.begin_catalog_txn();
    let staged = db.stage_declarations(&mut txn, &declared).expect("stage");

    let competing = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: user(Some("age")),
                intent: Intent::Ensure,
            }],
            ..SchemaPackage::default()
        })
        .expect("the competing publication");
    assert!(competing.committed);

    match db.finish_publication(txn, staged) {
        Err(DatabaseError::TransactionConflict { .. }) => {}
        other => panic!("the staged publication must meet a conflict: {other:?}"),
    }
    let schema = db
        .label_schemas()
        .unwrap()
        .into_iter()
        .find(|s| s.name == "User")
        .expect("the label");
    assert!(
        schema.properties.contains_key("age"),
        "the competing declaration stays: {schema:?}"
    );
}

/// A lone writer's publication in a namespace whose label lookup nobody
/// provisioned yet (a member's session opened while it did not lead) is not
/// refused when the member's background provisioning of the lookup commits
/// between the publication taking its identities and its commit: the two
/// draw from one index allocator, so the publication provisions the lookup
/// itself before it allocates, and the background work then writes nothing.
/// A package that changes nothing provisions nothing.
#[cfg(all(feature = "replication", feature = "tenancy"))]
#[tokio::test(flavor = "multi_thread")]
async fn background_lookup_provisioning_does_not_refuse_a_lone_publication() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (host, session) = unprovisioned_session(dir.path()).await;

    let unchanged = session
        .publish_schema(SchemaPackage::default())
        .expect("an empty package");
    assert!(!unchanged.committed);
    assert!(
        !session.has_label_lookup(),
        "a package that changes nothing provisioned the lookup"
    );

    let mut strict = LabelSchema::new_node_id("SwEvent");
    strict.set_mode(SchemaMode::Strict);
    strict.add_property(PropertyDef::new("event_id", PropertyType::String));
    let declared = super::Declarations {
        labels: vec![(strict, super::Existing::from(Intent::Ensure))],
        ..super::Declarations::default()
    };
    session
        .bind_declared_labels(
            None,
            declared.labels.iter().map(|(schema, _)| schema),
            std::iter::empty(),
        )
        .expect("bind");
    let mut txn = session.begin_catalog_txn();
    let staged = session
        .stage_declarations(&mut txn, &declared)
        .expect("stage");
    // The member's background work provisions the lookup now: after the
    // publication took its identities, before it commits.
    session
        .ensure_label_lookup()
        .expect("the background provisioning");
    let published = session
        .finish_publication(txn, staged)
        .expect("the lone writer's publication is not refused")
        .report;
    assert!(published.committed);
    assert_settled(&session, &published);
    drop(session);
    host.shutdown().await.expect("shut the member down");
}

/// A first implication in a namespace without its label lookup is not
/// refused: the publication provisions the lookup before it draws from the
/// allocator, after its catalog read, and the candidate's parts are proposed
/// on that lookup as it stands, not refused as a write past the snapshot.
/// FLEXIBLE labels declared without a proof provision nothing.
#[cfg(all(feature = "replication", feature = "tenancy"))]
#[tokio::test(flavor = "multi_thread")]
async fn a_first_implication_in_a_namespace_without_its_lookup_is_not_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (host, session) = unprovisioned_session(dir.path()).await;
    let flexible = |name: &str| {
        let mut schema = LabelSchema::new_node_id(name);
        schema.set_mode(SchemaMode::Flexible);
        LabelDeclaration {
            schema,
            intent: Intent::Ensure,
        }
    };
    let declared = session
        .publish_schema(SchemaPackage {
            labels: vec![flexible("Task"), flexible("Thing")],
            ..SchemaPackage::default()
        })
        .expect("declare the labels");
    assert!(declared.committed);
    assert!(
        !session.has_label_lookup(),
        "FLEXIBLE labels without a proof provisioned the lookup"
    );

    let mut task = user_named(&session, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let changed = session
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("the lone writer's implication is not refused");
    assert!(changed.committed);
    assert!(
        changed.objects[0].operation.is_some(),
        "the implication is certified"
    );
    // Both the implication and the lookup come to an end, not only commit:
    // the lookup's build may read its definition before the publication
    // commits and has to finish under the selection it changed.
    assert_settled(&session, &changed);
    drop(session);
    host.shutdown().await.expect("shut the member down");
}

/// Create `:Thing(title)` as a B-tree index while a transaction older than
/// it is open, so its build waits before its first page; returns that
/// transaction and the statement creating the index, which answers once the
/// build ends.
fn hold_a_btree_build(
    db: &std::sync::Arc<Database>,
) -> (
    coordinode_core::txn::command::TransactionId,
    std::thread::JoinHandle<Result<(), String>>,
) {
    use coordinode_query::index::BuildPhase;
    let older = db.begin_transaction().expect("an older transaction");
    let creating = {
        let db = std::sync::Arc::clone(db);
        std::thread::spawn(move || {
            db.execute_cypher_shared(
                "CREATE INDEX thing_title ON :Thing(title)",
                None,
                None,
                None,
                None,
            )
            .map(|_| ())
            .map_err(|e| e.to_string())
        })
    };
    let deadline = std::time::Instant::now() + WAIT;
    while !db
        .index_build_status()
        .expect("the builds")
        .iter()
        .any(|b| {
            b.phase == Some(BuildPhase::AwaitingOlderTransactions)
                && b.index
                    .as_ref()
                    .is_some_and(|i| i.name.as_deref() == Some("thing_title"))
        })
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the build never waited"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    (older, creating)
}

/// The things `db` answers holding `title`, through the `:Thing(title)`
/// index once it serves.
fn things_titled(db: &Database, title: &str) -> i64 {
    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher_shared(
            &format!("MATCH (n:Thing) WHERE n.title = '{title}' RETURN count(n) AS c"),
            None,
            None,
            None,
            None,
        )
        .expect("the query");
    match rows.rows[0].get("c") {
        Some(Value::Int(c)) => *c,
        other => panic!("not a count: {other:?}"),
    }
}

/// The nodes holding `title` in the `:Thing(title)` index as it stands, in
/// every key scope the facts in force read: what the index itself holds,
/// whatever a query filters out after it.
fn thing_title_holders(db: &Database, title: &str) -> Vec<u64> {
    use coordinode_modality::{IndexStore as _, Interpretation, LocalIndexStore};
    let store = LocalIndexStore::new(db.engine());
    let id = store
        .resolve_name("thing_title")
        .expect("resolve")
        .expect("the index");
    // The definition and its entries at one view: a fold between two reads
    // would move entries between the scopes picked and the ones scanned.
    let mut txn = db.begin_catalog_txn();
    let def = store
        .definition_in(&mut txn, id)
        .expect("load")
        .expect("the definition");
    let scopes: Vec<_> = match def.selection.first() {
        Some(part) => def
            .eligible_scopes(part.label, Interpretation::InForce)
            .to_vec(),
        None => vec![def.generation],
    };
    let budget = coordinode_core::budget::QueryBudget::new(
        coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
    );
    let mut ids = Vec::new();
    for scope in scopes {
        ids.extend(
            store
                .scan_exact(
                    &mut txn,
                    &def.in_scope(scope),
                    &[coordinode_core::graph::types::Value::String(title.into())],
                    &budget,
                )
                .expect("scan")
                .expect("indexable")
                .into_iter()
                .map(coordinode_core::graph::node::NodeId::as_raw),
        );
    }
    ids.sort_unstable();
    ids
}

/// Require the `:Thing(title)` index published ready.
fn assert_thing_title_published(db: &Database) {
    use coordinode_query::index::BuildState;
    let build = db
        .index_build_status()
        .expect("the builds")
        .into_iter()
        .find(|b| {
            b.index
                .as_ref()
                .is_some_and(|i| i.name.as_deref() == Some("thing_title"))
        })
        .expect("the index's build");
    assert_eq!(
        build.record.map(|r| r.state),
        Some(BuildState::Published),
        "the index is not published"
    );
}

/// A change of what a type implies published while a B-tree index of the
/// label it adds carriers to is being built moves only the index's parts:
/// the build goes on under the definition as it stands and publishes it,
/// and the index finds the carriers the change adds once it is in force.
#[test]
fn an_implication_published_during_a_btree_build_is_built_on() {
    let (mut db, _dir) = open();
    for statement in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE (:Thing {title: 'thing'})",
        "CREATE (:Task {title: 'task'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let db = std::sync::Arc::new(db);
    let (older, creating) = hold_a_btree_build(&db);

    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(vec!["Thing".into()]);
    let changed = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("the implication");
    assert!(changed.committed);
    db.rollback_transaction(older)
        .expect("end the older transaction");

    creating
        .join()
        .expect("the creating statement")
        .expect("the index is created");
    let ready = db
        .await_schema(&changed, WAIT)
        .expect("await the implication");
    assert!(
        ready.all_ready(),
        "the implication is not in force: {ready:?}"
    );
    assert_thing_title_published(&db);
    assert_eq!(things_titled(&db, "thing"), 1);
    assert_eq!(
        things_titled(&db, "task"),
        1,
        "the task the change made a thing is not found"
    );
    assert_eq!(
        thing_title_holders(&db, "task").len(),
        1,
        "the index does not hold the task the change made a thing"
    );
}

/// The same with the implication taken away: the carrier the change removes
/// is not put back into the index by a page read before the change, and is
/// not found once the change is in force.
#[test]
fn an_implication_withdrawn_during_a_btree_build_leaves_its_carriers_out() {
    let (mut db, _dir) = open();
    for statement in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
        "CREATE (:Thing {title: 'thing'})",
        "CREATE (:Task {title: 'task'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let db = std::sync::Arc::new(db);
    assert_eq!(
        things_titled(&db, "task"),
        1,
        "the task is a thing at first"
    );
    let (older, creating) = hold_a_btree_build(&db);

    let mut task = user_named(&db, "Task");
    let revision = task.schema_revision;
    task.set_implies(Vec::new());
    let changed = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema: task,
                intent: Intent::Change {
                    expected_revision: revision,
                },
            }],
            ..SchemaPackage::default()
        })
        .expect("the change");
    assert!(changed.committed);
    db.rollback_transaction(older)
        .expect("end the older transaction");

    creating
        .join()
        .expect("the creating statement")
        .expect("the index is created");
    let ready = db.await_schema(&changed, WAIT).expect("await the change");
    assert!(ready.all_ready(), "the change is not in force: {ready:?}");
    assert_thing_title_published(&db);
    assert_eq!(things_titled(&db, "thing"), 1);
    assert_eq!(
        things_titled(&db, "task"),
        0,
        "the task the change took out of things is still found"
    );
    // What the index holds, not only what a query keeps after filtering:
    // no scope the facts in force read has the task the change took out.
    assert!(
        thing_title_holders(&db, "task").is_empty(),
        "the index still holds the task the change took out of things"
    );
}

/// Require `publication` in force on `db` and the namespace's label lookup
/// published ready, each waited for to its outcome.
#[cfg(all(feature = "replication", feature = "tenancy"))]
fn assert_settled(db: &Database, publication: &super::SchemaPublication) {
    let ready = db
        .await_schema(publication, WAIT)
        .expect("await the publication");
    assert!(
        ready.all_ready(),
        "the publication is not in force: {ready:?}"
    );
    let lookup = db
        .index_build_status()
        .expect("the builds")
        .into_iter()
        .find(|b| b.index.as_ref().is_some_and(|i| i.builtin))
        .expect("the lookup's build")
        .generation;
    let lookup = db
        .index_build(lookup, WAIT)
        .expect("the lookup's build")
        .expect("a build of the lookup");
    assert_eq!(
        lookup.record.map(|r| r.state),
        Some(coordinode_query::index::BuildState::Published),
        "the lookup is not published"
    );
}

/// A member of a group of one, with a namespace `fresh` and a session of it
/// opened directly, as one a member opened while it did not lead: the
/// member's session starter, which provisions the label lookup at open, is
/// not run, and nothing provisions it but the test.
#[cfg(all(feature = "replication", feature = "tenancy"))]
async fn unprovisioned_session(
    dir: &std::path::Path,
) -> (crate::replication::ReplicatedDatabase, Database) {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let host = crate::replication::ReplicatedDatabase::open(
        &config,
        crate::replication::MemberOptions::new(1),
        None,
    )
    .await
    .expect("open the member");
    host.database()
        .read()
        .create_namespace("fresh")
        .expect("create the namespace");
    let session = host
        .database()
        .read()
        .session("fresh")
        .expect("open the session");
    assert!(
        !session.has_label_lookup(),
        "the session opens without its lookup"
    );
    (host, session)
}

/// A change of a label whose candidate is still being proved is refused,
/// naming the operation to wait for or cancel; cancelling withdraws it.
#[test]
fn a_label_being_certified_cannot_be_changed_until_it_ends() {
    let (db, _dir) = open();
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let published = db.publish_schema(strict_user()).expect("publish");
    let operation = published.objects[0].operation.expect("operation");

    let mut change = strict_user();
    change.labels[0]
        .schema
        .add_property(PropertyDef::new("age", PropertyType::Int));
    change.labels[0].intent = Intent::Change {
        expected_revision: published.objects[0].revision,
    };
    assert!(matches!(
        db.publish_schema(change).unwrap_err(),
        DatabaseError::CatalogRefused(ref why) if why.contains("still being certified")
    ));

    assert!(db.cancel_index_build(operation).expect("cancel"));
    drop(older);
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(matches!(
        readiness.of(CatalogObject::Label, "User"),
        Some(Readiness::Failed(_))
    ));
    let schema = user_schema(&db);
    assert!(schema.candidate().is_none());
    assert_eq!(schema.mode, SchemaMode::Flexible);
}

/// A relationship committed between the staging of its type's definition and
/// the commit is met there: a definition it does not fit is refused and not
/// published, one it fits is.
#[test]
fn a_definition_meets_a_relationship_committed_after_its_staging() {
    for fits in [false, true] {
        let (db, _dir) = open();
        let mut schema = EdgeTypeSchema::new("KNOWS");
        schema.set_temporal(!fits);
        let declared = super::Declarations {
            edge_types: vec![(schema, super::Existing::Ensure)],
            ..super::Declarations::default()
        };
        let published = db.attempt_publication(&declared, db.default_budget(), || {
            db.execute_cypher_shared("CREATE (:User)-[:KNOWS]->(:User)", None, None, None, None)
                .map(|_| ())
        });
        let defined = db.edge_type_schemas().unwrap().len();
        match published {
            Ok(_) => assert!(fits && defined == 1, "published over it: {defined}"),
            Err(DatabaseError::CatalogRefused(why)) => {
                assert!(!fits && defined == 0, "{why}");
                assert!(why.contains("KNOWS"), "{why}");
            }
            Err(refused) => panic!("refused as something else: {refused:?}"),
        }
        let read = db
            .execute_cypher_shared("MATCH ()-[r]->() RETURN r", None, None, None, None)
            .unwrap();
        assert_eq!(read.rows.len(), 1, "fits: {fits}");
    }
}

/// An attempt cancelled once everything is staged publishes nothing, though
/// what it would check is over at once: its commit ends with the call.
#[test]
fn a_definition_cancelled_at_its_commit_is_not_published() {
    use coordinode_core::budget::BudgetStop;
    let (db, _dir) = open();
    db.execute_cypher_shared("CREATE (:User)-[:KNOWS]->(:User)", None, None, None, None)
        .unwrap();
    let mut schema = EdgeTypeSchema::new("KNOWS");
    schema.add_property(PropertyDef::new("w", PropertyType::Int));
    let declared = super::Declarations {
        edge_types: vec![(schema, super::Existing::Ensure)],
        ..super::Declarations::default()
    };
    let budget = db.default_budget();
    let cancelled = std::sync::Arc::clone(&budget);
    let ended = db.attempt_publication(&declared, budget, || {
        cancelled.cancel();
        Ok(())
    });
    assert!(matches!(
        ended,
        Err(DatabaseError::Budget(BudgetStop::Cancelled))
    ));
    assert!(db.edge_type_schemas().unwrap().is_empty());
    db.attempt_publication(&declared, db.default_budget(), || Ok(()))
        .map(|_| ())
        .expect("the same attempt, not cancelled");
    assert_eq!(db.edge_type_schemas().unwrap().len(), 1);
}
