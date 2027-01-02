//! What publishing a schema package really allocates, against the limit it is
//! published under: memory taken before it was charged shows even when the
//! publication is refused in the end.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, CancelFlag, DEFAULT_QUERY_MEMORY_LIMIT};
use coordinode_core::schema::definition::{
    ConstraintKind, EdgeTypeSchema, LabelSchema, PropertyDef, PropertyType, SchemaMode,
};
use coordinode_embed::operation::{IssuerId, OperationOutcome, Resolve};
use coordinode_embed::{
    Database, DatabaseError, EdgeTypeDeclaration, Intent, LabelDeclaration, PackageConstraint,
    PublishOptions, SchemaCalls, SchemaPackage,
};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_test_fixtures::alloc_peak::{Held, held_against};

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// The handles of a small publication, whatever it declares.
const HANDLES: u64 = 256 << 10;

/// A database that compacts nothing, so no block of the shared cache is freed
/// by the publication measured, with the built-in label lookup in force.
fn open() -> Database {
    let mut config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
        "memory",
        std::path::Path::new("/package-memory"),
        Media::Ram,
        Durability::Volatile,
        Tier::Memory,
    )])
    .with_fs(Arc::new(lsm_tree::fs::MemFs::new()));
    config.compaction_workers = 0;
    let db = Database::open_with_config(config).expect("open");
    let first = db
        .publish_schema(SchemaPackage {
            constraints: vec![unique("First", "id".into())],
            ..SchemaPackage::default()
        })
        .expect("the first package");
    db.await_schema(&first, core::time::Duration::from_secs(60))
        .expect("in force");
    db
}

fn unique(label: &str, property: String) -> PackageConstraint {
    PackageConstraint {
        name: None,
        label: label.into(),
        properties: vec![property],
        kind: ConstraintKind::Unique,
        scope: None,
        on_duplicate_rename: None,
    }
}

/// The `at`-th property of a wide type: a kilobyte of name.
fn wide(at: usize) -> String {
    format!("{at:04}{}", "p".repeat(1020))
}

/// A type of `properties` wide properties implying `implies`.
fn wide_type(name: &str, properties: usize, implies: &[&str]) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_mode(SchemaMode::Flexible);
    for at in 0..properties {
        schema.add_property(PropertyDef::new(wide(at), PropertyType::String));
    }
    schema.set_implies(implies.iter().map(|&l| l.into()).collect());
    schema
}

/// Two wide types, one implying the other, an edge type and constraints with
/// names as wide: about three megabytes of declarations.
fn wide_package() -> SchemaPackage {
    let label = |schema| LabelDeclaration {
        schema,
        intent: Intent::Ensure,
    };
    let mut edge = EdgeTypeSchema::new("CONTAINS");
    for at in 0..256 {
        edge.add_property(PropertyDef::new(wide(at), PropertyType::String));
    }
    SchemaPackage {
        labels: vec![
            label(wide_type("Thing", 512, &[])),
            label(wide_type("Goal", 513, &["Thing"])),
        ],
        edge_types: vec![EdgeTypeDeclaration {
            schema: edge,
            intent: Intent::Ensure,
        }],
        constraints: (0..32).map(|at| unique("Goal", wide(at))).collect(),
    }
}

/// What a refused call held stayed within `limit`.
fn assert_within(held: &Held, limit: u64, what: &str) {
    eprintln!("{what}, limit {limit}: peak {}", held.transient);
    assert!(held.transient > 0, "the allocator records nothing");
    assert!(
        held.transient as u64 <= limit + HANDLES,
        "{what}: {} bytes held under a limit of {limit}",
        held.transient
    );
}

fn labels_of(db: &Database) -> Vec<LabelSchema> {
    db.label_schemas().expect("schemas")
}

/// A publication under a client operation is refused before it holds a copy
/// of its package, at whatever part of staging the limit ends it, and leaves
/// neither a definition nor a record of the operation. With room for all of
/// it the very same operation publishes exactly the package.
/// Bug prevented: the package was encoded whole for the operation's intent,
/// and copied for staging, before any budget was asked.
#[test]
fn a_package_is_paid_for_before_it_is_copied() {
    let mut db = open();
    let before = labels_of(&db);
    let issuer = db.enroll_issuer(IssuerId([0x51; 16])).expect("enroll");
    let descriptor = issuer.next().expect("descriptor");
    let package = wide_package();
    // A publication binds the names of its labels by a commit before its own,
    // in the store's buffers: this one leaves the rest nothing to bind.
    db.set_query_memory_limit(64 << 10).expect("a limit");
    let bound = db.publish_schema_as(package.clone(), &descriptor);
    assert!(
        matches!(bound, Err(DatabaseError::Budget(BudgetStop::Memory { .. }))),
        "{bound:?}"
    );

    // From no room for one name to most of what staging needs, so the limit
    // ends it at the digest, the labels, the edge type and the constraints.
    for limit in (0..8).map(|step| (64 << 10) << step) {
        let given = package.clone();
        db.set_query_memory_limit(limit).expect("a limit");
        let (outcome, held) = held_against(Arc::new(move || limit), || {
            db.publish_schema_as(given, &descriptor)
        });
        match outcome {
            Err(DatabaseError::Budget(BudgetStop::Memory { .. })) => {
                assert_within(&held, limit, "the wide package");
            }
            // Enough already; what it published is checked below. Its peak
            // holds the store's own commit buffers too, which no publication
            // pays for.
            Ok(published) => {
                assert!(published.committed);
                assert!(
                    limit > 3 << 20,
                    "published within {limit}: the copies were not paid for"
                );
                break;
            }
            other => panic!("limit {limit}: {other:?}"),
        }
        assert_eq!(labels_of(&db), before, "limit {limit}");
        assert_eq!(
            db.resolve_operation(&descriptor, Resolve::Lookup)
                .expect("resolve"),
            OperationOutcome::Unknown,
            "limit {limit}"
        );
    }

    db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
        .expect("the default");
    match db.publish_schema_as(package.clone(), &descriptor) {
        Ok(published) => assert!(published.committed),
        Err(DatabaseError::OperationSettled {
            outcome: OperationOutcome::Committed { .. },
            intent_differs: false,
            ..
        }) => {}
        other => panic!("{other:?}"),
    }
    let published = labels_of(&db);
    for declared in &package.labels {
        let stored = published
            .iter()
            .find(|l| l.name == declared.schema.name)
            .expect("published");
        assert!(
            stored.is_declared_by(&declared.schema),
            "{}",
            declared.schema.name
        );
    }
    let goal = published.iter().find(|l| l.name == "Goal").expect("Goal");
    let constrained: Vec<&String> = goal
        .constraints()
        .iter()
        .flat_map(|c| &c.properties)
        .collect();
    assert_eq!(
        constrained,
        (0..32)
            .map(wide)
            .collect::<Vec<_>>()
            .iter()
            .collect::<Vec<_>>()
    );
}

/// The retry of a publication whose reply was lost, and another package under
/// its number, are each told from the operation's record without a copy of
/// the package.
#[test]
fn a_settled_package_is_answered_without_copying_it() {
    let mut db = open();
    let issuer = db.enroll_issuer(IssuerId([0x52; 16])).expect("enroll");
    let descriptor = issuer.next().expect("descriptor");
    let package = wide_package();
    db.publish_schema_as(package.clone(), &descriptor)
        .expect("publish");

    const LIMIT: u64 = 64 << 10;
    db.set_query_memory_limit(LIMIT).expect("a limit");
    let mut other = package.clone();
    other.constraints.pop();
    for (given, differs) in [(package, false), (other, true)] {
        let (outcome, held) = held_against(Arc::new(|| LIMIT), || {
            db.publish_schema_as(given, &descriptor)
        });
        assert_within(&held, LIMIT, "a settled package");
        match outcome {
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Committed { .. },
                intent_differs,
                ..
            }) => assert_eq!(intent_differs, differs),
            other => panic!("{other:?}"),
        }
    }
}

/// The bytes of the one long name of a package that has nothing else: more
/// than what a refusal may hold past its limit, and no more than leaves the
/// default limit room for the most a definition of it could decode to.
const LONG: usize = 3 << 18;

/// An edge type of a short name told apart by a property of a long one is
/// refused before the copies its staging makes, wherever the limit falls, and
/// published once they fit: to compare what identifies an edge with what was
/// declared takes no copy of the property's name.
/// Bug prevented: each check of the identity copied that name, which the
/// type's own name paid for.
#[test]
fn a_long_discriminator_is_compared_without_copying_it() {
    let mut db = open();
    let column = "d".repeat(LONG);
    let mut edge = EdgeTypeSchema::new("AT");
    edge.add_property(PropertyDef::new(column.clone(), PropertyType::Int).not_null());
    edge.resolve_identity(Some(&column)).expect("identity");
    let copy = edge.held_bytes();
    assert!(copy > 3 * LONG as u64, "the key, the name and the identity");
    let package = SchemaPackage {
        edge_types: vec![EdgeTypeDeclaration {
            schema: edge.clone(),
            intent: Intent::Ensure,
        }],
        ..SchemaPackage::default()
    };

    // Short of the one copy staged; past it, with less room left than another
    // copy of the name takes; and the default, which also holds the most the
    // commit's own reading of the definition can need.
    for (limit, fits) in [
        (copy - 1, false),
        (copy + LONG as u64 / 2, false),
        (DEFAULT_QUERY_MEMORY_LIMIT, true),
    ] {
        let given = package.clone();
        db.set_query_memory_limit(limit).expect("a limit");
        let (outcome, held) = held_against(Arc::new(move || limit), || db.publish_schema(given));
        match outcome {
            Err(DatabaseError::Budget(BudgetStop::Memory { .. })) if !fits => {
                assert_within(&held, limit, "a long discriminator");
                assert_eq!(db.edge_type_schemas().expect("read"), []);
            }
            Ok(published) if fits => assert!(published.committed),
            other => panic!("limit {limit}: {other:?}"),
        }
    }
    let stored = db.edge_type_schemas().expect("read");
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].name, "AT");
    assert_eq!(stored[0].discriminator(), edge.discriminator());
}

/// A package naming an object twice is refused before a budget is open, so
/// without a copy of the name, given or derived, whatever its length; the
/// refusal quotes its start and size and nothing is published.
/// Bug prevented: the repeated name was copied whole, twice, for the text of
/// the refusal.
#[test]
fn a_long_name_declared_twice_is_refused_without_copying_it() {
    let mut db = open();
    const LIMIT: u64 = 64 << 10;
    db.set_query_memory_limit(LIMIT).expect("a limit");
    let before = labels_of(&db);
    let long = "c".repeat(LONG);
    let mut named = unique("Thing", "id".into());
    named.name = Some(long.clone());
    let constraints = |constraint: PackageConstraint| SchemaPackage {
        constraints: vec![constraint.clone(), constraint],
        ..SchemaPackage::default()
    };
    let label = LabelDeclaration {
        schema: LabelSchema::new_node_id(long.clone()),
        intent: Intent::Ensure,
    };
    let edge = EdgeTypeDeclaration {
        schema: EdgeTypeSchema::new(long.clone()),
        intent: Intent::Ensure,
    };
    let derived = format!("{} bytes", LONG + "Thing__unique".len());
    let whole = format!("{LONG} bytes");
    for (package, kind, size) in [
        (constraints(named), "constraint", &whole),
        (constraints(unique("Thing", long)), "constraint", &derived),
        (
            SchemaPackage {
                labels: vec![label.clone(), label],
                ..SchemaPackage::default()
            },
            "label",
            &whole,
        ),
        (
            SchemaPackage {
                edge_types: vec![edge.clone(), edge],
                ..SchemaPackage::default()
            },
            "edge type",
            &whole,
        ),
    ] {
        let (outcome, held) = held_against(Arc::new(|| LIMIT), || db.publish_schema(package));
        assert_within(&held, LIMIT, kind);
        match outcome {
            Err(DatabaseError::CatalogRefused(why)) => {
                assert!(
                    why.starts_with(&format!("the package declares {kind} '")),
                    "{why}"
                );
                assert!(why.ends_with(&format!("({size})' twice")), "{why}");
            }
            other => panic!("{kind}: {other:?}"),
        }
    }
    assert_eq!(labels_of(&db), before);
}

/// A publication cancelled before it was called publishes nothing and copies
/// nothing of its package, operation or not.
#[test]
fn a_package_cancelled_before_the_call_is_not_copied() {
    let db = open();
    let before = labels_of(&db);
    let issuer = db.enroll_issuer(IssuerId([0x53; 16])).expect("enroll");
    let options = PublishOptions {
        operation: Some(issuer.next().expect("descriptor")),
        actor: None,
    };
    let cancel = CancelFlag::new();
    cancel.cancel();
    let package = wide_package();
    let (outcome, held) = held_against(Arc::new(|| 0), || {
        SchemaCalls::lent(|_| Ok(&db))
            .ending(None, Some(cancel))
            .publish_schema(package, &options)
    });
    assert!(
        matches!(outcome, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{outcome:?}"
    );
    assert!(
        held.transient as u64 <= HANDLES,
        "{} bytes held by a call already cancelled",
        held.transient
    );
    assert_eq!(labels_of(&db), before);
}
