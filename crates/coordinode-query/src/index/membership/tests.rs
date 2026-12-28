use super::*;
use coordinode_core::schema::definition::{LabelSchema, PlacementPolicy};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};

fn test_engine(dir: &std::path::Path) -> StorageEngine {
    StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open engine")
}

/// `name` declared implying `implies`, at `revision`.
fn declared(name: &str, implies: &[&str], revision: u64) -> LabelSchema {
    let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    schema.schema_revision = revision;
    schema
}

/// The carriers found through the reverse implications are those a walk of
/// the whole catalog finds: a type reached two ways once, one implying the
/// label only by a candidate not at all, and none for a label nothing binds.
#[test]
fn carriers_by_reverse_implications_are_those_of_the_whole_catalog() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let schemas = LocalSchemaStore::new(&engine);
    let mut proposing = declared("Proposing", &[], 1);
    proposing.set_candidate(coordinode_core::schema::definition::LabelCandidate {
        properties: proposing.properties.clone(),
        mode: proposing.mode,
        implies: Some(vec!["Thing".to_string()]),
        operation: coordinode_core::index::identity::GenerationId::from_raw(5),
    });
    for schema in [
        declared("Thing", &[], 1),
        declared("Left", &["Thing"], 1),
        declared("Right", &["Thing"], 1),
        declared("Both", &["Left", "Right"], 1),
        declared("Apart", &["Elsewhere"], 1),
        proposing,
    ] {
        schemas.save_label(&schema).expect("declare");
    }
    // Held through every case, as the catalog's own work holds it: each cache
    // pins the view for itself alone, and its end lets collection move past.
    let (view, _pin) = schemas.pin_catalog_view();
    for (label, implying) in [("Thing", 3), ("Left", 1), ("Both", 0), ("Elsewhere", 1)] {
        let mut cache = CatalogMembership::at(&engine, view);
        let found = implied_carriers_at(&engine, view, label, &mut cache)
            .expect("carriers")
            .expect("bound");
        let mut walked = label_carriers_in(&engine, label, &mut cache)
            .expect("carriers")
            .expect("bound");
        walked.implying.sort();
        assert_eq!(found.label, walked.label, "{label}");
        assert_eq!(found.implying, walked.implying, "{label}");
        assert_eq!(found.implying.len(), implying, "{label}");
    }
    let mut cache = CatalogMembership::at(&engine, view);
    assert!(
        implied_carriers_at(&engine, view, "Nowhere", &mut cache)
            .expect("carriers")
            .is_none()
    );
}

/// The facts in force and the candidates of one view agree on a label no
/// change is published for, though its name is bound between the two reads:
/// for the view it has no identity, whether nothing had ever bound it or its
/// label had been dropped, and the next view has the new one. A statement of
/// the older view still finds the label it has just bound.
/// Bug prevented: the second read took the binding made after the view, and
/// an index worker prepared for a change nobody had published.
#[test]
fn a_label_bound_after_a_view_is_unknown_to_both_its_interpretations() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};

    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let schemas = LocalSchemaStore::new(&engine);
    let oracle = TimestampOracle::new();
    let dropped = schemas.bind_label("Dropped").expect("bind");
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    schemas
        .drop_label_txn(&mut txn, "Dropped")
        .expect("stage the drop");
    txn.commit(&CommitContext {
        write_concern: &WriteConcern::memory(),
        pipeline: None,
        id_gen: None,
    })
    .expect("drop");

    for label in ["New", "Dropped"] {
        let (view, _pin) = schemas.pin_catalog_view();
        let in_force = |view| {
            let mut cache = CatalogMembership::at(&engine, view);
            implied_carriers_at(&engine, view, label, &mut cache).expect("carriers")
        };
        let candidate = |view| {
            let mut cache = CatalogMembership::candidates_at(&engine, view);
            implied_carriers_at(&engine, view, label, &mut cache).expect("carriers")
        };
        assert_eq!(in_force(view), None, "{label} before it is bound");
        let bound = schemas.bind_label(label).expect("bind");
        assert_ne!(bound, dropped, "{label}");
        assert_eq!(candidate(view), None, "{label} once it is bound");
        assert_eq!(in_force(view), None, "{label} once it is bound");
        assert_eq!(
            schemas.label_id_at(view, label).expect("id"),
            Some(bound),
            "{label} for a statement of the view"
        );

        let (after, _pin) = schemas.pin_catalog_view();
        let carriers = Some(LabelCarriers::stored_only(bound));
        assert_eq!(in_force(after), carriers, "{label} in the next view");
        assert_eq!(candidate(after), carriers, "{label} in the next view");
    }
}

/// A view of the catalog is one committed state for its whole pass. The
/// implication of Thing moves from Task to Chore after the view is taken;
/// the carriers it gives are those of the state it was taken at, never a
/// mix in which both types or neither imply Thing. Before the view was
/// pinned, each fact was read at the latest state when first asked for.
#[test]
fn a_view_judges_every_fact_by_the_state_it_was_taken_at() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let schemas = LocalSchemaStore::new(&engine);
    for schema in [
        declared("Thing", &[], 1),
        declared("Task", &["Thing"], 1),
        declared("Chore", &[], 1),
    ] {
        schemas.save_label(&schema).expect("declare");
    }
    let task = schemas.label_id("Task").expect("id").expect("bound");

    let mut taken = CatalogMembership::current(&engine);
    schemas
        .save_label(&declared("Task", &[], 2))
        .expect("Task stops implying Thing");
    schemas
        .save_label(&declared("Chore", &["Thing"], 2))
        .expect("Chore comes to imply Thing");

    let carriers = label_carriers_in(&engine, "Thing", &mut taken)
        .expect("carriers")
        .expect("Thing is bound");
    assert_eq!(carriers.implying, vec![task]);
}
