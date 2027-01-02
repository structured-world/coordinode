use super::*;
use coordinode_core::schema::definition::{PlacementPolicy, PropertyDef, PropertyType};

/// Logic-test fixture (memory backing, env-flippable via
/// `COORDINODE_TEST_BACKEND`). Schema CRUD has no persistence
/// semantics.
fn open_engine() -> coordinode_test_fixtures::EngineFixture {
    coordinode_test_fixtures::engine_for_logic()
}

fn sample_label() -> LabelSchema {
    let mut schema = LabelSchema::new("User", PlacementPolicy::NodeId);
    schema.add_property(PropertyDef::new("email", PropertyType::String).not_null());
    schema
}

fn sample_edge_type() -> EdgeTypeSchema {
    EdgeTypeSchema::new("KNOWS")
}

#[test]
fn round_trip_label_schema() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let schema = sample_label();

    assert!(
        store.load_label("User").expect("load none").is_none(),
        "label must not exist before save"
    );

    store.save_label(&schema).expect("save");
    let loaded = store
        .load_label("User")
        .expect("load some")
        .expect("Some(schema)");
    assert_eq!(loaded.name, schema.name);
    assert_eq!(loaded.schema_revision, schema.schema_revision);
    assert_eq!(loaded.properties.len(), schema.properties.len());
}

#[test]
fn save_label_is_atomic_pointer_and_body() {
    // The save path writes body + pointer in one WriteBatch — a
    // reader can never observe a pointer naming a missing
    // revision. Smoke check: after save, both keys exist; after a
    // second save with a bumped revision, pointer points to the
    // newer revision AND both bodies are still readable (revision
    // history is preserved).
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);

    let mut v1 = sample_label();
    v1.schema_revision = 1;
    store.save_label(&v1).expect("save v1");

    let mut v2 = sample_label();
    v2.schema_revision = 2;
    store.save_label(&v2).expect("save v2");

    // Current load returns v2.
    let cur = store
        .load_label("User")
        .expect("load")
        .expect("Some(schema)");
    assert_eq!(cur.schema_revision, 2);

    // v1 body still readable through its revisioned key, under the label's
    // identity.
    let id = store.label_id("User").expect("binding").expect("bound");
    let v1_bytes = engine
        .get(Partition::Schema, &encode_label_schema_key(id, 1))
        .expect("get")
        .expect("v1 body");
    let v1_loaded = LabelSchema::from_msgpack(&v1_bytes).expect("decode v1");
    assert_eq!(v1_loaded.schema_revision, 1);
}

/// A label schema read while revisions of it commit sees one whole
/// revision: the pointer and the body it names are read from one snapshot,
/// so a commit applying between the two reads cannot leave the reader with a
/// pointer to a body it does not see.
#[test]
fn a_label_read_during_revision_commits_sees_a_whole_revision() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::transaction::CommitContext;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&oracle),
        )
        .expect("open engine"),
    );
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let store = LocalSchemaStore::new(&engine);
            let wc = WriteConcern::majority();
            for revision in 1..=2_000 {
                let mut schema = sample_label();
                schema.schema_revision = revision;
                let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
                store.save_label_txn(&mut txn, &schema).expect("stage");
                txn.commit(&CommitContext {
                    write_concern: &wc,
                    pipeline: None,
                    id_gen: None,
                })
                .expect("commit revision");
            }
            done.store(true, Ordering::Release);
        });
        let store = LocalSchemaStore::new(&engine);
        while !done.load(Ordering::Acquire) {
            store
                .load_label("User")
                .expect("a whole revision or none, never a torn one");
        }
    });
}

/// Read to be changed, a definition is the one committed last, though a commit
/// in flight keeps every view below it; the change built on it is refused
/// until a view holds it. A revision named before its body is there is a
/// conflict to run again while its commit may still be being applied, and a
/// damaged catalog once that commit is whole; never the definition before it.
/// Bug prevented: the definition came from the view and its version from the
/// latest write, so a change was judged by what the label no longer is.
#[test]
fn a_definition_read_for_update_is_the_last_one_beside_a_commit_in_flight() {
    use coordinode_core::schema::label_id::LabelBinding;
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::transaction::CommitError;
    use coordinode_storage::error::StorageError;
    use std::sync::Arc;

    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(
        &StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]),
        Arc::clone(&oracle),
    )
    .expect("open engine");
    let store = LocalSchemaStore::new(&engine);
    let revision = |revision| {
        let mut schema = sample_label();
        schema.schema_revision = revision;
        schema
    };
    let define = |defined: u64| {
        let mut txn = identity_txn(&engine, &oracle);
        store
            .save_label_txn(&mut txn, &revision(defined))
            .expect("stage");
        commit_identity(&mut txn)
    };
    // The revision read for update, and what a change built on it comes to.
    let change = |to: u64| {
        let mut txn = identity_txn(&engine, &oracle);
        let read = store
            .load_label_for_update_txn(&mut txn, "User", None)
            .expect("read")
            .map(|s| s.schema_revision);
        let asked = store.label_revision_for_update_txn(&mut txn, "User");
        assert_eq!(asked.expect("read"), read, "asked alone, the same one");
        store
            .save_label_txn(&mut txn, &revision(to))
            .expect("stage");
        (read, commit_identity(&mut txn))
    };
    let viewed = || {
        store
            .load_label("User")
            .expect("read")
            .map(|s| s.schema_revision)
    };
    define(1).expect("the first definition");

    let (_, held) = engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("hold a commit in flight");
    let mut txn = identity_txn(&engine, &oracle);
    store.save_label_txn(&mut txn, &revision(2)).expect("stage");
    // Its own view holds the first revision, so it commits above the held one.
    commit_identity(&mut txn).expect("the second definition");
    assert_eq!(viewed(), Some(1), "a view stays below the commit in flight");
    let (read, changed) = change(3);
    assert_eq!(read, Some(2));
    assert!(
        matches!(changed, Err(CommitError::Conflict(_))),
        "{changed:?}"
    );
    drop(held);
    assert_eq!(viewed(), Some(2), "nothing took its place");
    let (read, changed) = change(3);
    assert_eq!(read, Some(2));
    changed.expect("a view holds what it changes");

    let (_, held) = engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("hold a commit in flight");
    let pointer = encode_label_current_revision_key("User");
    let stored = engine
        .get(Partition::Schema, &pointer)
        .expect("read")
        .expect("bound");
    let named = LabelBinding {
        revision: 4,
        ..LabelBinding::decode(&stored).expect("a binding")
    };
    engine
        .put(Partition::Schema, &pointer, &named.encode())
        .expect("the binding ahead of its body");
    let read = || {
        let mut txn = identity_txn(&engine, &oracle);
        store.load_label_for_update_txn(&mut txn, "User", None)
    };
    let applying = read();
    assert!(
        matches!(applying, Err(StoreError::Storage(StorageError::Conflict))),
        "{applying:?}"
    );
    drop(held);
    let damaged = read();
    assert!(
        matches!(&damaged, Err(StoreError::Decode { message, .. })
            if message.contains("missing revision 4")),
        "{damaged:?}"
    );
}

#[test]
fn corrupt_pointer_surfaces_as_decode_error() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    // Inject a corrupt pointer (3 bytes instead of 8).
    engine
        .put(
            Partition::Schema,
            &encode_label_current_revision_key("Corrupt"),
            &[0xff, 0xff, 0xff],
        )
        .expect("inject");
    let err = store.load_label("Corrupt").expect_err("must error");
    assert!(matches!(err, StoreError::Decode { .. }));
}

#[test]
fn pointer_naming_missing_revision_surfaces_as_decode_error() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    // The binding says revision 7 is declared, but no body is at rev 7.
    let binding = coordinode_core::schema::label_id::LabelBinding {
        id: coordinode_core::schema::label_id::FIRST_LABEL_ID,
        revision: 7,
        state: coordinode_core::schema::label_id::BindingState::Declared,
    };
    engine
        .put(
            Partition::Schema,
            &encode_label_current_revision_key("Orphan"),
            &binding.encode(),
        )
        .expect("inject");
    let err = store.load_label("Orphan").expect_err("must error");
    assert!(matches!(
        err,
        StoreError::Decode {
            kind: "label schema",
            ..
        }
    ));
}

#[test]
fn edge_type_round_trip() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let schema = EdgeTypeSchema::new("KNOWS");

    assert!(store.load_edge_type("KNOWS").expect("none").is_none());
    store.save_edge_type(&schema).expect("save");
    let loaded = store.load_edge_type("KNOWS").expect("some").expect("Some");
    assert_eq!(loaded.name, "KNOWS");
}

/// A temporal edge type whose identity was never resolved is refused at the
/// store, so no writer finds a published temporal type without a key shape;
/// once resolved it is stored with its discriminator, and refused again when
/// its properties no longer give that one.
#[test]
fn a_temporal_edge_type_with_unresolved_identity_is_not_stored() {
    let fx = open_engine();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut schema = EdgeTypeSchema::new("WORKS_AT");
    schema.set_temporal(true);

    let refused = store.save_edge_type(&schema).expect_err("unresolved");
    assert!(
        matches!(&refused, StoreError::Invariant(why) if why.contains("never resolved")),
        "{refused:?}"
    );
    assert!(store.load_edge_type("WORKS_AT").expect("load").is_none());

    schema.resolve_identity(None).expect("resolve");
    store.save_edge_type(&schema).expect("save");
    let loaded = store
        .load_edge_type("WORKS_AT")
        .expect("load")
        .expect("Some");
    assert!(loaded.is_start_identified());

    // Resolved, then changed under its identity: the stored one stays.
    let mut changed = loaded.clone();
    changed.add_property(PropertyDef::new("valid_from", PropertyType::Int));
    let refused = store.save_edge_type(&changed).expect_err("another type");
    assert!(
        matches!(&refused, StoreError::Invariant(why) if why.contains("another type")),
        "{refused:?}"
    );
    assert_eq!(
        store.load_edge_type("WORKS_AT").expect("load"),
        Some(loaded)
    );
}

#[test]
fn edge_type_revision_bump_preserves_history() {
    // Symmetric to the label revision-bump test: save v1, save
    // v2, current load returns v2, v1 body still readable via
    // its revisioned key.
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);

    let mut v1 = EdgeTypeSchema::new("KNOWS");
    v1.schema_revision = 1;
    store.save_edge_type(&v1).expect("save v1");

    let mut v2 = EdgeTypeSchema::new("KNOWS");
    v2.schema_revision = 2;
    store.save_edge_type(&v2).expect("save v2");

    let cur = store
        .load_edge_type("KNOWS")
        .expect("ok")
        .expect("Some(schema)");
    assert_eq!(cur.schema_revision, 2);

    let v1_bytes = engine
        .get(Partition::Schema, &encode_edge_type_schema_key("KNOWS", 1))
        .expect("ok")
        .expect("v1 body");
    let v1_loaded = EdgeTypeSchema::from_msgpack(&v1_bytes).expect("decode v1");
    assert_eq!(v1_loaded.schema_revision, 1);
}

#[test]
fn a_registered_edge_type_is_known_and_has_no_definition() {
    let fx = open_engine();
    let store = LocalSchemaStore::new(&fx.engine);
    assert!(!store.edge_type_known("KNOWS").expect("ok"));
    store.register_edge_type("KNOWS").expect("register");
    store.register_edge_type("KNOWS").expect("again");
    assert!(store.edge_type_known("KNOWS").expect("ok"));
    assert!(
        !store.edge_type_known("KNOW").expect("ok"),
        "a name, not a prefix"
    );
    assert!(store.load_edge_type("KNOWS").expect("ok").is_none());
    assert!(store.list_edge_types().expect("list").is_empty());
    assert_eq!(store.list_edge_type_names(None).expect("names"), ["KNOWS"]);
    // The same spelling as a label is another name.
    assert!(store.label_id("KNOWS").expect("ok").is_none());
}

// ── list_labels / list_edge_types ─────────────────────────────

#[test]
fn list_labels_returns_every_declared_label_at_current_revision() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let mut a = sample_label();
    a.name = "User".into();
    a.schema_revision = 1;
    let mut b = sample_label();
    b.name = "Order".into();
    b.schema_revision = 1;
    let mut c = sample_label();
    c.name = "User".into();
    c.schema_revision = 2;
    store.save_label(&a).expect("save User rev 1");
    store.save_label(&b).expect("save Order rev 1");
    store.save_label(&c).expect("save User rev 2");

    let mut listed = store.list_labels().expect("list");
    listed.sort_by(|l, r| l.name.cmp(&r.name));
    assert_eq!(listed.len(), 2, "one schema per declared label");
    assert_eq!(listed[0].name, "Order");
    assert_eq!(listed[0].schema_revision, 1);
    assert_eq!(listed[1].name, "User");
    assert_eq!(listed[1].schema_revision, 2, "current rev for User");
}

#[test]
fn list_labels_empty_when_no_schemas_declared() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let listed = store.list_labels().expect("list");
    assert!(listed.is_empty());
}

/// One label answers for the catalog, by its current revision and its name; a
/// name used without a declaration is no answer. However long the
/// definitions, looking at them takes no memory of the budget, and a stop of
/// it ends the look as that stop.
#[test]
fn any_label_reads_how_rows_are_kept_and_nothing_else() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let fx = open_engine();
    let store = LocalSchemaStore::new(&fx.engine);
    let none = QueryBudget::new(0);
    assert!(!store.any_label(&none, |_, _| true).expect("no label"));

    let mut events = sample_label();
    events.name = "Events".into();
    events.schema_revision = 1;
    events.set_temporal(true);
    store.save_label(&events).expect("temporal at first");
    let temporal = |_: &str, rows: RowFacts| rows.temporal;
    assert!(store.any_label(&none, temporal).expect("temporal"));
    events.schema_revision = 2;
    events.set_temporal(false);
    store.save_label(&events).expect("no longer");
    assert!(!store.any_label(&none, temporal).expect("not temporal"));

    let mut trades = sample_label();
    trades.name = "Trades".into();
    trades.schema_revision = 1;
    trades.storage_layout = coordinode_core::schema::definition::StorageLayout::Columnar;
    store.save_label(&trades).expect("columnar");
    let columnar = |label| move |name: &str, rows: RowFacts| rows.columnar && name == label;
    assert!(store.any_label(&none, columnar("Trades")).expect("Trades"));
    assert!(!store.any_label(&none, columnar("Events")).expect("Events"));
    assert_eq!(none.memory_peak(), 0);

    let flag = CancelFlag::default();
    let stopped = QueryBudget::new(0).with_cancel(flag.clone());
    flag.cancel();
    let outcome = store.any_label(&stopped, temporal);
    assert!(
        matches!(outcome, Err(StoreError::Budget(BudgetStop::Cancelled))),
        "{outcome:?}"
    );
}

#[test]
fn list_edge_types_returns_every_declared_edge_type_at_current_revision() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let mut knows_v1 = sample_edge_type();
    knows_v1.name = "KNOWS".into();
    knows_v1.schema_revision = 1;
    let mut owns = sample_edge_type();
    owns.name = "OWNS".into();
    owns.schema_revision = 1;
    let mut knows_v2 = sample_edge_type();
    knows_v2.name = "KNOWS".into();
    knows_v2.schema_revision = 2;
    store.save_edge_type(&knows_v1).expect("save KNOWS rev 1");
    store.save_edge_type(&owns).expect("save OWNS rev 1");
    store.save_edge_type(&knows_v2).expect("save KNOWS rev 2");

    let mut listed = store.list_edge_types().expect("list");
    listed.sort_by(|l, r| l.name.cmp(&r.name));
    assert_eq!(listed.len(), 2, "one schema per declared edge type");
    assert_eq!(listed[0].name, "KNOWS");
    assert_eq!(listed[0].schema_revision, 2, "current rev for KNOWS");
    assert_eq!(listed[1].name, "OWNS");
}

#[test]
fn list_edge_types_skips_legacy_zero_length_markers() {
    // Pre-DDL idempotent existence markers shouldn't surface in
    // the listing — `load_edge_type` returns None for them, so
    // `list_edge_types` filters them out.
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    // Real schema for KNOWS.
    let mut real = sample_edge_type();
    real.name = "KNOWS".into();
    real.schema_revision = 1;
    store.save_edge_type(&real).expect("save");
    store.register_edge_type("USED").expect("register");

    let listed = store.list_edge_types().expect("list");
    assert_eq!(
        listed.len(),
        1,
        "a type without a definition is skipped, only KNOWS surfaces",
    );
    assert_eq!(listed[0].name, "KNOWS");
}

#[test]
fn list_edge_type_names_covers_used_and_defined_types_once() {
    // Unlike `list_edge_types` it includes the types only used: cleanup
    // must reach the adjacency of every type. Each is listed once, whatever
    // records name it, in name order.
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);

    let mut knows_v1 = sample_edge_type();
    knows_v1.name = "KNOWS".into();
    knows_v1.schema_revision = 1;
    store.save_edge_type(&knows_v1).expect("save v1");
    let mut knows_v2 = sample_edge_type();
    knows_v2.name = "KNOWS".into();
    knows_v2.schema_revision = 2;
    store.save_edge_type(&knows_v2).expect("save v2");
    // Used only, and used before it was defined.
    for name in ["USED", "ALSO", "KNOWS"] {
        engine
            .put(
                Partition::Schema,
                &coordinode_core::schema::definition::encode_edge_type_name_key(name),
                b"",
            )
            .expect("name");
    }

    assert_eq!(
        store.list_edge_type_names(None).expect("names"),
        ["ALSO", "KNOWS", "USED"]
    );
}

/// The cardinality profile is kept beside the definition by both save
/// paths: written while a constraint is declared, gone with the last one,
/// and a withdrawn constraint takes its counts and coverage with it, so one
/// declared again later is rebuilt rather than resumed from counts that
/// stopped changing. Changing only the bound keeps the counts, which do not
/// depend on it.
#[test]
fn edge_type_saves_keep_the_cardinality_profile_and_drop_withdrawn_counts() {
    use coordinode_core::graph::cardinality::{
        CardinalityBound, CardinalityDescriptor, CardinalityMeasure, CardinalityProfile, Direction,
        encode_cardinality_profile_key,
    };
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_storage::engine::merge::encode_counter_delta;

    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    let descriptor = |bound| CardinalityDescriptor {
        edge_type: "KNOWS".into(),
        direction: Direction::Outgoing,
        measure: CardinalityMeasure::DistinctNeighbours,
        bound,
        schema_generation: 1,
    };
    let profile = || -> Option<CardinalityProfile> {
        engine
            .get(Partition::Schema, &encode_cardinality_profile_key("KNOWS"))
            .expect("get")
            .map(|b| CardinalityProfile::from_msgpack(&b).expect("decode"))
    };
    let count_key = descriptor(CardinalityBound::AtMostOne).counter_key(NodeId::from_raw(7));
    let coverage = descriptor(CardinalityBound::AtMostOne).coverage_key();

    // Declared through the batch path.
    let mut schema = sample_edge_type();
    schema
        .declare_cardinality(descriptor(CardinalityBound::AtMostOne))
        .expect("declare");
    store.save_edge_type(&schema).expect("save");
    assert_eq!(
        profile().expect("profile").descriptors,
        vec![descriptor(CardinalityBound::AtMostOne)]
    );
    engine
        .merge(Partition::Counter, &count_key, &encode_counter_delta(1))
        .expect("count");
    engine
        .put(Partition::Schema, &coverage, b"")
        .expect("coverage");

    // Only the bound changes, through the transactional path.
    let mut schema = sample_edge_type();
    schema.schema_revision = 2;
    schema
        .declare_cardinality(descriptor(CardinalityBound::ExactlyOne))
        .expect("declare");
    // A direct transaction applies as it stages, which is all a schema
    // save needs to be observed here.
    let mut txn = Transaction::new(engine, None, Timestamp::from_raw(0), None);
    store.save_edge_type_txn(&mut txn, &schema).expect("save");
    assert!(
        engine
            .get(Partition::Counter, &count_key)
            .expect("get")
            .is_some(),
        "a bound change keeps the counts"
    );
    assert!(
        engine
            .get(Partition::Schema, &coverage)
            .expect("get")
            .is_some()
    );

    // Withdrawn: the profile, the counts and the coverage go.
    let mut schema = sample_edge_type();
    schema.schema_revision = 3;
    let mut txn = Transaction::new(engine, None, Timestamp::from_raw(0), None);
    store.save_edge_type_txn(&mut txn, &schema).expect("save");
    assert_eq!(profile(), None);
    assert!(
        engine
            .get(Partition::Counter, &count_key)
            .expect("get")
            .is_none()
    );
    assert!(
        engine
            .get(Partition::Schema, &coverage)
            .expect("get")
            .is_none()
    );
}

// -- label identity --

/// An MVCC transaction on a fresh oracle over `engine`, and the commit of
/// one.
fn identity_txn<'a>(
    engine: &'a StorageEngine,
    oracle: &'a coordinode_core::txn::timestamp::TimestampOracle,
) -> Transaction<'a> {
    Transaction::begin(engine, Some(oracle), oracle.next())
}

fn commit_identity(
    txn: &mut Transaction<'_>,
) -> Result<(), coordinode_storage::engine::transaction::CommitError> {
    let wc = coordinode_core::txn::write_concern::WriteConcern::majority();
    txn.commit(&coordinode_storage::engine::transaction::CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    })
    .map(drop)
}

/// Two first definitions of one relationship type, each made with the name
/// still free, are a conflict for the one committed second, though they
/// identify relationships differently: it was never judged against the first.
/// Bug prevented: the second was refused as contradicting a definition its
/// author had not seen, which no retry was said to help.
#[test]
fn a_definition_made_beside_another_conflicts_with_it() {
    use coordinode_storage::engine::transaction::CommitError;

    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    let mut temporal = EdgeTypeSchema::new("FOLLOWS");
    temporal.set_temporal(true);
    temporal.resolve_identity(None).expect("resolve");

    let mut one = identity_txn(engine, &oracle);
    let mut other = identity_txn(engine, &oracle);
    for (txn, schema) in [
        (&mut one, &temporal),
        (&mut other, &EdgeTypeSchema::new("FOLLOWS")),
    ] {
        assert_eq!(
            store
                .load_edge_type_for_update_txn(txn, "FOLLOWS", None)
                .expect("read"),
            None
        );
        store.save_edge_type_txn(txn, schema).expect("stage");
    }
    commit_identity(&mut one).expect("the first");
    assert!(matches!(
        commit_identity(&mut other),
        Err(CommitError::RevisionMismatch {
            expected: None,
            current: Some(_)
        })
    ));

    // Seen, the definition is what the change contradicts.
    let mut again = identity_txn(engine, &oracle);
    store
        .load_edge_type_for_update_txn(&mut again, "FOLLOWS", None)
        .expect("read")
        .expect("defined");
    let mut plain = EdgeTypeSchema::new("FOLLOWS");
    plain.schema_revision = 2;
    store.save_edge_type_txn(&mut again, &plain).expect("stage");
    assert!(matches!(
        commit_identity(&mut again),
        Err(CommitError::DefinitionContradicted { edge_type, .. }) if edge_type == "FOLLOWS"
    ));
    assert_eq!(
        store.load_edge_type("FOLLOWS").expect("load"),
        Some(temporal)
    );
}

/// A definition read by a borrower of the transaction comes with what a commit
/// depends on by it: the revision read, `0` for none, and nothing for one the
/// transaction staged itself. The transaction depends on it once that is
/// stated, not before. Bug prevented: a read that leaves the dependence out of
/// both its answer and the transaction.
#[test]
fn a_definition_read_beside_the_transaction_tells_its_dependence() {
    use coordinode_storage::engine::transaction::CommitError;
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    let goal = |revision: u64| {
        let mut schema = LabelSchema::new_node_id("Goal");
        schema.schema_revision = revision;
        schema
    };
    let publish = |schema: &LabelSchema| {
        let mut txn = identity_txn(engine, &oracle);
        store.save_label_txn(&mut txn, schema).expect("stage");
        commit_identity(&mut txn).expect("publish");
    };
    publish(&goal(1));

    let mut told = identity_txn(engine, &oracle);
    let mut untold = identity_txn(engine, &oracle);
    let depends = |revision| LabelDependence {
        revision,
        candidate: None,
    };
    let absent = store.read_label_txn(&told, "Nowhere", None).expect("read");
    assert_eq!(absent, (None, depends(Some(0))));
    let (read, dependence) = store.read_label_txn(&told, "Goal", None).expect("read");
    assert_eq!(read, Some(goal(1)));
    assert_eq!(dependence, depends(Some(1)));

    dependence.note(&mut told, "Goal");
    publish(&goal(2));
    for txn in [&mut told, &mut untold] {
        store.bind_label_txn(txn, "Other").expect("a write");
    }
    let refused = commit_identity(&mut told);
    assert!(
        matches!(&refused, Err(CommitError::InvariantRefused { reason })
            if reason.contains("SchemaRead") && reason.contains("Goal")),
        "{refused:?}"
    );
    commit_identity(&mut untold).expect("it read nothing that changed");

    let mut own = identity_txn(engine, &oracle);
    store.save_label_txn(&mut own, &goal(3)).expect("stage");
    let staged = store.read_label_txn(&own, "Goal", None).expect("read");
    assert_eq!(staged, (Some(goal(3)), depends(None)));
}

/// A label's first use allocates its identity, and every later use, read or
/// write, finds the same one; a name never used has none, and a read never
/// allocates one.
#[test]
fn a_label_is_bound_once_and_found_after() {
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);

    let read = identity_txn(engine, &oracle);
    assert_eq!(store.label_id_txn(&read, "Goal").expect("read"), None);
    assert!(
        read.buffered(
            Partition::Schema,
            &encode_label_current_revision_key("Goal")
        )
        .is_none()
    );

    let mut txn = identity_txn(engine, &oracle);
    let goal = store.bind_label_txn(&mut txn, "Goal").expect("bind");
    assert_eq!(store.bind_label_txn(&mut txn, "Goal").expect("again"), goal);
    let thing = store.bind_label_txn(&mut txn, "Thing").expect("bind");
    assert_ne!(goal, thing, "two names, two identities");
    commit_identity(&mut txn).expect("commit");

    assert_eq!(store.label_id("Goal").expect("read"), Some(goal));
    assert_eq!(
        store.label_name(goal).expect("read").as_deref(),
        Some("Goal")
    );
    assert_eq!(
        store.load_label("Goal").expect("read"),
        None,
        "implicit: no definition"
    );
    let mut later = identity_txn(engine, &oracle);
    assert_eq!(
        store.bind_label_txn(&mut later, "Goal").expect("bind"),
        goal
    );
}

/// Two attempts using a new label at once both write its binding, so one
/// commits and the other is refused; run again, it finds the identity the
/// first allocated. Neither name ends bound to two identities.
#[test]
fn concurrent_first_uses_of_a_label_converge_on_one_identity() {
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);

    let mut first = identity_txn(engine, &oracle);
    let mut second = identity_txn(engine, &oracle);
    let won = store.bind_label_txn(&mut first, "Goal").expect("bind");
    store.bind_label_txn(&mut second, "Goal").expect("bind");
    commit_identity(&mut first).expect("the first commits");
    assert!(
        commit_identity(&mut second).is_err(),
        "the second conflicts"
    );

    let mut retry = identity_txn(engine, &oracle);
    assert_eq!(store.bind_label_txn(&mut retry, "Goal").expect("bind"), won);
    commit_identity(&mut retry).expect("nothing new to write");
    assert_eq!(store.label_id("Goal").expect("read"), Some(won));
}

/// Declaring a label used so far without a definition keeps its identity,
/// and so does every later revision; dropping it retires the identity, and
/// a label created again under the name gets a new one, whose definitions
/// never meet the old one's. The retired identity keeps its name, so a
/// record written before the drop still reads with it.
#[test]
fn a_label_keeps_its_identity_until_dropped_and_a_recreation_gets_a_new_one() {
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);

    let mut txn = identity_txn(engine, &oracle);
    let implicit = store.bind_label_txn(&mut txn, "User").expect("bind");
    commit_identity(&mut txn).expect("commit");

    let mut txn = identity_txn(engine, &oracle);
    store
        .save_label_txn(&mut txn, &sample_label())
        .expect("declare");
    commit_identity(&mut txn).expect("commit");
    assert_eq!(store.label_id("User").expect("read"), Some(implicit));
    let mut v2 = sample_label();
    v2.schema_revision = 2;
    let mut txn = identity_txn(engine, &oracle);
    store.save_label_txn(&mut txn, &v2).expect("revise");
    commit_identity(&mut txn).expect("commit");
    assert_eq!(store.label_id("User").expect("read"), Some(implicit));

    let mut txn = identity_txn(engine, &oracle);
    store.drop_label_txn(&mut txn, "User").expect("drop");
    commit_identity(&mut txn).expect("commit");
    assert_eq!(store.label_id("User").expect("read"), None);
    assert_eq!(store.load_label("User").expect("read"), None);

    let mut txn = identity_txn(engine, &oracle);
    store
        .save_label_txn(&mut txn, &sample_label())
        .expect("recreate");
    commit_identity(&mut txn).expect("commit");
    let recreated = store.label_id("User").expect("read").expect("bound");
    assert_ne!(recreated, implicit, "a recreation is a new identity");
    let current = store.load_label("User").expect("read").expect("declared");
    assert_eq!(current.schema_revision, 1);
    assert!(
        engine
            .get(Partition::Schema, &encode_label_schema_key(implicit, 2))
            .expect("get")
            .is_some(),
        "the old identity's definitions stay under it"
    );
    assert_eq!(
        store.label_name(implicit).expect("read").as_deref(),
        Some("User")
    );
    let names = store.label_names().expect("list");
    assert_eq!(
        names,
        vec![
            (implicit, "User".to_string()),
            (recreated, "User".to_string())
        ]
    );
}

/// `name` implying `implies`, at `revision`.
fn implying(name: &str, implies: &[&str], revision: u64) -> LabelSchema {
    let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    schema.schema_revision = revision;
    schema
}

/// The recorded reverse implications, as names: implied, implying, state.
fn recorded(engine: &StorageEngine) -> Vec<(String, String, ImplicationState)> {
    let store = LocalSchemaStore::new(engine);
    let name = |id| store.label_name(id).expect("name").expect("named");
    let mut records: Vec<_> = engine
        .prefix_scan(
            Partition::Schema,
            coordinode_core::schema::label_id::IMPLIED_BY_KEY_PREFIX,
        )
        .expect("scan")
        .map(|guard| {
            let (key, state) = guard.into_inner().expect("record");
            let (parent, child) = decode_implied_by_key(&key).expect("key");
            let state = ImplicationState::decode(&state).expect("state");
            (name(parent), name(child), state)
        })
        .collect();
    records.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    records
}

/// Each way of saving a definition records what it implies, changes only what
/// the change of definition does, and a dropped type leaves nothing behind;
/// a label a type still implies is not dropped.
#[test]
fn saving_and_dropping_a_type_keeps_its_reverse_implications() {
    use coordinode_storage::engine::transaction::CommitError;

    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    let active = |parent: &str, child: &str| {
        (
            parent.to_string(),
            child.to_string(),
            ImplicationState::Active,
        )
    };

    store
        .save_label(&implying("Task", &["Base", "Thing"], 1))
        .expect("save");
    assert_eq!(
        recorded(engine),
        [active("Base", "Task"), active("Thing", "Task")]
    );
    store
        .save_label(&implying("Task", &["Thing"], 2))
        .expect("save");
    assert_eq!(recorded(engine), [active("Thing", "Task")]);

    let mut txn = identity_txn(engine, &oracle);
    store
        .save_label_txn(&mut txn, &implying("Chore", &["Thing"], 1))
        .expect("stage");
    commit_identity(&mut txn).expect("commit");
    let mut proposed = implying("Task", &["Thing"], 3);
    proposed.set_candidate(coordinode_core::schema::definition::LabelCandidate {
        properties: proposed.properties.clone(),
        mode: proposed.mode,
        implies: Some(vec!["Other".to_string()]),
        operation: coordinode_core::index::identity::GenerationId::from_raw(9),
    });
    let mut txn = identity_txn(engine, &oracle);
    store
        .publish_candidate_txn(&mut txn, &proposed)
        .expect("stage");
    commit_identity(&mut txn).expect("commit");
    let pending =
        ImplicationState::Candidate(coordinode_core::index::identity::GenerationId::from_raw(9));
    assert_eq!(
        recorded(engine),
        [
            ("Other".to_string(), "Task".to_string(), pending),
            active("Thing", "Chore"),
            active("Thing", "Task"),
        ],
        "the implication in force stays beside the proposed one"
    );

    store.save_label(&implying("Thing", &[], 1)).expect("save");
    let mut txn = identity_txn(engine, &oracle);
    store.drop_label_txn(&mut txn, "Thing").expect("stage");
    let refused = commit_identity(&mut txn);
    assert!(
        matches!(
            &refused,
            Err(CommitError::ImplicationContradicted { label, reason })
                if label == "Thing" && reason.contains("Task")
        ),
        "the first bound of the types implying it is named: {refused:?}"
    );
    for (name, left) in [("Task", 1), ("Chore", 0)] {
        let mut txn = identity_txn(engine, &oracle);
        store.drop_label_txn(&mut txn, name).expect("stage");
        commit_identity(&mut txn).expect("commit");
        assert_eq!(recorded(engine).len(), left, "{name} dropped");
    }
    let mut txn = identity_txn(engine, &oracle);
    store.drop_label_txn(&mut txn, "Thing").expect("stage");
    commit_identity(&mut txn).expect("implied by nothing");
}

/// The types a way leads to a label from are read as the transaction leaves
/// them, candidates included, each once however many ways it has, and are
/// held to the commit: one joining the set beside it refuses the commit, a
/// label nothing implied included, and one implying another label does not.
#[test]
fn the_types_implying_a_label_are_held_to_the_commit_that_read_them() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_storage::engine::transaction::CommitError;

    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    for schema in [
        implying("Thing", &[], 1),
        implying("Lone", &[], 1),
        // Bound here: two commits binding a name each conflict over the ids.
        implying("Marker", &[], 1),
        implying("Task", &["Thing"], 1),
        implying("Chore", &["Task", "Thing"], 1),
    ] {
        store.save_label(&schema).expect("save");
    }
    let id = |name: &str| store.label_id(name).expect("read").expect("bound");
    let budget = QueryBudget::new(1 << 20);

    let mut txn = identity_txn(engine, &oracle);
    store
        .save_label_txn(&mut txn, &implying("Errand", &["Chore"], 1))
        .expect("stage");
    let mut expected = vec![id("Thing"), id("Task"), id("Chore")];
    expected.push(
        store
            .label_id_txn(&txn, "Errand")
            .expect("read")
            .expect("bound by the staged definition"),
    );
    expected.sort();
    let types = store
        .implying_types_txn(&mut txn, id("Thing"), &budget)
        .expect("types");
    assert_eq!(types, expected);
    let alone = store
        .implying_types_txn(&mut txn, id("Lone"), &budget)
        .expect("types");
    assert_eq!(alone, [id("Lone")]);

    for (read, joins, held) in [
        ("Thing", "Task", true),
        ("Lone", "Lone", true),
        ("Lone", "Thing", false),
    ] {
        let mut txn = identity_txn(engine, &oracle);
        store
            .implying_types_txn(&mut txn, id(read), &budget)
            .expect("types");
        store
            .save_label_txn(&mut txn, &implying("Marker", &[], 1))
            .expect("something to commit");
        let joining = format!("{read}{joins}");
        store
            .save_label(&implying(&joining, &[joins], 1))
            .expect("a type joins");
        let committed = commit_identity(&mut txn);
        if held {
            assert!(
                matches!(&committed, Err(CommitError::InvariantRefused { reason })
                    if reason.contains("ImplyingTypesComplete")),
                "{read} beside a type implying {joins}: {committed:?}"
            );
        } else {
            committed.expect("a type implying another label");
        }
    }

    let refused = store.implying_types_txn(&mut identity_txn(engine, &oracle), id("Thing"), &{
        QueryBudget::new(8)
    });
    assert!(
        matches!(
            refused,
            Err(StoreError::Budget(BudgetStop::Memory { limit: 8, .. }))
        ),
        "{refused:?}"
    );
}

/// The check of definitions about to be published reads each label as the
/// attempt leaves it, its own staged definitions included, and under each
/// outcome of a candidate: one operation's changes come into force together,
/// two operations' apart. The commit then rests on no cycle being closed
/// over what every label read has become, one found without a definition
/// included.
#[test]
fn a_published_cycle_is_told_from_what_the_attempt_sees_and_rests_on_it() {
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::LabelCandidate;
    use coordinode_storage::engine::transaction::CommitError;

    let becoming = |name: &str, implies: &[&str], operation, next: &[&str]| {
        let mut schema = implying(name, implies, 1);
        schema.set_candidate(LabelCandidate {
            properties: schema.properties.clone(),
            mode: schema.mode,
            implies: Some(next.iter().map(ToString::to_string).collect()),
            operation: GenerationId::from_raw(operation),
        });
        schema
    };
    let budget = QueryBudget::new(1 << 20);
    // The path back to the published type `Task`, `Thing` stored or staged.
    let path = |task: &LabelSchema, thing: &LabelSchema, staged: bool| {
        let fx = open_engine();
        let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
        let store = LocalSchemaStore::new(&fx.engine);
        if !staged {
            store.save_label(thing).expect("save");
        }
        let mut txn = identity_txn(&fx.engine, &oracle);
        store.publish_candidate_txn(&mut txn, task).expect("stage");
        if staged {
            store.publish_candidate_txn(&mut txn, thing).expect("stage");
        }
        let found = store
            .published_implication_cycle_txn(&mut txn, &budget, &mut budget.empty_charge())
            .expect("check");
        found.map(|cycle| match cycle {
            LabelDeclarationError::ImpliesItself { label, path } => (label, path),
            other => unreachable!("not a cycle: {other}"),
        })
    };
    let back = Some(("Task".to_string(), vec!["Thing".to_string()]));
    let task = implying("Task", &["Thing"], 1);
    let ending = becoming("Task", &["Thing"], 7, &[]);
    for staged in [false, true] {
        let closed = implying("Thing", &["Task"], 1);
        assert_eq!(path(&task, &closed, staged), back, "staged: {staged}");
        assert_eq!(path(&ending, &closed, staged), back, "staged: {staged}");
        let open = implying("Thing", &["Root"], 1);
        assert_eq!(path(&task, &open, staged), None, "staged: {staged}");
        let starting = |operation| becoming("Thing", &[], operation, &["Task"]);
        assert_eq!(path(&task, &starting(7), staged), back, "staged: {staged}");
        assert_eq!(
            path(&ending, &starting(7), staged),
            None,
            "one operation, staged: {staged}"
        );
        assert_eq!(
            path(&ending, &starting(8), staged),
            back,
            "two operations, staged: {staged}"
        );
    }

    // `Thing` changed, and `Root` defined, past the view the check read: a way
    // to a label the check never read refuses the commit, one back to `Task`
    // is the cycle it is, and one to nowhere stops nothing.
    let after = |declared: &LabelSchema| {
        published_over(
            &[implying("Task", &[], 1), implying("Thing", &["Root"], 1)],
            &implying("Task", &["Thing"], 2),
            std::slice::from_ref(declared),
        )
    };
    let refused = after(&implying("Thing", &["Root", "Other"], 2));
    assert!(
        matches!(&refused, Err(CommitError::InvariantRefused { reason })
            if reason.contains("ImplicationsRead") && reason.contains("Thing")),
        "{refused:?}"
    );
    let refused = after(&implying("Root", &["Task"], 1));
    assert!(
        matches!(&refused, Err(CommitError::ImplicationContradicted { reason, .. })
            if reason.contains("implies itself")),
        "{refused:?}"
    );
    after(&implying("Root", &[], 1)).expect("Root implies nothing");
    after(&implying("Thing", &[], 2)).expect("Thing implies nothing any more");
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
}

/// Commit the publication of `published` over the definitions `stored`,
/// searched for a cycle, `meanwhile` being saved in turn between the search
/// and the commit.
fn published_over(
    stored: &[LabelSchema],
    published: &LabelSchema,
    meanwhile: &[LabelSchema],
) -> Result<(), coordinode_storage::engine::transaction::CommitError> {
    let fx = open_engine();
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    for schema in stored {
        store.save_label(schema).expect("save");
    }
    let budget = QueryBudget::new(1 << 20);
    let mut txn = identity_txn(&fx.engine, &oracle);
    store
        .publish_candidate_txn(&mut txn, published)
        .expect("stage");
    let found = store
        .published_implication_cycle_txn(&mut txn, &budget, &mut budget.empty_charge())
        .expect("check");
    assert_eq!(found, None, "no cycle where the search looked");
    for schema in meanwhile {
        store.save_label(schema).expect("saved meanwhile");
    }
    commit_identity(&mut txn)
}

/// One operation ends `B` implying `C` and starts `C` implying `A`, while an
/// attempt makes `A` imply `B`. Neither outcome of the operation closes a
/// cycle; `B` implying `C` again after it does, though `B` is then what the
/// attempt read of it and `C` what its candidate promised.
/// Bug prevented: each label judged apart from the others fits, and the
/// attempt closes A, B, C, A.
#[test]
fn a_cycle_is_judged_over_what_every_label_became_together() {
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::LabelCandidate;
    use coordinode_storage::engine::transaction::CommitError;

    let under_change = |name: &str, implies: &[&str], next: &[&str]| {
        let mut schema = implying(name, implies, 2);
        schema.set_candidate(LabelCandidate {
            properties: schema.properties.clone(),
            mode: schema.mode,
            implies: Some(next.iter().map(ToString::to_string).collect()),
            operation: GenerationId::from_raw(7),
        });
        schema
    };
    let over = |meanwhile: &[LabelSchema]| {
        published_over(
            &[
                implying("A", &[], 1),
                under_change("B", &["C"], &[]),
                under_change("C", &[], &["A"]),
            ],
            &implying("A", &["B"], 2),
            meanwhile,
        )
    };
    let in_force = [implying("B", &[], 3), implying("C", &["A"], 3)];
    over(&in_force).expect("the operation in force");
    over(&[implying("B", &["C"], 3), implying("C", &[], 3)]).expect("the operation withdrawn");

    let [ended, started] = in_force;
    let refused = over(&[ended, started, implying("B", &["C"], 4)]);
    assert!(
        matches!(&refused, Err(CommitError::ImplicationContradicted { reason, .. })
            if reason.contains(":A") && reason.contains("implies itself")),
        "{refused:?}"
    );
}

/// A commit whose search for a cycle met a candidate that has since come into
/// force decides all it states without reading the properties of a node of
/// another label: one whose properties could not be decoded lands.
/// Bug prevented: the claim on the candidate decoded every node of the batch
/// whole before asking for its labels.
#[test]
fn a_settled_candidate_has_no_other_node_of_the_commit_decoded() {
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::LabelCandidate;

    let fx = open_engine();
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut proving = implying("Thing", &[], 1);
    proving.set_candidate(LabelCandidate {
        properties: proving.properties.clone(),
        mode: proving.mode,
        implies: None,
        operation: GenerationId::from_raw(7),
    });
    for schema in [&proving, &implying("User", &[], 1)] {
        store.save_label(schema).expect("save");
    }
    let user = store.label_id("User").expect("read").expect("bound");
    let mut record = NodeRecord::with_labels(vec![user]);
    record.set(1, Value::String("y".repeat(1 << 10)));
    let mut torn = record.to_msgpack().expect("encode");
    torn.truncate(64);
    assert!(NodeRecord::from_msgpack(&torn).is_err());

    let budget = QueryBudget::new(1 << 20);
    let mut txn = identity_txn(&fx.engine, &oracle);
    let key = encode_node_key(0, NodeId::from_raw(1));
    txn.put(Partition::Node, &key, &torn).expect("stage");
    store
        .publish_candidate_txn(&mut txn, &implying("Task", &["Thing"], 1))
        .expect("stage");
    let found = store
        .published_implication_cycle_txn(&mut txn, &budget, &mut budget.empty_charge())
        .expect("check");
    assert_eq!(found, None);
    store
        .save_label(&implying("Thing", &[], 2))
        .expect("in force meanwhile");
    commit_identity(&mut txn).expect("commit");
    let stored = fx.engine.get(Partition::Node, &key).expect("read");
    assert_eq!(stored.as_deref(), Some(torn.as_slice()));
}

/// The types reaching a label are found through every path and candidate,
/// each once, as the view holds them; a type of no path to it is not, and a
/// record that names no type is an error, not an absence.
#[test]
fn the_types_reaching_a_label_are_those_of_the_view() {
    let fx = open_engine();
    let engine = &fx.engine;
    let store = LocalSchemaStore::new(engine);
    for schema in [
        implying("Left", &["Top"], 1),
        implying("Right", &["Top"], 1),
        implying("Bottom", &["Left", "Right"], 1),
        implying("Apart", &["Elsewhere"], 1),
    ] {
        store.save_label(&schema).expect("save");
    }
    let id = |name: &str| store.label_id(name).expect("read").expect("bound");
    let sorted = |names: &[&str]| {
        let mut ids: Vec<_> = names.iter().map(|name| id(name)).collect();
        ids.sort();
        ids
    };
    let before = engine.snapshot();
    let whole = sorted(&["Top", "Left", "Right", "Bottom"]);
    assert_eq!(
        store.implying_types_at(before, &[id("Top")]).expect("read"),
        whole
    );
    assert_eq!(
        store
            .implying_types_at(before, &[id("Bottom")])
            .expect("read"),
        sorted(&["Bottom"]),
        "nothing implies it"
    );
    assert!(
        store
            .implying_types_at(before, &[])
            .expect("read")
            .is_empty()
    );

    store.save_label(&implying("Left", &[], 2)).expect("save");
    assert_eq!(
        store
            .implying_types_at(engine.snapshot(), &[id("Top")])
            .expect("read"),
        sorted(&["Top", "Right", "Bottom"]),
        "through the path left"
    );
    assert_eq!(
        store.implying_types_at(before, &[id("Top")]).expect("read"),
        whole,
        "the older view keeps both"
    );

    let mut torn = implied_by_prefix(id("Top")).to_vec();
    torn.push(1);
    engine
        .put(Partition::Schema, &torn, b"")
        .expect("a torn record");
    assert!(matches!(
        store.implying_types_at(engine.snapshot(), &[id("Top")]),
        Err(StoreError::Decode { .. })
    ));
}

/// The names a dumped definition implies are bound to the dump's identities
/// whether it is in force with them or a candidate names them, one that both
/// name included; a name the dump does not bind stays unbound.
#[test]
fn the_names_of_a_dumped_candidate_are_bound_as_the_dump_has_them() {
    let fx = open_engine();
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let dumped = |name: &str| match name {
        "Both" => LabelId::new(90),
        "Next" => LabelId::new(91),
        _ => None,
    };
    let mut schema = implying("Task", &["Both"], 1);
    schema.set_candidate(coordinode_core::schema::definition::LabelCandidate {
        properties: schema.properties.clone(),
        mode: schema.mode,
        implies: Some(["Both", "Next", "Unknown"].map(String::from).to_vec()),
        operation: coordinode_core::index::identity::GenerationId::from_raw(1),
    });

    let mut txn = identity_txn(&fx.engine, &oracle);
    bind_implied_as_dumped(&store, &mut txn, Some(&schema), &dumped).expect("stage");
    commit_identity(&mut txn).expect("commit");
    for name in ["Both", "Next", "Unknown"] {
        assert_eq!(store.label_id(name).expect("read"), dumped(name), "{name}");
    }
}

/// A definition of a dump goes in with what it implies: a name nothing binds
/// yet takes the dump's identity, one bound otherwise brings the types that
/// imply it along to the dump's identity, a body put over the one in force
/// changes the records with it, and a name dropped in the dump stays bound
/// while a type here implies it. What is in already stages nothing.
#[test]
fn a_dumped_definition_goes_in_with_its_implications() {
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    let budget = std::sync::Arc::new(QueryBudget::new(1 << 20));
    let restore = |txn: &mut Transaction<'_>, name: &str, binding, dumped: &dyn Fn(&str) -> _| {
        store.restore_label_binding_txn(txn, name, binding, dumped, &budget)
    };
    let label = |raw| LabelId::new(raw).expect("an id");
    let declared = |raw, state| LabelBinding {
        id: label(raw),
        revision: 1,
        state,
    };
    // The dump's identities, far from what this store hands out.
    let dumped = |name: &str| match name {
        "Task" => LabelId::new(80),
        "Thing" => LabelId::new(90),
        "Other" => LabelId::new(91),
        _ => None,
    };
    let active = |parent: &str, child: &str| {
        (
            parent.to_string(),
            child.to_string(),
            ImplicationState::Active,
        )
    };
    // A type of this store implying a label the dump brings.
    store
        .save_label(&implying("Own", &["Thing"], 1))
        .expect("save");
    let own_thing = store.label_id("Thing").expect("read").expect("bound");
    assert_ne!(own_thing, label(90));
    for name in ["Task", "Thing", "Other"] {
        let id = dumped(name).expect("dumped");
        engine
            .put(Partition::Schema, &label_id_key(id), name.as_bytes())
            .expect("identity");
    }

    // Its body is not in yet.
    let mut txn = identity_txn(engine, &oracle);
    let task = declared(80, BindingState::Declared);
    assert!(!restore(&mut txn, "Task", task, &dumped).expect("stage"));
    assert!(txn.write_buffer_is_empty(), "nothing is made current");

    let key = encode_label_schema_key(label(80), 1);
    let body = |implies: &[&str]| implying("Task", implies, 1).to_msgpack().expect("encode");
    store
        .restore_label_body_txn(&mut txn, &key, &body(&["Other", "Thing"]), &dumped)
        .expect("stage");
    assert!(restore(&mut txn, "Task", task, &dumped).expect("stage"));
    commit_identity(&mut txn).expect("commit");
    assert_eq!(store.label_id("Other").expect("read"), Some(label(91)));
    assert_eq!(store.label_id("Thing").expect("read"), Some(own_thing));
    assert_eq!(
        recorded(engine),
        [
            active("Other", "Task"),
            active("Thing", "Own"),
            active("Thing", "Task"),
        ]
    );

    // The dump's own record of the implied name.
    let mut txn = identity_txn(engine, &oracle);
    let thing = LabelBinding {
        id: label(90),
        revision: 0,
        state: BindingState::Implicit,
    };
    assert!(restore(&mut txn, "Thing", thing, &dumped).expect("stage"));
    commit_identity(&mut txn).expect("commit");
    let under = |parent| {
        engine
            .prefix_scan(Partition::Schema, &implied_by_prefix(parent))
            .expect("scan")
            .count()
    };
    assert_eq!((under(own_thing), under(label(90))), (0, 2));

    // Another body at the revision in force.
    let mut txn = identity_txn(engine, &oracle);
    store
        .restore_label_body_txn(&mut txn, &key, &body(&["Thing"]), &dumped)
        .expect("stage");
    commit_identity(&mut txn).expect("commit");
    let stated = [active("Thing", "Own"), active("Thing", "Task")];
    assert_eq!(recorded(engine), stated);

    // All of it is in.
    let mut txn = identity_txn(engine, &oracle);
    store
        .restore_label_body_txn(&mut txn, &key, &body(&["Thing"]), &dumped)
        .expect("stage");
    assert!(restore(&mut txn, "Task", task, &dumped).expect("stage"));
    // Dropped where the dump was made, implied here.
    let dropped = declared(90, BindingState::Retired);
    assert!(restore(&mut txn, "Thing", dropped, &dumped).expect("stage"));
    assert!(txn.write_buffer_is_empty());

    // A dropped type takes what it implied along.
    for name in ["Own", "Task"] {
        let id = store.label_id(name).expect("read").expect("bound");
        let mut txn = identity_txn(engine, &oracle);
        let dropped = LabelBinding {
            id,
            revision: 1,
            state: BindingState::Retired,
        };
        assert!(restore(&mut txn, name, dropped, &dumped).expect("stage"));
        commit_identity(&mut txn).expect("commit");
    }
    assert_eq!(recorded(engine), []);
}

/// A dump gives an implied name another identity, or drops the name, from a
/// view that shows the types implying it. A type declared to imply it after
/// that view, and before the commit, refuses the commit: its record is under
/// the identity the name would lose. Read again, the change takes that type
/// along, or leaves the name bound. The empty set is held to as well.
/// Bug prevented: the change was held to nothing, so the new type's record
/// stayed under an identity no name has, where no definition of the label
/// finds it.
#[test]
fn a_type_declared_while_a_dump_rebinds_its_label_is_not_left_behind() {
    use coordinode_storage::engine::transaction::CommitError;

    let budget = std::sync::Arc::new(QueryBudget::new(1 << 20));
    let dumped = |name: &str| (name == "Thing").then(|| LabelId::new(90)).flatten();
    for (already, state) in [
        (true, BindingState::Implicit),
        (false, BindingState::Implicit),
        (false, BindingState::Retired),
    ] {
        let case = format!("implied before: {already}, {state:?}");
        let fx = open_engine();
        let engine = &fx.engine;
        let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
        let store = LocalSchemaStore::new(engine);
        if already {
            store
                .save_label(&implying("Own", &["Thing"], 1))
                .expect("save");
        }
        let was = store.bind_label("Thing").expect("bind");
        let becomes = LabelId::new(90).expect("an id");
        engine
            .put(Partition::Schema, &label_id_key(becomes), b"Thing")
            .expect("identity");
        let binding = LabelBinding {
            id: becomes,
            revision: 0,
            state,
        };

        let restore = |txn: &mut Transaction<'_>| {
            store
                .restore_label_binding_txn(txn, "Thing", binding, &dumped, &budget)
                .expect("stage")
        };
        let mut txn = identity_txn(engine, &oracle);
        assert!(restore(&mut txn), "{case}");
        assert!(!txn.write_buffer_is_empty(), "{case}");
        store
            .save_label(&implying("Child", &["Thing"], 1))
            .expect("declared meanwhile");
        let refused = commit_identity(&mut txn).expect_err("held to the types it read");
        assert!(
            matches!(&refused, CommitError::InvariantRefused { reason }
                if reason.contains("ImplyingTypesComplete")),
            "{case}: {refused:?}"
        );
        assert_eq!(store.label_id("Thing").expect("read"), Some(was), "{case}");

        let mut txn = identity_txn(engine, &oracle);
        assert!(restore(&mut txn), "{case}");
        let now = if state == BindingState::Retired {
            assert!(txn.write_buffer_is_empty(), "{case}");
            was
        } else {
            commit_identity(&mut txn).expect("commit");
            becomes
        };
        assert_eq!(store.label_id("Thing").expect("read"), Some(now), "{case}");
        let child = store.label_id("Child").expect("read").expect("bound");
        let under = |parent| {
            engine
                .get(Partition::Schema, &implied_by_key(parent, child))
                .expect("read")
                .is_some()
        };
        assert!(under(now), "{case}");
        assert_eq!(under(was), now == was, "{case}");
        assert_eq!(recorded(engine).len(), 1 + usize::from(already), "{case}");
    }
}

/// The implications a label takes along to another identity are paid for: a
/// budget too small for them refuses the change, whose transaction then
/// commits nothing, and one with room holds them until it is let go.
#[test]
fn moving_many_implications_stays_within_the_budget() {
    use coordinode_core::budget::BudgetStop;

    const TYPES: usize = 200;
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);
    for n in 0..TYPES {
        store
            .save_label(&implying(&format!("Type{n}"), &["Thing"], 1))
            .expect("save");
    }
    let was = store.label_id("Thing").expect("read").expect("bound");
    let becomes = LabelId::new(9_000).expect("an id");
    engine
        .put(Partition::Schema, &label_id_key(becomes), b"Thing")
        .expect("identity");
    let binding = LabelBinding {
        id: becomes,
        revision: 0,
        state: BindingState::Implicit,
    };
    let dumped = |_: &str| None;
    let before = recorded(engine);
    let under = |parent| {
        engine
            .prefix_scan(Partition::Schema, &implied_by_prefix(parent))
            .expect("scan")
            .count()
    };

    // Room for the list read, not for the records staged from it.
    let small = std::sync::Arc::new(QueryBudget::new(10 << 10));
    let mut txn = identity_txn(engine, &oracle);
    let refused = store.restore_label_binding_txn(&mut txn, "Thing", binding, &dumped, &small);
    assert!(
        matches!(
            &refused,
            Err(StoreError::Budget(BudgetStop::Memory { .. })
                | StoreError::Storage(coordinode_storage::error::StorageError::Budget(
                    BudgetStop::Memory { .. }
                )))
        ),
        "{refused:?}"
    );
    commit_identity(&mut txn).expect_err("a part of the change is not committed");
    assert_eq!(recorded(engine), before);
    assert_eq!((under(was), under(becomes)), (TYPES, 0));

    let whole = std::sync::Arc::new(QueryBudget::new(1 << 20));
    let batch = std::sync::Arc::new(whole.part());
    let mut txn = identity_txn(engine, &oracle);
    assert!(
        store
            .restore_label_binding_txn(&mut txn, "Thing", binding, &dumped, &batch)
            .expect("stage")
    );
    assert!(whole.memory_used() > 0, "held while staged");
    commit_identity(&mut txn).expect("commit");
    drop(txn);
    drop(batch);
    assert_eq!(whole.memory_used(), 0, "let go with the batch");
    assert_eq!(recorded(engine), before);
    assert_eq!((under(was), under(becomes)), (0, TYPES));
}

/// An identity is never handed out twice: the next one follows the newest
/// identity record, even when the label holding it was dropped since, and a
/// catalog allocation racing another of the same identity is a conflict.
#[test]
fn an_allocation_never_reuses_an_identity() {
    use coordinode_core::schema::label_id::label_id_key;
    let fx = open_engine();
    let engine = &fx.engine;
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let store = LocalSchemaStore::new(engine);

    let first = store.bind_label("First").expect("bind");
    let second = store.bind_label("Second").expect("bind");
    let mut txn = identity_txn(engine, &oracle);
    store.drop_label_txn(&mut txn, "Second").expect("drop");
    commit_identity(&mut txn).expect("commit");
    let third = store.bind_label("Third").expect("bind");
    assert!(first < second && second < third, "{first} {second} {third}");

    // Two catalog transactions take the same next identity: the one that
    // commits second meets the other's record and is refused.
    let mut racing = identity_txn(engine, &oracle);
    let mut winner = identity_txn(engine, &oracle);
    let a = store.bind_label_txn(&mut racing, "Fourth").expect("bind");
    let b = store.bind_label_txn(&mut winner, "Fifth").expect("bind");
    assert_eq!(a, b, "both read the same newest record");
    commit_identity(&mut winner).expect("the first commit");
    assert!(
        commit_identity(&mut racing).is_err(),
        "the same identity record was written concurrently"
    );
    assert_eq!(
        engine
            .get(Partition::Schema, &label_id_key(b))
            .expect("get")
            .as_deref(),
        Some(&b"Fifth"[..])
    );
    assert_eq!(store.label_id("Fourth").expect("read"), None);
}
