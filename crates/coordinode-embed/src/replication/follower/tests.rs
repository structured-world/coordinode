use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_query::index::IndexState;
use coordinode_storage::engine::partition::Partition;
use parking_lot::RwLock;

use super::IndexDefinitionFollower;
use crate::Database;

/// A definition that reached the catalog after the database loaded it and
/// before the follower subscribed to applied entries raises no event the
/// follower can see. The follower takes it up when it starts, or the member
/// keeps maintaining a catalog that is gone.
#[test]
fn a_definition_stored_before_the_follower_subscribed_is_taken_up() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE INDEX idx_probe_k ON :Probe(k)")
        .expect("CREATE INDEX");
    // The catalog holds the definition; this process's registry does not,
    // as a member's whose open loaded the catalog just before it arrived.
    let id = db
        .index_registry()
        .get("idx_probe_k")
        .expect("registered by its statement")
        .id;
    db.index_registry().unregister(id);
    let engine = db.engine_handle();
    let db = Arc::new(RwLock::new(db));
    let _follower = IndexDefinitionFollower::spawn(&engine, Arc::downgrade(&db));

    // Nothing applies after the subscription: the follower must act on its
    // own start.
    assert!(
        db.read().index_registry().get("idx_probe_k").is_some(),
        "the follower did not take up a definition stored before it subscribed"
    );
}

/// A first vector waits here for the build another member runs over the
/// stored nodes. The outcome applying ends the wait, though no executor of
/// this process ran the build and nothing else is written: over none stored
/// the vector lands and fixes the dimension, and with the index withdrawn it
/// lands with nothing holding it.
#[test]
fn a_first_vector_waiting_for_another_members_build_ends_with_its_outcome() {
    use coordinode_modality::{BuildState, IndexStore as _, LocalIndexStore};
    use coordinode_query::index::{IndexDescriptor, VectorIndexConfig, publish_with_survey_txn};

    const SOON: Duration = Duration::from_secs(20);
    for withdrawn in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (:Probe {vec: [1.0, 0.0]})")
            .expect("bind the names");
        db.execute_cypher("MATCH (n:Probe) DELETE n")
            .expect("leave none stored");
        let mut published = None;
        db.commit_catalog_unseen(|txn| {
            let config = VectorIndexConfig {
                dimensions: 0,
                ..VectorIndexConfig::default()
            };
            let descriptor = IndexDescriptor::hnsw("probe_vec", "Probe", "vec", config);
            published = Some(publish_with_survey_txn(db.engine(), txn, descriptor)?);
            Ok(())
        })
        .expect("another member's CREATE");
        let def = published.expect("staged");

        let engine = db.engine_handle();
        let db = Arc::new(RwLock::new(db));
        let _follower = IndexDefinitionFollower::spawn(&engine, Arc::downgrade(&db));
        let deadline = Instant::now() + SOON;
        while !db.read().vector_index_registry().has_index("Probe", "vec") {
            assert!(Instant::now() < deadline, "the index was never taken up");
            std::thread::sleep(Duration::from_millis(10));
        }

        let (parked, parks) = std::sync::mpsc::channel();
        *coordinode_query::index::selection::ON_HELD_WAIT.lock() =
            Some(Box::new(move || parked.send(()).unwrap_or_default()));
        let (ended, ends) = std::sync::mpsc::channel();
        let writer = Arc::clone(&db);
        let writing = std::thread::spawn(move || {
            let written = writer.read().execute_cypher_shared(
                "CREATE (:Probe {vec: [1.0, 0.0, 0.0]})",
                None,
                None,
                None,
                None,
            );
            ended
                .send(written.map(|result| result.rows.len()))
                .unwrap_or_default();
        });
        parks.recv_timeout(SOON).expect("the write waits");

        let store = LocalIndexStore::new(&engine);
        let (mut record, version) = store
            .load_build(def.generation)
            .expect("read the build")
            .expect("recorded");
        record.state = if withdrawn {
            BuildState::Cancelled
        } else {
            BuildState::Published
        };
        db.read()
            .commit_catalog_unseen(|txn| {
                store.put_build_txn(txn, &record, Some(version))?;
                if withdrawn {
                    store.delete_definition_txn(txn, &def)?;
                }
                Ok(())
            })
            .expect("its outcome");
        ends.recv_timeout(SOON)
            .expect("the outcome ends the wait")
            .expect("the vector lands");
        writing.join().expect("the writer");
        assert_eq!(
            store.bound_dimension(def.id).expect("read the dimension"),
            (!withdrawn).then_some(3),
            "withdrawn {withdrawn}"
        );
    }
}

/// The label lookup's record published again (a new version of the same
/// definition, as the leader's build publishing it ready) after the database
/// loaded its catalog and before the follower subscribed. The first write
/// the database takes once the follower is started binds to the version in
/// force: a registry left at the old version refuses every write as bound to
/// a definition that changed, retries included.
#[test]
fn a_write_after_the_follower_starts_binds_to_a_definition_republished_before_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:Probe {k: 0})")
        .expect("a write before");
    // The lookup's own build publishes it ready through this registry; the
    // record is rewritten only after that, so nothing else moves it.
    let deadline = Instant::now() + Duration::from_secs(30);
    while !db
        .index_registry()
        .label_lookup()
        .is_some_and(|(def, _)| matches!(def.state, IndexState::Ready))
    {
        assert!(
            Instant::now() < deadline,
            "the label lookup never got ready"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let (lookup, registered) = db
        .index_registry()
        .label_lookup_published()
        .expect("the lookup");
    db.rewrite_label_lookup_unseen()
        .expect("the record written again");
    let stored = db
        .engine()
        .record_condition(Partition::Schema, &lookup.schema_key())
        .expect("its version");
    assert_ne!(
        registered, stored,
        "the rewrite gave the record a new version"
    );

    let engine = db.engine_handle();
    let db = Arc::new(RwLock::new(db));
    let _follower = IndexDefinitionFollower::spawn(&engine, Arc::downgrade(&db));
    db.write()
        .execute_cypher("CREATE (:Probe {k: 1})")
        .expect("the write binds to the definition in force");
    assert_eq!(
        db.read()
            .index_registry()
            .label_lookup_published()
            .map(|(_, version)| version),
        Some(stored),
        "the registry holds the version in force"
    );
}
