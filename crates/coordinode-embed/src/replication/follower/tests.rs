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
