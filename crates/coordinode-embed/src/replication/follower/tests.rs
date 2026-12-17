use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::RwLock;

use super::IndexDefinitionFollower;
use crate::Database;

/// A definition that reached the catalog after the database loaded it and
/// before the follower subscribed to applied entries raises no event the
/// follower can see. The follower takes it up when it starts, or the member
/// keeps maintaining, and binding its writers to, a catalog that is gone:
/// after a change of leader every write it takes would be refused as bound
/// to a definition that moved.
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
    let deadline = Instant::now() + Duration::from_secs(10);
    while db.read().index_registry().get("idx_probe_k").is_none() {
        assert!(
            Instant::now() < deadline,
            "the follower never took up a definition stored before it subscribed"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
