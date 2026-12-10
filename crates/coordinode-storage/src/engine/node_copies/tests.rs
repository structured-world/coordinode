use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{AFTER_SETS, count_requested};
use crate::engine::copy_book::Counting;
use crate::engine::open_sets::{OpenSets, SetTrees};
use crate::engine::scope::{NamespaceId, Scope};

/// Sets of two namespaces holding no trees, whose counts finish at once.
fn sets() -> (Arc<OpenSets>, Arc<SetTrees>, Arc<SetTrees>) {
    let set = |raw| Arc::new(SetTrees::new(Scope::Namespace(NamespaceId::from_raw(raw))));
    let (a, b) = (set(1), set(2));
    let sets = Arc::new(OpenSets::new(
        SetTrees::new(Scope::System),
        [Arc::clone(&a), Arc::clone(&b)],
    ));
    (sets, a, b)
}

fn done(set: &SetTrees) -> bool {
    *set.copy_book().lock().counting() == Counting::Done
}

/// The demand protocol: with nobody asking a pass does nothing; the first
/// request wakes the maintenance and a second while the demand is up does
/// not; a count is done only for the namespaces that asked.
#[test]
fn a_request_wakes_the_maintenance_once() {
    let (sets, a, b) = sets();
    assert!(!count_requested(&sets, 0), "nobody asked");
    assert!(!done(&a) && !done(&b), "no count without a request");
    a.request_copy_count();
    assert!(sets.request_copy_counts(), "the first request wakes");
    assert!(!sets.request_copy_counts(), "a second one does not");
    assert!(!count_requested(&sets, 0), "a's count is done");
    assert!(done(&a));
    assert!(!done(&b), "b never asked");
}

/// A namespace asking while a portion that already passed it is ending is
/// not lost: its one request wakes the maintenance, and the next portion
/// counts it, with no other request after it.
#[test]
fn a_request_racing_the_end_of_a_portion_is_served() {
    let (sets, a, b) = sets();
    a.request_copy_count();
    assert!(sets.request_copy_counts());
    let woke = Arc::new(AtomicBool::new(false));
    {
        let (sets, b, woke) = (Arc::clone(&sets), Arc::clone(&b), Arc::clone(&woke));
        *AFTER_SETS.lock() = Some(Box::new(move || {
            // The portion passed b, which had not asked; b asks now.
            b.request_copy_count();
            woke.store(sets.request_copy_counts(), Ordering::SeqCst);
        }));
    }
    assert!(
        !count_requested(&sets, 0),
        "a's portion leaves nothing of a"
    );
    assert!(done(&a));
    assert!(
        woke.load(Ordering::SeqCst),
        "b's one request woke the maintenance"
    );
    assert!(!done(&b), "b is not counted by the portion it raced");
    assert!(!count_requested(&sets, 0));
    assert!(done(&b), "b is counted with no other request");
}

/// A namespace whose count fails is set aside without eating another's
/// request or repeating forever, and once its fault is gone its next
/// request counts it. The fault is a key under the revision marks that
/// names no revision.
#[test]
fn a_failed_count_sets_its_namespace_aside_and_retries_on_request() {
    use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
    use crate::engine::core::Deployment;
    use crate::engine::partition::Partition;
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let deployment = Deployment::open_embedded(&config, oracle).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let bad = [coordinode_core::graph::node_history::REVISION_PREFIX, b"x"].concat();
    a.put(Partition::NodeHistory, &bad, &[]).expect("a bad key");
    b.put(Partition::NodeHistory, b"other", &[])
        .expect("b's history tree");
    let sets = Arc::clone(deployment.coordinator().sets());
    let (a_set, b_set) = (
        Arc::clone(a.set().expect("a's set")),
        Arc::clone(b.set().expect("b's set")),
    );
    // The store's own monitor may run portions too: the outcome is the same
    // whoever runs them, so each check waits for it, running portions here.
    let until = |what: &str, holds: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !holds() {
            assert!(std::time::Instant::now() < deadline, "never: {what}");
            count_requested(&sets, a.snapshot());
        }
    };
    a_set.request_copy_count();
    b_set.request_copy_count();
    sets.request_copy_counts();
    until("b counted despite a's failure", &|| done(&b_set));
    until("a set aside, not retried forever", &|| {
        !a_set.copy_count_wanted()
    });
    assert!(!done(&a_set), "a's count failed");
    assert!(!count_requested(&sets, a.snapshot()), "nothing left asked");

    a.delete(Partition::NodeHistory, &bad).expect("fault gone");
    a_set.request_copy_count();
    sets.request_copy_counts();
    until("a counted on its next request", &|| done(&a_set));
}
