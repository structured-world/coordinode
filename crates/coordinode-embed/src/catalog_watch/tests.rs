use std::sync::Arc;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::applied::AppliedEvent;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

use super::{CatalogWatch, QUEUE, Wakes};

/// How long a wake-up that must not come is given to come.
const QUIET: Duration = Duration::from_millis(300);
/// How long a wake-up that must come is waited for.
const WOKEN: Duration = Duration::from_secs(60);

/// An engine whose snapshot steps behind a commit in flight at once, with the
/// oracle its commits take their timestamps from.
fn engine(dir: &tempfile::TempDir) -> (Arc<StorageEngine>, Arc<TimestampOracle>) {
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
    .expect("open");
    engine.set_snapshot_wait_ms(0);
    (Arc::new(engine), oracle)
}

/// Apply a write of label schema `name` at `commit_ts`.
fn apply_schema(engine: &StorageEngine, name: &str, commit_ts: u64) {
    engine
        .apply_proposal_at(
            &coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Schema,
                key: format!("schema:label:{name}").into_bytes(),
                value: b"v".to_vec(),
            }]),
            commit_ts,
        )
        .expect("apply");
}

/// A commit's entry is handed out once applied, while the commit may still be
/// in flight, and a snapshot stays below it until it withdraws. The worker is
/// woken only when the catalog it then reads holds the change: woken before,
/// it found the catalog unchanged and slept, nothing woke it again, and the
/// change waited for an index that never followed it.
#[test]
fn a_worker_is_woken_when_its_view_holds_the_change() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (engine, oracle) = engine(&dir);
    let worker = engine.subscribe_applied_retained(Partition::Node, 16);
    let stop = worker.stopper();
    let watch = CatalogWatch::spawn(&engine, vec![worker.nudger()]);
    let (woken, views) = std::sync::mpsc::channel();
    let reader = Arc::clone(&engine);
    let sleeper = std::thread::spawn(move || {
        // The view the worker reads the catalog at, on each wake-up.
        while worker.next(None).is_none() {
            if woken.send(reader.snapshot()).is_err() {
                break;
            }
        }
    });

    let admit = || {
        engine
            .pending_commits()
            .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
            .expect("admit")
    };
    // An unrelated commit stamped below the change holds the view as well.
    let (_, below) = admit();
    let (first, first_admission) = admit();
    apply_schema(&engine, "First", first);
    assert_eq!(
        views.recv_timeout(QUIET),
        Err(RecvTimeoutError::Timeout),
        "woken for a change its view at {first} does not hold"
    );
    drop(first_admission);
    assert_eq!(
        views.recv_timeout(QUIET),
        Err(RecvTimeoutError::Timeout),
        "woken while a commit below the change holds the view back"
    );

    // A second change applied meanwhile does not put the first one off.
    let (second, second_admission) = admit();
    apply_schema(&engine, "Second", second);
    drop(below);
    let view = views.recv_timeout(WOKEN).expect("woken for the first");
    assert!(view > first, "the view {view} does not hold {first}");
    assert_eq!(
        views.recv_timeout(QUIET),
        Err(RecvTimeoutError::Timeout),
        "woken for a change its view at {second} does not hold"
    );
    drop(second_admission);
    let view = views.recv_timeout(WOKEN).expect("woken for the second");
    assert!(view > second, "the view {view} does not hold {second}");

    drop(watch);
    drop(views);
    stop.stop();
    sleeper.join().expect("the sleeper ends");
}

/// Schema changes that never pause are taken a portion at a time: taken until
/// none is left, they would keep the watch from the wake-up it already owes
/// and from its stop. The first change stays the one owed.
#[test]
fn changes_without_a_pause_are_taken_a_portion_at_a_time() {
    let change = |commit_ts: u64| AppliedEvent::Keys {
        seq: commit_ts,
        index: 0,
        commit_ts,
        keys: Arc::from([b"schema:label:Busy".to_vec()]),
    };
    let mut taken = 1;
    let mut wakes = Wakes::default();
    wakes.take_portion(
        change(1),
        || {
            taken += 1;
            assert!(taken <= QUEUE as u64, "took more than a portion");
            Some(change(taken))
        },
        || 0,
    );
    assert_eq!(taken, QUEUE as u64, "a portion is taken whole");
    assert_eq!(wakes.owed, Some(1), "the first change is still owed");
    assert_eq!(wakes.later, Some(QUEUE as u64));
}

/// Closing the store does not wait for a commit the watch waits out.
#[test]
fn a_watch_waiting_for_a_commit_stops_at_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (engine, oracle) = engine(&dir);
    let worker = engine.subscribe_applied_retained(Partition::Node, 16);
    let watch = CatalogWatch::spawn(&engine, vec![worker.nudger()]);
    let (change, _admission) = engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit");
    apply_schema(&engine, "Held", change);
    // Long enough for the watch to take the change and wait for its commit.
    std::thread::sleep(QUIET);

    let (stopped, ended) = std::sync::mpsc::channel();
    let closing = std::thread::spawn(move || {
        drop(watch);
        stopped.send(())
    });
    ended
        .recv_timeout(WOKEN)
        .expect("the watch stops while the commit is in flight");
    closing
        .join()
        .expect("join")
        .expect("the test waits for it");
}
