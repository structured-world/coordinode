use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use tempfile::TempDir;

use super::super::{
    AppliedEvent, AppliedPosition, AppliedSubscription, PendingKeys, publish, stage,
};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;

fn engine(dir: &TempDir) -> Arc<StorageEngine> {
    Arc::new(
        StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]))
        .expect("open"),
    )
}

fn followed(engine: &StorageEngine, capacity: usize) -> AppliedSubscription {
    engine.subscribe_applied_retained(Partition::Node, capacity)
}

/// Apply entry `index`, writing `key`, at `commit_ts`.
fn apply(engine: &StorageEngine, index: u64, commit_ts: u64, key: &[u8]) {
    engine
        .apply_raft_proposal(
            &crate::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: b"v".to_vec(),
            }]),
            commit_ts,
            index,
            0,
            |_| false,
        )
        .expect("apply");
}

/// Report a rise of the closed bound to `commit_ts`, which writes no key.
fn close(position: &AppliedPosition, index: u64, commit_ts: u64) {
    let seq = stage(&position.0, |seq| AppliedEvent::Keys {
        seq,
        index,
        commit_ts,
        keys: Arc::from([]),
    });
    publish(&position.0, seq);
}

fn budget() -> QueryBudget {
    QueryBudget::new(1 << 20)
}

/// The keys of a report; `None` when they are not known.
fn keys(report: PendingKeys) -> Option<Vec<Vec<u8>>> {
    match report {
        PendingKeys::Known(events) => Some(
            events
                .iter()
                .flat_map(|keys| keys.iter().cloned())
                .collect(),
        ),
        PendingKeys::Unknown => None,
    }
}

/// A watch reports the entries stamped below its view that landed since it
/// opened, each once, and neither one at the view or above it, which the
/// view does not hold, nor one that was whole before. Two watches keep their
/// own reports. Bug prevented: a search not told of an entry applied late
/// answered one node before it and another after it.
#[test]
fn a_watch_reports_once_what_lands_below_its_view() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    apply(&engine, 1, 10, b"before");

    let mut watch = sub.position().watch(20);
    let mut later = sub.position().watch(31);
    assert_eq!(keys(watch.landed()), Some(vec![]), "nothing landed yet");
    apply(&engine, 2, 30, b"above");
    apply(&engine, 3, 20, b"at the view");
    apply(&engine, 4, 19, b"below");

    assert_eq!(keys(watch.landed()), Some(vec![b"below".to_vec()]));
    assert_eq!(keys(watch.landed()), Some(vec![]), "reported once");
    assert_eq!(
        keys(later.landed()),
        Some(vec![
            b"above".to_vec(),
            b"at the view".to_vec(),
            b"below".to_vec()
        ])
    );
}

/// An entry the full queue dropped leaves what changed unknown, once; a watch
/// opened after it knows its own entries again. Bug prevented: a dropped
/// entry read as no entry, and the reader kept a part of it.
#[test]
fn an_entry_a_full_queue_dropped_is_unknown_not_absent() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 1);
    apply(&engine, 1, 10, b"fills the queue");

    let mut watch = sub.position().watch(20);
    apply(&engine, 2, 11, b"dropped");
    assert_eq!(keys(watch.landed()), None);
    assert_eq!(keys(watch.landed()), Some(vec![]), "reported once");
    assert_eq!(watch.settle(&budget()), Ok(()));
    assert_eq!(keys(sub.position().watch(20).landed()), Some(vec![]));
}

/// The consumer releasing an entry with keys before a watch read it leaves
/// what changed unknown; releasing one that was whole before the watch
/// opened, or one that wrote no key, does not. Bug prevented: the released
/// entry was gone from the queue and read as one that never landed.
#[test]
fn keys_released_before_they_were_read_are_unknown_not_absent() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let take = || while sub.try_next().is_some() {};
    apply(&engine, 1, 10, b"before");

    let mut watch = position.watch(20);
    close(&position, 2, 11);
    take();
    position.release(position.delivered());
    assert_eq!(
        keys(watch.landed()),
        Some(vec![]),
        "no key it needs is gone"
    );

    apply(&engine, 3, 12, b"after");
    take();
    position.release(position.delivered());
    assert_eq!(keys(watch.landed()), None);
}

/// The consumer releasing entries at or above the view, which the watch never
/// reports, leaves what landed known; a wider view opened beside it makes them
/// unknown to both, and only until every watch is gone. Bug prevented: any
/// write folded while a search ran sent the search to the store.
#[test]
fn entries_above_the_view_released_meanwhile_are_not_missed() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let release = || {
        while sub.try_next().is_some() {}
        position.release(position.delivered());
    };

    let mut watch = position.watch(20);
    apply(&engine, 1, 20, b"at the view");
    release();
    apply(&engine, 2, 19, b"below");
    assert_eq!(keys(watch.landed()), Some(vec![b"below".to_vec()]));

    let mut wider = position.watch(40);
    apply(&engine, 3, 30, b"in the wider view");
    release();
    assert_eq!(keys(wider.landed()), None);
    assert_eq!(keys(watch.landed()), None, "at worst a read of the store");

    drop((watch, wider));
    let mut watch = position.watch(20);
    apply(&engine, 4, 31, b"above");
    release();
    assert_eq!(keys(watch.landed()), Some(vec![]));
}

/// A partition replaced under a watch leaves what changed unknown, once.
#[test]
fn a_replacement_makes_a_watch_report_unknown() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let mut watch = sub.position().watch(20);
    engine.reset_raft_coverage(10, &[]).expect("reset");
    assert_eq!(keys(watch.landed()), None);
    assert_eq!(keys(watch.landed()), Some(vec![]));
}

/// An apply held between its write and its publication until told to go on.
struct HeldApply {
    go_on: mpsc::Sender<()>,
    applying: std::thread::JoinHandle<()>,
}

/// Start applying `key` at `commit_ts` and return once its write is visible.
fn hold_apply(engine: &Arc<StorageEngine>, commit_ts: u64, key: &'static [u8]) -> HeldApply {
    let (go_on, wait) = mpsc::channel::<()>();
    let (written, seen) = mpsc::channel::<()>();
    let wait = parking_lot::Mutex::new(wait);
    engine.pause_applies_after_write(Arc::new(move || {
        written.send(()).expect("the test listens");
        wait.lock().recv().expect("the test lets it go on");
    }));
    let applying = {
        let engine = Arc::clone(engine);
        std::thread::spawn(move || apply(&engine, 1, commit_ts, key))
    };
    seen.recv().expect("the write is in the store");
    HeldApply { go_on, applying }
}

/// Wait until a wait for an entry is registered with `position`'s queue.
fn wait_registered(position: &AppliedPosition) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while position.0.queue.lock().awaited.is_empty() {
        assert!(Instant::now() < deadline, "nobody came to wait");
        std::thread::yield_now();
    }
}

/// An entry still landing when a watch opens is reported by it, and waited
/// for until it is whole, by one park: the closed bounds published meanwhile
/// wake nobody waiting for it. Bug prevented: a read beginning in that window
/// held a part of the entry and was told of nothing.
#[test]
fn an_entry_landing_as_the_watch_opens_is_waited_for_and_no_other() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let held = hold_apply(&engine, 11, b"k");

    let mut watch = position.watch(20);
    assert_eq!(keys(watch.landed()), Some(vec![b"k".to_vec()]));
    let (settled, answer) = mpsc::channel();
    let waiting = std::thread::spawn(move || {
        let end = watch.settle(&budget());
        let parks = crate::engine::wait::PARKS.with(std::cell::Cell::get);
        settled.send((end, parks)).expect("the test listens");
    });
    wait_registered(&position);
    for index in 2..10 {
        close(&position, index, 12);
    }
    assert_eq!(position.0.queue.lock().awaited.len(), 1, "still waiting");
    assert_eq!(
        answer.try_recv(),
        Err(mpsc::TryRecvError::Empty),
        "the entry is not whole yet"
    );
    held.go_on.send(()).expect("the apply waits");
    let (end, parks) = answer.recv().expect("an answer");
    assert_eq!(end, Ok(()));
    assert!(parks <= 1, "parked {parks} times for one publication");
    waiting.join().expect("the waiter");
    held.applying.join().expect("the apply");
    assert!(position.0.queue.lock().awaited.is_empty());
}

/// Stage an entry writing `key` at `commit_ts` that has not landed whole.
fn landing(position: &AppliedPosition, index: u64, commit_ts: u64, key: &[u8]) -> u64 {
    stage(&position.0, |seq| AppliedEvent::Keys {
        seq,
        index,
        commit_ts,
        keys: Arc::from([key.to_vec()]),
    })
}

/// Of two operations waiting for two entries, the publication of one ends the
/// wait of its own alone: the other stays registered and unanswered. Bug
/// prevented: every publication went through everyone waiting.
#[test]
fn a_publication_ends_the_waits_for_its_own_entry_alone() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let first = landing(&position, 1, 10, b"first");
    let second = landing(&position, 2, 11, b"second");

    let (answered, answers) = mpsc::channel();
    // The first watch's view holds the first entry only.
    let waiting = [(11, "first"), (12, "both")].map(|(below, name)| {
        let mut watch = position.watch(below);
        keys(watch.landed()).expect("known");
        let answered = answered.clone();
        std::thread::spawn(move || {
            let end = watch.settle(&budget());
            answered.send((name, end)).expect("the test listens");
        })
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    while position.0.queue.lock().awaited.len() < 2 {
        assert!(Instant::now() < deadline, "both come to wait");
        std::thread::yield_now();
    }

    publish(&position.0, first);
    assert_eq!(answers.recv(), Ok(("first", Ok(()))));
    // The other waits for its second entry now, and for nothing else.
    let awaited = || -> Vec<u64> {
        let queue = position.0.queue.lock();
        queue.awaited.keys().map(|(seq, _)| *seq).collect()
    };
    while awaited() != [second] {
        assert!(Instant::now() < deadline, "it goes on to the second");
        std::thread::yield_now();
    }
    assert_eq!(answers.try_recv(), Err(mpsc::TryRecvError::Empty));
    publish(&position.0, second);
    assert_eq!(answers.recv(), Ok(("both", Ok(()))));
    for waiter in waiting {
        waiter.join().expect("the waiter");
    }
    assert!(position.0.queue.lock().awaited.is_empty());
}

/// A wait ends at the operation's own deadline, by the clock and without a
/// publication or a cancellation, and leaves nothing in the queue.
#[test]
fn a_wait_ends_at_the_deadline_of_the_operation() {
    fn now() -> u64 {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        u64::try_from(START.get_or_init(Instant::now).elapsed().as_nanos()).expect("in range")
    }
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let seq = landing(&position, 1, 10, b"k");

    let mut watch = position.watch(20);
    assert_eq!(keys(watch.landed()), Some(vec![b"k".to_vec()]));
    let left = Duration::from_millis(50);
    let deadline = now() + u64::try_from(left.as_nanos()).expect("in range");
    let stop = QueryBudget::new(1 << 20).with_deadline(deadline, now);
    let began = Instant::now();
    assert_eq!(watch.settle(&stop), Err(BudgetStop::Deadline));
    assert!(now() >= deadline, "not before it");
    assert!(
        began.elapsed() < Duration::from_secs(10),
        "and not long after"
    );
    assert!(position.0.queue.lock().awaited.is_empty());
    publish(&position.0, seq);
}

/// An entry the view does not hold is not waited for, however long it takes;
/// one it holds is waited for no longer than the operation runs, and a wait
/// given up leaves nothing in the queue.
#[test]
fn a_wait_ends_with_the_operation_and_never_for_an_entry_above_the_view() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = followed(&engine, 16);
    let position = sub.position();
    let held = hold_apply(&engine, 20, b"k");

    let mut at_the_entry = position.watch(20);
    assert_eq!(keys(at_the_entry.landed()), Some(vec![]), "not in the view");
    assert_eq!(at_the_entry.settle(&budget()), Ok(()));

    let mut past_it = position.watch(21);
    assert_eq!(keys(past_it.landed()), Some(vec![b"k".to_vec()]));
    let cancel = CancelFlag::new();
    let stop = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
    let waiting = std::thread::spawn(move || past_it.settle(&stop));
    wait_registered(&position);
    cancel.cancel();
    assert_eq!(
        waiting.join().expect("the waiter"),
        Err(BudgetStop::Cancelled)
    );
    assert!(position.0.queue.lock().awaited.is_empty());

    held.go_on.send(()).expect("the apply waits");
    held.applying.join().expect("the apply");
}
