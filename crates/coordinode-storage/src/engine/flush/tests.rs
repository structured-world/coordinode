use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use super::*;

/// Build a minimal in-memory partition tree map for testing.
fn make_test_trees() -> (HashMap<Partition, lsm_tree::AnyTree>, tempfile::TempDir) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let mut trees = HashMap::new();
    let tree = lsm_tree::Config::new_with_generators(
        dir.path().join("node"),
        Arc::clone(&seqno),
        Arc::clone(&seqno),
    )
    .open()
    .expect("open tree");
    trees.insert(Partition::Node, tree);
    (trees, dir)
}

/// `trees` as an engine holds them: the deployment's own partitions in the
/// system set, the rest in one namespace's.
fn sets_of(trees: &HashMap<Partition, lsm_tree::AnyTree>) -> Arc<OpenSets> {
    use crate::engine::open_sets::SetTrees;
    use crate::engine::scope::{NamespaceId, Scope};
    let mut system = SetTrees::new(Scope::System);
    let mut namespace = SetTrees::new(Scope::Namespace(NamespaceId::from_raw(1)));
    for (&part, tree) in trees {
        if part.is_deployment() {
            system.insert(part, tree.clone());
        } else {
            namespace.insert(part, tree.clone());
        }
    }
    Arc::new(OpenSets::new(system, [Arc::new(namespace)]))
}

/// `threshold` for every partition, none on a capped endpoint.
fn uniform(threshold: u64) -> Arc<FlushThresholds> {
    Arc::new(FlushThresholds::new(threshold, |_| None))
}

/// Start a manager with fresh wakes; returns the monitor's wake so a test can
/// act as the write path.
fn start(
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
    gc_watermark: &Arc<AtomicU64>,
    threshold: u64,
    workers: usize,
    max_age_secs: u64,
) -> (FlushManager, Arc<Wake>) {
    let wake = Arc::new(Wake::default());
    let mgr = FlushManager::start(
        sets_of(trees),
        GcWatermarks::uniform(gc_watermark),
        uniform(threshold),
        workers,
        max_age_secs,
        Arc::clone(&wake),
        Arc::new(Wake::default()),
        None,
        MemtablePressure {
            budget: Arc::new(lsm_tree::WriteBufferBudget::default()),
            thresholds: crate::engine::config::BackpressureLimits::default().memtable_thresholds(),
            tier: Arc::new(AtomicU8::new(0)),
        },
        None,
        crate::engine::footprint::Footprints::default(),
        Arc::new(Wake::default()),
        Arc::new(AtomicBool::new(false)),
        Arc::default(),
    )
    .expect("start FlushManager");
    (mgr, wake)
}

/// Writes that outrun the flushes raise the memtable axis of the write
/// pressure to stop once the memtables of every tree in the budget hold more
/// unflushed bytes than its stop level; flushing them drops it again, with
/// nothing but the monitor's own wake-ups to notice either.
#[test]
fn unflushed_memtable_bytes_past_the_stop_level_stop_writes_until_flushed() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let budget = Arc::new(lsm_tree::WriteBufferBudget::default());
    let mut trees = HashMap::new();
    for (partition, name) in [(Partition::Node, "node"), (Partition::Adj, "adj")] {
        let tree = lsm_tree::Config::new_with_generators(
            dir.path().join(name),
            Arc::clone(&seqno),
            Arc::clone(&seqno),
        )
        .write_buffer_budget(Arc::clone(&budget))
        .open()
        .expect("open tree");
        trees.insert(partition, tree);
    }
    let limits = crate::engine::config::BackpressureLimits {
        memtable_slowdown: 32 * 1024,
        memtable_stop: 64 * 1024,
        ..crate::engine::config::BackpressureLimits::default()
    };
    let tier = Arc::new(AtomicU8::new(0));
    let wake = Arc::new(Wake::default());
    let gc_watermark = Arc::new(AtomicU64::new(0));
    // A flush threshold no write reaches and the age trigger off: only the
    // pressure moves, so the stop level is reached by the writes alone.
    let mgr = FlushManager::start(
        sets_of(&trees),
        GcWatermarks::uniform(&gc_watermark),
        uniform(u64::MAX),
        1,
        0,
        Arc::clone(&wake),
        Arc::new(Wake::default()),
        None,
        MemtablePressure {
            budget: Arc::clone(&budget),
            thresholds: limits.memtable_thresholds(),
            tier: Arc::clone(&tier),
        },
        None,
        crate::engine::footprint::Footprints::default(),
        Arc::new(Wake::default()),
        Arc::new(AtomicBool::new(false)),
        Arc::default(),
    )
    .expect("start FlushManager");

    // 40 KiB in each tree: neither alone reaches the stop level, the two
    // together do.
    let value = vec![7u8; 1024];
    for tree in trees.values() {
        for i in 0..40u32 {
            tree.insert(i.to_be_bytes(), value.clone(), u64::from(i));
        }
    }
    wake.notify();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while tier.load(Ordering::Relaxed) != 2 {
        assert!(std::time::Instant::now() < deadline, "never stopped");
        std::thread::sleep(Duration::from_millis(5));
    }

    for tree in trees.values() {
        tree.flush_active_memtable(0).expect("flush");
    }
    wake.notify();
    while tier.load(Ordering::Relaxed) != 0 {
        assert!(std::time::Instant::now() < deadline, "never released");
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(mgr);
}

/// A partition whose flushes land on an endpoint with a hard limit flushes
/// its memtable at half that endpoint's recovery reserve, so the table fits
/// where flushes run; a partition landing elsewhere keeps the configured
/// size. With no reserve the configured size stays, never one that would
/// flush every write, and a changed reserve is taken at the next refresh.
#[test]
fn a_capped_endpoint_brings_the_flush_threshold_of_its_partitions_down() {
    use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
    let dir = tempfile::TempDir::new().expect("tempdir");
    let footprints = crate::engine::footprint::Footprints::open(&[EndpointConfig::new(
        "capped",
        dir.path(),
        Media::Ssd,
        Durability::Durable,
        Tier::Warm,
    )
    .with_hard_limit_bytes(64 << 20)
    .with_recovery_reserve_bytes(4 << 20)])
    .expect("footprints");
    let capped = Arc::clone(footprints.get("capped").expect("a limit"));
    let thresholds = FlushThresholds::new(64 << 20, |part| {
        (part == Partition::Node).then(|| Arc::clone(&capped))
    });
    assert_eq!(thresholds.of(Partition::Node), 2 << 20);
    assert_eq!(thresholds.of(Partition::Adj), 64 << 20, "another endpoint");

    capped.set_limit(64 << 20, 0);
    thresholds.refresh();
    assert_eq!(thresholds.of(Partition::Node), 64 << 20, "no reserve");

    capped.set_limit(64 << 20, 4096);
    thresholds.refresh();
    assert_eq!(
        thresholds.of(Partition::Node),
        MIN_LIMITED_FLUSH_BYTES,
        "a tiny reserve does not flush every write"
    );
}

#[test]
fn flush_manager_starts_and_stops() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    // 64MB threshold (won't trigger in this test), age trigger disabled.
    let (mgr, _wake) = start(&trees, &gc_watermark, 64 * 1024 * 1024, 1, 0);

    // Brief sleep to let threads spin up.
    std::thread::sleep(Duration::from_millis(120));

    // Drop manager: should join all threads cleanly without hanging, though
    // the monitor is parked with no deadline.
    drop(mgr);
}

/// Whether `done` holds before a deadline far past any healthy flush. A
/// loaded host can take hundreds of milliseconds to rotate and write a table,
/// so the deadline only bounds a manager that never flushes; a passing run
/// returns as soon as `done` holds.
fn flushed_within_deadline(mut done: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    done()
}

/// Start a manager over `trees` that also flushes the tables `tables` lists,
/// with a 1-byte size trigger and no age trigger.
fn start_with_tables(
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
    workers: usize,
    tables: TableSource,
) -> (FlushManager, Arc<Wake>) {
    let wake = Arc::new(Wake::default());
    let mgr = FlushManager::start(
        sets_of(trees),
        GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
        uniform(1),
        workers,
        0,
        Arc::clone(&wake),
        Arc::new(Wake::default()),
        None,
        MemtablePressure {
            budget: Arc::new(lsm_tree::WriteBufferBudget::default()),
            thresholds: crate::engine::config::BackpressureLimits::default().memtable_thresholds(),
            tier: Arc::new(AtomicU8::new(0)),
        },
        Some(tables),
        crate::engine::footprint::Footprints::default(),
        Arc::new(Wake::default()),
        Arc::new(AtomicBool::new(false)),
        Arc::default(),
    )
    .expect("start FlushManager");
    (mgr, wake)
}

/// A table tree of its own under `dir`, named `name` on disk.
fn table_tree(
    dir: &std::path::Path,
    name: &str,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
) -> lsm_tree::AnyTree {
    lsm_tree::Config::new_with_generators(dir.join(name), Arc::clone(seqno), Arc::clone(seqno))
        .open()
        .expect("open table tree")
}

/// Two live tables of one name in two namespaces are flushed apart: a flush
/// of one, held on its tree, keeps no sealed memtable of the other waiting.
/// The monitor kept a table's state by its name, so the held flush of one
/// counted as the other's queued request and the other was never flushed.
#[test]
fn a_held_flush_of_one_table_does_not_hold_back_another_of_its_name() {
    use crate::engine::scope::NamespaceId;
    let (trees, dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let (a, b) = (
        table_tree(dir.path(), "a-trades", &seqno),
        table_tree(dir.path(), "b-trades", &seqno),
    );
    let listed = vec![
        TableTree::listed(
            NamespaceId::from_raw(1),
            "trades",
            &a,
            Arc::default(),
            Arc::default(),
        ),
        TableTree::listed(
            NamespaceId::from_raw(2),
            "trades",
            &b,
            Arc::default(),
            Arc::default(),
        ),
    ];
    // A's flush waits on its tree's flush lock until the test lets it go.
    let lock = a.get_flush_lock();
    a.insert(b"k", b"over the threshold", seqno.next());
    b.insert(b"k", b"over the threshold", seqno.next());

    // Two workers: one waits on A's flush, the other is free for B's.
    let (mgr, _wake) = start_with_tables(&trees, 2, Box::new(move || listed.clone()));
    // Bound after the manager, so an unwinding drops it first.
    let held = lock;
    // Seen before A is let go, and A let go before any assert: a worker
    // waits on A's flush lock, and the manager's drop waits for its workers.
    let b_flushed = flushed_within_deadline(|| b.table_count() > 0);
    let a_tables_held = a.table_count();
    drop(held);
    let a_flushed = flushed_within_deadline(|| a.table_count() > 0);
    drop(mgr);
    assert!(b_flushed, "b's sealed memtable waited for a's held flush");
    assert_eq!(a_tables_held, 0, "a's flush was held");
    assert!(a_flushed, "a flushed once let go");
}

/// A table dropped and created again under its name, with no monitor pass
/// between, starts with a state of its own: the flush still running for the
/// old tree keeps no sealed memtable of the new one waiting. The monitor kept
/// a table's state by its name, so the new tree took the old one's queued
/// request over and was never flushed while that request ran.
#[test]
fn a_table_created_again_under_its_name_takes_no_state_of_the_old_one() {
    use crate::engine::scope::NamespaceId;
    let (trees, dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let (old, new) = (
        table_tree(dir.path(), "old-trades", &seqno),
        table_tree(dir.path(), "new-trades", &seqno),
    );
    // Both tables are of one namespace.
    let metrics: Arc<crate::engine::owned_metrics::NamespaceTableSeries> = Arc::default();
    let listed = Arc::new(parking_lot::Mutex::new(vec![TableTree::listed(
        NamespaceId::from_raw(1),
        "trades",
        &old,
        Arc::default(),
        Arc::clone(&metrics),
    )]));
    // The old tree's flush waits on its flush lock until the test lets it go.
    let lock = old.get_flush_lock();
    old.insert(b"k", b"over the threshold", seqno.next());

    let source = {
        let listed = Arc::clone(&listed);
        Box::new(move || listed.lock().clone())
    };
    let (mgr, wake) = start_with_tables(&trees, 2, source);
    // Bound after the manager, so an assert unwinding drops it first: a
    // worker waits on the old tree's flush lock, and the manager's drop
    // waits for its workers.
    let held = lock;
    // The monitor sealed the old tree's memtable and queued its flush.
    assert!(
        flushed_within_deadline(
            || old.active_memtable().size() == 0 && old.sealed_memtable_count() > 0
        ),
        "the old tree's memtable was never sealed"
    );
    {
        // No pass between the old table's drop and the new one's creation.
        let _between_passes = mgr.hold_monitor();
        *listed.lock() = vec![TableTree::listed(
            NamespaceId::from_raw(1),
            "trades",
            &new,
            Arc::default(),
            Arc::clone(&metrics),
        )];
        new.insert(b"k", b"over the threshold", seqno.next());
    }
    wake.notify();
    // Seen while the old flush is held, which is let go before any assert.
    let new_flushed = flushed_within_deadline(|| new.table_count() > 0);
    drop(held);
    drop(mgr);
    assert!(new_flushed, "the new table waited for the old one's flush");
}

/// A sealed memtable is flushed with no size or age trigger: the monitor
/// queues every sealed memtable it finds.
#[test]
fn a_sealed_memtable_is_flushed_without_a_size_or_age_trigger() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();

    // Write a small value so the memtable is non-empty before sealing.
    tree.insert(b"key1", b"value1", seqno.next());

    tree.rotate_memtable();
    assert_eq!(tree.sealed_memtable_count(), 1, "one sealed before start");

    // No size trigger and no age trigger: only the sealed memtable is due.
    let (mgr, _wake) = start(&trees, &gc_watermark, u64::MAX, 1, 0);

    let flushed = flushed_within_deadline(|| tree.sealed_memtable_count() == 0);

    drop(mgr);
    assert!(
        flushed,
        "FlushManager should have flushed the sealed memtable"
    );
}

#[test]
fn flush_manager_flushes_when_size_threshold_exceeded() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();

    // Write enough data to exceed a tiny threshold (1 byte).
    tree.insert(b"key1", b"value1_some_data", seqno.next());

    // 1 byte threshold, so it always triggers; high sealed count so only the
    // size trigger fires; age trigger disabled.
    let (mgr, _wake) = start(&trees, &gc_watermark, 1, 1, 0);

    // After the flush: nothing sealed and the active memtable empty again.
    let flushed = flushed_within_deadline(|| {
        tree.sealed_memtable_count() == 0 && tree.active_memtable().size() == 0
    });

    drop(mgr);
    assert!(
        flushed,
        "FlushManager should have rotated and flushed the memtable"
    );
}

/// A write that crosses the threshold after the monitor went to sleep wakes
/// it through the trigger: the monitor has no timer that would find the
/// write otherwise.
#[test]
fn a_write_through_the_trigger_wakes_the_sleeping_monitor() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();

    let (mgr, wake) = start(&trees, &gc_watermark, 8, 1, 0);
    let trigger = FlushTrigger::new(wake, uniform(8));
    // Let the monitor find nothing and park with no deadline.
    std::thread::sleep(Duration::from_millis(100));

    let (added, memtable) = tree.insert(b"key1", b"a value longer than eight bytes", seqno.next());
    trigger.wrote(&tree, Partition::Node, added, memtable);

    let flushed = flushed_within_deadline(|| {
        tree.sealed_memtable_count() == 0 && tree.active_memtable().size() == 0
    });
    drop(mgr);
    assert!(flushed, "the triggered write was not flushed");
}

/// Sealed memtables waiting for a flush do not make the monitor seal a small
/// active memtable as well: that only lengthens the backlog by a memtable on
/// every wake. The active memtable is sealed once it passes its threshold.
#[test]
fn a_sealed_backlog_leaves_a_small_active_memtable_alone() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();
    for i in 0..6u32 {
        tree.insert(i.to_be_bytes(), b"sealed", seqno.next());
        tree.rotate_memtable();
    }
    let small = tree.insert(b"small", b"v", seqno.next()).1;
    let threshold = small + 64;

    // One monitor pass over the tree, with the queue it sends flushes to.
    let (sender, queue) = flume::bounded(8);
    let cfg = FlushMonitorConfig {
        sender,
        gc_watermarks: GcWatermarks::uniform(&gc_watermark),
        thresholds: uniform(threshold),
        max_memtable_age_secs: 0,
        shutdown: Arc::new(AtomicBool::new(false)),
        wake: Arc::new(Wake::default()),
        pressure: MemtablePressure {
            budget: Arc::new(lsm_tree::WriteBufferBudget::default()),
            thresholds: crate::engine::config::BackpressureLimits::default().memtable_thresholds(),
            tier: Arc::new(AtomicU8::new(0)),
        },
        tables: None,
        footprints: crate::engine::footprint::Footprints::default(),
        squeeze_releases_journal: Arc::new(AtomicBool::new(true)),
        hold: Arc::default(),
    };
    let now = std::time::Instant::now();
    let mut state = TreeState::new(now);
    let pass = |state: &mut TreeState| {
        consider_tree(
            &tree,
            Partition::Node,
            state,
            || {
                (
                    FlushSource::Table(
                        crate::engine::scope::NamespaceId::from_raw(1),
                        "node".into(),
                    ),
                    0,
                )
            },
            now,
            &cfg,
            false,
            &mut None,
        );
    };

    pass(&mut state);
    assert_eq!(
        (tree.sealed_memtable_count(), tree.active_memtable().size()),
        (6, small),
        "the small active memtable stays active"
    );
    assert!(queue.try_recv().is_ok(), "the sealed memtables are queued");

    // Past its threshold the same pass seals it.
    tree.insert(b"large", vec![7u8; 128], seqno.next());
    pass(&mut state);
    assert_eq!(
        (tree.sealed_memtable_count(), tree.active_memtable().size()),
        (7, 0),
        "the memtable past its threshold was sealed"
    );
}

#[test]
fn flush_manager_multiple_workers_no_panic() {
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    // 4 workers, every trigger on, to exercise concurrency.
    let (mgr, _wake) = start(&trees, &gc_watermark, 1, 4, 0);

    std::thread::sleep(Duration::from_millis(150));
    drop(mgr); // must not panic or deadlock
}

#[test]
fn flush_manager_age_trigger_rotates_idle_memtable() {
    // A memtable with even one byte of data must roll over to SST
    // after `max_memtable_age_secs`, independent of the size threshold.
    // Without this, light-load workloads could sit in volatile memory
    // for hours; combined with the oplog purge gate, oplog
    // retention would grow without bound waiting for size-based flush.
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();

    // One tiny write, nowhere near the size threshold.
    tree.insert(b"k", b"v", seqno.next());
    assert!(
        tree.active_memtable().size() > 0,
        "precondition: data lives in the active memtable"
    );

    // age trigger = 1 second, size & sealed thresholds effectively off. The
    // monitor sleeps until the age deadline, with no other wakeup.
    let (mgr, _wake) = start(&trees, &gc_watermark, u64::MAX, 1, 1);

    let flushed = flushed_within_deadline(|| {
        tree.sealed_memtable_count() == 0 && tree.active_memtable().size() == 0
    });

    drop(mgr);
    assert!(
        flushed,
        "age trigger should have rotated the lone memtable entry to SST"
    );
}

/// A memtable sealed while the workers' queue was full is flushed once the
/// workers free up, even when its partition then stays idle: the monitor's
/// size, backlog and age gates no longer see it (the active memtable is
/// empty and one sealed memtable is under the backlog limit), so only the
/// sealed memtable itself can bring it back.
#[test]
fn a_memtable_sealed_while_the_queue_was_full_is_flushed_later() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    // More partitions due at once than one busy worker and its queue of 8
    // can take: one request has to be turned away.
    let partitions = [
        Partition::Node,
        Partition::Adj,
        Partition::EdgeProp,
        Partition::Blob,
        Partition::BlobRef,
        Partition::Schema,
        Partition::Idx,
        Partition::Counter,
        Partition::VectorF32,
        Partition::Registry,
    ];
    let mut trees = HashMap::new();
    for partition in partitions {
        let tree = lsm_tree::Config::new_with_generators(
            dir.path().join(partition.name()),
            Arc::clone(&seqno),
            Arc::clone(&seqno),
        )
        .open()
        .expect("open tree");
        tree.insert(b"k", b"value over the threshold", seqno.next());
        trees.insert(partition, tree);
    }
    let gc_watermark = Arc::new(AtomicU64::new(0));

    // Every flush waits on its tree's flush lock, so the one worker holds
    // its first request while the monitor seals all ten and fills the queue.
    let held: Vec<_> = trees.values().map(|tree| tree.get_flush_lock()).collect();
    // Size trigger at 1 byte, backlog limit above one sealed memtable, no
    // age trigger: once sealed, an idle partition is due by nothing else.
    let (mgr, _wake) = start(&trees, &gc_watermark, 1, 1, 0);
    // One worker flushes the ten trees one after another, each a table
    // write with its syncs: on a host whose disk other work saturates that
    // has taken over 5 s. A request lost for good never flushes at all, so a
    // generous bound still tells the two apart.
    const PATIENCE: Duration = Duration::from_secs(30);
    let deadline = std::time::Instant::now() + PATIENCE;
    while trees.values().any(|tree| tree.active_memtable().size() > 0) {
        assert!(
            std::time::Instant::now() < deadline,
            "the monitor never sealed every memtable"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(100));
    drop(held);

    let deadline = std::time::Instant::now() + PATIENCE;
    loop {
        let left: Vec<&str> = trees
            .iter()
            .filter(|(_, tree)| tree.sealed_memtable_count() > 0)
            .map(|(partition, _)| partition.name())
            .collect();
        if left.is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "sealed memtables never flushed: {left:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    drop(mgr);
}

#[test]
fn flush_manager_age_zero_disables_time_based_trigger() {
    // max_memtable_age_secs == 0 disables the age trigger: size and
    // sealed-count gates alone, no implicit time rotation.
    let (trees, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();

    tree.insert(b"k", b"v", seqno.next());

    let (mgr, _wake) = start(&trees, &gc_watermark, u64::MAX, 1, 0);

    // The active memtable must still hold its byte: nothing else has been
    // touched to push it out.
    std::thread::sleep(Duration::from_millis(400));
    let stayed = tree.active_memtable().size() > 0 && tree.sealed_memtable_count() == 0;
    drop(mgr);
    assert!(
        stayed,
        "with age trigger off, idle memtable must remain in memory"
    );
}

/// A memtable a writer seals while a flush syncs the journal is not written
/// by that flush: its entries may have been journaled after the sync began,
/// and a table must never hold an entry the journal could still lose.
#[test]
fn a_memtable_sealed_during_the_journal_sync_waits_for_the_next_flush() {
    let (trees, _dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = trees.get(&Partition::Node).expect("node tree").clone();
    tree.insert(b"early", b"synced", seqno.next());
    tree.rotate_memtable();

    let flushed = flush_portion(
        &tree,
        0,
        &crate::engine::footprint::Footprints::default(),
        true,
        || {
            // A writer journals, applies and seals while the sync runs.
            tree.insert(b"late", b"unsynced", seqno.next());
            tree.seal_active_memtable(1);
            Ok(())
        },
        || None,
    )
    .expect("flush");

    assert!(
        matches!(flushed, Portion::Flushed(_)),
        "the early memtable is written"
    );
    assert_eq!(
        tree.sealed_memtable_count(),
        1,
        "the memtable sealed during the sync stays for the next flush"
    );
    assert!(
        tree.get(b"late", lsm_tree::MAX_SEQNO)
            .expect("read")
            .is_some()
            && tree.table_count() == 1,
        "only the early memtable reached a table"
    );
}

/// A tree under an 8 MiB endpoint whose root already holds `held` bytes,
/// and that endpoint's footprints.
fn tree_under_limit(
    held: u64,
) -> (
    lsm_tree::AnyTree,
    crate::engine::footprint::Footprints,
    tempfile::TempDir,
) {
    use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
    let dir = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        dir.path().join("held"),
        vec![1u8; usize::try_from(held).expect("fits")],
    )
    .expect("fill");
    let footprints = crate::engine::footprint::Footprints::open(&[EndpointConfig::new(
        "ep",
        dir.path(),
        Media::Nvme,
        Durability::Durable,
        Tier::Hot,
    )
    .with_hard_limit_bytes(8 << 20)])
    .expect("footprints");
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = lsm_tree::Config::new_with_generators(
        dir.path().join("node"),
        Arc::clone(&seqno),
        Arc::clone(&seqno),
    )
    .open()
    .expect("open tree");
    (tree, footprints, dir)
}

/// Seal a memtable of `rows` 16 KiB rows starting at `first`.
fn seal_rows(tree: &lsm_tree::AnyTree, first: u64, rows: u64) {
    for row in first..first + rows {
        tree.insert(row.to_be_bytes(), vec![7u8; 16 * 1024], row);
    }
    tree.seal_active_memtable(1);
}

/// With no journal a background flush frees nothing on its endpoint: once
/// the endpoint holds its client ceiling and the tree has tables a compaction
/// can free room from, the portion is left to that compaction and every
/// sealed memtable stays.
#[test]
fn a_flush_at_the_client_ceiling_leaves_the_room_to_compaction() {
    let (tree, footprints, _dir) = tree_under_limit(7 << 20);
    // A table already installed, written past the footprints.
    seal_rows(&tree, 0, 4);
    flush_portion(
        &tree,
        0,
        &crate::engine::footprint::Footprints::default(),
        false,
        || Ok(()),
        || None,
    )
    .expect("table");
    seal_rows(&tree, 100, 4);

    let left = flush_portion(&tree, 0, &footprints, false, || Ok(()), || None).expect("flush");
    assert!(
        footprints.get("ep").expect("capped").charged()
            >= footprints.get("ep").expect("capped").client_ceiling(),
        "precondition: the endpoint holds its client ceiling"
    );
    assert_eq!(left, Portion::LeftToCompaction);
    assert_eq!(tree.sealed_memtable_count(), 1, "the memtable waits");
    assert_eq!(tree.table_count(), 1, "nothing new landed");
}

/// A tree with no table has nothing a compaction could free room from: its
/// flush at the client ceiling still goes, so the store never waits for work
/// that does not exist.
#[test]
fn a_flush_at_the_client_ceiling_with_nothing_to_compact_still_goes() {
    let (tree, footprints, _dir) = tree_under_limit(7 << 20);
    seal_rows(&tree, 0, 4);

    let flushed = flush_portion(&tree, 0, &footprints, false, || Ok(()), || None).expect("flush");
    assert!(matches!(flushed, Portion::Flushed(_)), "{flushed:?}");
    assert_eq!(tree.sealed_memtable_count(), 0);
}

/// Below the client ceiling a portion is held to what is left under it: of
/// two sealed memtables, only the oldest goes when the remainder is smaller
/// than it, and it goes alone though larger.
#[test]
fn a_flush_below_the_client_ceiling_is_held_to_the_remainder() {
    let (tree, footprints, _dir) = tree_under_limit((7 << 20) - (16 << 10));
    seal_rows(&tree, 0, 4);
    seal_rows(&tree, 100, 4);

    let flushed = flush_portion(&tree, 0, &footprints, false, || Ok(()), || None).expect("flush");
    assert!(matches!(flushed, Portion::Flushed(_)), "{flushed:?}");
    assert_eq!(tree.sealed_memtable_count(), 1, "the newer memtable waits");
}

/// A flush that gives back journal is not held to the client ceiling: it is
/// the flush that frees room.
#[test]
fn a_flush_releasing_journal_goes_at_the_client_ceiling() {
    let (tree, footprints, _dir) = tree_under_limit(7 << 20);
    seal_rows(&tree, 0, 4);
    flush_portion(&tree, 0, &footprints, true, || Ok(()), || None).expect("table");
    seal_rows(&tree, 100, 4);

    let flushed = flush_portion(&tree, 0, &footprints, true, || Ok(()), || None).expect("flush");
    assert!(matches!(flushed, Portion::Flushed(_)), "{flushed:?}");
}
