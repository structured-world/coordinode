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
    trigger.wrote(Partition::Node, added, memtable);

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
    };
    let now = std::time::Instant::now();
    let mut state = TreeState::new(now);
    let pass = |state: &mut TreeState| {
        consider_tree(
            &tree,
            Partition::Node,
            state,
            || (FlushSource::Table("node".into()), 0),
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
