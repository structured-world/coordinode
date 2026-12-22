use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use super::*;

/// A system set with no tree and one namespace set holding a node tree, which
/// is returned too.
fn make_test_trees() -> (Arc<OpenSets>, lsm_tree::AnyTree, tempfile::TempDir) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = lsm_tree::Config::new_with_generators(
        dir.path().join("node"),
        Arc::clone(&seqno),
        Arc::clone(&seqno),
    )
    .open()
    .expect("open tree");
    let mut set = crate::engine::open_sets::SetTrees::new(crate::engine::scope::Scope::Namespace(
        crate::engine::scope::NamespaceId::from_raw(1),
    ));
    set.insert(Partition::Node, tree.clone());
    let sets = OpenSets::new(
        crate::engine::open_sets::SetTrees::new(crate::engine::scope::Scope::System),
        [Arc::new(set)],
    );
    (Arc::new(sets), tree, dir)
}

/// The monitor's copy count for these trees, which hold no namespace's
/// copies: nothing to count.
fn no_copies() -> CopyUpkeep {
    Box::new(|| false)
}

#[test]
fn compaction_scheduler_starts_and_stops() {
    let (trees, _tree, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let sched = CompactionScheduler::start(
        trees,
        GcWatermarks::uniform(&gc_watermark),
        1,                       // 1 worker
        8,                       // l0_urgent_threshold
        64 * 1024 * 1024 * 1024, // debt_urgent_bytes
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Arc::new(Wake::default()),
        CompactionStrategyKind::Leveled,
        None,
        no_copies(),
    )
    .expect("start CompactionScheduler");

    std::thread::sleep(Duration::from_millis(120));
    drop(sched);
}

#[test]
fn compaction_priority_rules() {
    const GIB: u64 = 1024 * 1024 * 1024;
    // Adj is High by default.
    assert_eq!(
        compaction_priority(Partition::Adj, 0, 8, 0, 64 * GIB),
        CompactionPriority::High,
    );
    // Blob is Low by default.
    assert_eq!(
        compaction_priority(Partition::Blob, 0, 8, 0, 64 * GIB),
        CompactionPriority::Low,
    );
    // Node is Normal by default.
    assert_eq!(
        compaction_priority(Partition::Node, 0, 8, 0, 64 * GIB),
        CompactionPriority::Normal,
    );
    // L0 above threshold → Urgent, regardless of partition.
    assert_eq!(
        compaction_priority(Partition::Node, 9, 8, 0, 64 * GIB),
        CompactionPriority::Urgent,
    );
    assert_eq!(
        compaction_priority(Partition::Adj, 9, 8, 0, 64 * GIB),
        CompactionPriority::Urgent,
    );
    assert_eq!(
        compaction_priority(Partition::Blob, 9, 8, 0, 64 * GIB),
        CompactionPriority::Urgent,
    );
    // L0 exactly at threshold → not Urgent.
    assert_eq!(
        compaction_priority(Partition::Node, 8, 8, 0, 64 * GIB),
        CompactionPriority::Normal,
    );
    // Pending-compaction byte debt at or above the urgent level → Urgent,
    // even with a short L0 (heavy-overwrite workloads accumulate debt in
    // the mid levels without a tall L0).
    assert_eq!(
        compaction_priority(Partition::Node, 0, 8, 64 * GIB, 64 * GIB),
        CompactionPriority::Urgent,
    );
    // Just below the debt level → the partition's default priority.
    assert_eq!(
        compaction_priority(Partition::Node, 0, 8, 64 * GIB - 1, 64 * GIB),
        CompactionPriority::Normal,
    );
    // A zero debt threshold disables the debt axis entirely.
    assert_eq!(
        compaction_priority(Partition::Node, 0, 8, u64::MAX, 0),
        CompactionPriority::Normal,
    );
}

/// A compaction that did work is counted for its partition, with its
/// duration. Two requests reach the worker, the second finds the merge done.
#[test]
fn a_compaction_that_did_work_is_counted_for_its_partition() {
    use metrics::{CounterFn, HistogramFn, Key, KeyName, Metadata, Recorder, SharedString, Unit};
    use std::sync::Mutex;

    /// A metric's name and its labels.
    type Recorded = (String, Vec<(String, String)>);
    /// What a recorder saw: each counter increment and histogram sample.
    #[derive(Default)]
    struct Seen(Mutex<Vec<Recorded>>);
    struct Handle(Key, Arc<Seen>);
    impl CounterFn for Handle {
        fn increment(&self, _: u64) {
            self.record();
        }
        fn absolute(&self, _: u64) {}
    }
    impl HistogramFn for Handle {
        fn record(&self, _: f64) {
            Handle::record(self);
        }
    }
    impl Handle {
        fn record(&self) {
            let labels = self
                .0
                .labels()
                .map(|l| (l.key().to_owned(), l.value().to_owned()))
                .collect();
            self.1
                .0
                .lock()
                .expect("seen")
                .push((self.0.name().to_owned(), labels));
        }
    }
    struct Capture(Arc<Seen>);
    impl Recorder for Capture {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, key: &Key, _: &Metadata<'_>) -> metrics::Counter {
            metrics::Counter::from_arc(Arc::new(Handle(key.clone(), Arc::clone(&self.0))))
        }
        fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> metrics::Gauge {
            metrics::Gauge::noop()
        }
        fn register_histogram(&self, key: &Key, _: &Metadata<'_>) -> metrics::Histogram {
            metrics::Histogram::from_arc(Arc::new(Handle(key.clone(), Arc::clone(&self.0))))
        }
    }

    let (_trees, tree, _dir) = make_test_trees();
    let seqno = lsm_tree::SequenceNumberCounter::default();
    // Overlapping L0 tables, enough for the leveled strategy to merge them.
    for round in 0_u64..8 {
        for i in 0_u64..20 {
            tree.insert(
                format!("key{i:04}").as_bytes(),
                round.to_le_bytes(),
                seqno.next(),
            );
        }
        tree.rotate_memtable();
        let lock = tree.get_flush_lock();
        tree.flush(&lock, 0).expect("flush");
    }

    let seen = Arc::new(Seen::default());
    let recorder = Capture(Arc::clone(&seen));
    let (sender, receiver) = flume::bounded(2);
    for _ in 0..2 {
        sender
            .send(CompactionRequest {
                tree: TreeRef::Partition(tree.downgrade()),
                source: CompactionSource::Partition(crate::engine::scope::TreeId::namespace(
                    crate::engine::scope::NamespaceId::from_raw(1),
                    Partition::Node,
                )),
                strategy: CompactionStrategyKind::Leveled.for_tree(),
                priority: CompactionPriority::Urgent,
                gc_watermark: seqno.get(),
                queued: Arc::default(),
            })
            .expect("queue");
    }
    drop(sender);
    let compacted = Wake::default();
    metrics::with_local_recorder(&recorder, || {
        compaction_worker_loop(receiver, &compacted, &AtomicBool::new(false));
    });

    let seen = seen.0.lock().expect("seen");
    let node = |name: &str| {
        seen.iter()
            .filter(|(n, labels)| {
                n == name && labels.iter().any(|(k, v)| k == "partition" && v == "node")
            })
            .count()
    };
    let total = node("coordinode_storage_compaction_total");
    assert!(total >= 1, "a compaction that merged the tables: {seen:?}");
    // Each counted compaction names what it did: a move and a merge cost
    // differently.
    assert!(
        seen.iter()
            .filter(|(n, _)| n == "coordinode_storage_compaction_total")
            .all(|(_, labels)| labels.iter().any(
                |(k, v)| k == "action" && ["merged", "moved", "dropped"].contains(&v.as_str())
            )),
        "a compaction counted without its action: {seen:?}"
    );
    assert_eq!(
        node("coordinode_storage_compaction_duration_seconds"),
        total
    );
}

/// A tree of its own with overlapping L0 tables, enough for the leveled
/// strategy to merge them; the tree, its runs and the seqno it reached.
fn tree_with_due_merge(dir: &std::path::Path, name: &str) -> (lsm_tree::AnyTree, u64) {
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let tree = lsm_tree::Config::new_with_generators(
        dir.join(name),
        Arc::clone(&seqno),
        Arc::clone(&seqno),
    )
    .open()
    .expect("open tree");
    for round in 0_u64..8 {
        for i in 0_u64..20 {
            tree.insert(
                format!("key{i:04}").as_bytes(),
                round.to_le_bytes(),
                seqno.next(),
            );
        }
        tree.rotate_memtable();
        let lock = tree.get_flush_lock();
        tree.flush(&lock, 0).expect("flush");
    }
    let at = seqno.get();
    (tree, at)
}

/// Once the engine stops starting compactions, a worker busy with one
/// finishes it and takes no request still queued into work. The first
/// compaction is held at its end (its metric) while the stop is asked; the
/// second tree's merge, queued behind it, must not run.
#[test]
fn a_stop_lets_the_running_compaction_end_and_starts_no_queued_one() {
    use metrics::{CounterFn, HistogramFn, Key, KeyName, Metadata, Recorder, SharedString, Unit};
    use std::sync::Mutex;
    use std::sync::mpsc;

    /// Holds the worker at its first counted compaction until released.
    struct Hold {
        reached: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    struct Handle(Arc<Hold>);
    impl CounterFn for Handle {
        fn increment(&self, _: u64) {
            if let Some(reached) = self.0.reached.lock().expect("reached").take() {
                reached.send(()).expect("reached");
                self.0
                    .release
                    .lock()
                    .expect("release")
                    .recv()
                    .expect("release");
            }
        }
        fn absolute(&self, _: u64) {}
    }
    impl HistogramFn for Handle {
        fn record(&self, _: f64) {}
    }
    struct Holding(Arc<Hold>);
    impl Recorder for Holding {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> metrics::Counter {
            metrics::Counter::from_arc(Arc::new(Handle(Arc::clone(&self.0))))
        }
        fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> metrics::Gauge {
            metrics::Gauge::noop()
        }
        fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> metrics::Histogram {
            metrics::Histogram::from_arc(Arc::new(Handle(Arc::clone(&self.0))))
        }
    }

    let dir = tempfile::TempDir::new().expect("tempdir");
    let (first, first_at) = tree_with_due_merge(dir.path(), "first");
    let (second, second_at) = tree_with_due_merge(dir.path(), "second");
    let second_runs = second.l0_run_count();
    let request = |tree: &lsm_tree::AnyTree, at: u64| CompactionRequest {
        tree: TreeRef::Partition(tree.downgrade()),
        source: CompactionSource::Partition(crate::engine::scope::TreeId::namespace(
            crate::engine::scope::NamespaceId::from_raw(1),
            Partition::Node,
        )),
        strategy: CompactionStrategyKind::Leveled.for_tree(),
        priority: CompactionPriority::Urgent,
        gc_watermark: at,
        queued: Arc::default(),
    };
    let (sender, receiver) = flume::unbounded();
    sender.send(request(&first, first_at)).expect("queue");
    sender.send(request(&second, second_at)).expect("queue");
    drop(sender);

    let (reached_tx, reached) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let hold = Arc::new(Hold {
        reached: Mutex::new(Some(reached_tx)),
        release: Mutex::new(release_rx),
    });
    let stopping = Arc::new(AtomicBool::new(false));
    let worker = {
        let (hold, stopping) = (Arc::clone(&hold), Arc::clone(&stopping));
        std::thread::spawn(move || {
            metrics::with_local_recorder(&Holding(hold), || {
                compaction_worker_loop(receiver, &Wake::default(), &stopping);
            });
        })
    };

    reached
        .recv_timeout(Duration::from_secs(30))
        .expect("the first compaction ran to its end");
    stopping.store(true, Ordering::Release);
    release.send(()).expect("release");
    worker.join().expect("worker");

    assert!(first.l0_run_count() < 8, "the running compaction finished");
    assert_eq!(
        second.l0_run_count(),
        second_runs,
        "a compaction queued before the stop was started after it"
    );
}

#[test]
fn compaction_priority_ordering() {
    // Urgent < High < Normal < Low (lower value = higher priority via Ord).
    assert!(CompactionPriority::Urgent < CompactionPriority::High);
    assert!(CompactionPriority::High < CompactionPriority::Normal);
    assert!(CompactionPriority::Normal < CompactionPriority::Low);
}

#[test]
fn compaction_scheduler_no_panic_with_l0_data() {
    let (trees, tree, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());

    // Write + flush to produce an L0 SST file.
    for i in 0_u64..20 {
        tree.insert(
            format!("key{i:04}").as_bytes(),
            format!("value{i}").as_bytes(),
            seqno.next(),
        );
    }
    tree.rotate_memtable();
    let lock = tree.get_flush_lock();
    let _ = tree.flush(&lock, 0);

    let sched = CompactionScheduler::start(
        trees,
        GcWatermarks::uniform(&gc_watermark),
        1,
        8,
        64 * 1024 * 1024 * 1024,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Arc::new(Wake::default()),
        CompactionStrategyKind::Leveled,
        None,
        no_copies(),
    )
    .expect("start CompactionScheduler");

    std::thread::sleep(Duration::from_millis(300));
    drop(sched); // must not panic or deadlock
}

/// Under the planned strategy the scheduler compacts too. A planned tree
/// keeps small runs in its top level until a unit's worth has gathered, so a
/// stream of tiny flushes is sent down by the L0 table count instead: past
/// 500 tables, the guard it shares with the leveled strategy.
#[test]
fn the_planned_strategy_compacts_a_tree() {
    let (trees, tree, _dir) = make_test_trees();
    let seqno = lsm_tree::SequenceNumberCounter::default();
    for round in 0_u64..510 {
        tree.insert(b"key", round.to_le_bytes(), seqno.next());
        tree.rotate_memtable();
        let lock = tree.get_flush_lock();
        tree.flush(&lock, 0).expect("flush");
    }
    let runs = tree.l0_run_count();
    let gc_watermark = Arc::new(AtomicU64::new(0));
    let sched = CompactionScheduler::start(
        trees,
        GcWatermarks::uniform(&gc_watermark),
        1,
        8,
        64 * 1024 * 1024 * 1024,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Arc::new(Wake::default()),
        CompactionStrategyKind::Planned,
        None,
        no_copies(),
    )
    .expect("start CompactionScheduler");

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while tree.l0_run_count() >= runs {
        assert!(
            std::time::Instant::now() < deadline,
            "{runs} overlapping L0 runs were never compacted"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(sched);
}

/// The monitor judges each table on its own and latches its verdict where
/// that table's writes read it, not into the partitions' verdict, and the
/// tables reach the metrics as one series under `partition="tables"` (the
/// worst tier) whatever their number, with no label per table.
#[test]
fn the_monitor_judges_each_table_into_its_own_verdict_and_one_series() {
    use metrics::{GaugeFn, Key, KeyName, Metadata, Recorder, SharedString, Unit};
    use std::sync::Mutex;

    /// Each gauge's labels and last value, by name.
    type Gauges = Mutex<Vec<(String, Vec<(String, String)>, f64)>>;
    struct Handle(Key, Arc<Gauges>);
    impl GaugeFn for Handle {
        fn increment(&self, _: f64) {}
        fn decrement(&self, _: f64) {}
        fn set(&self, value: f64) {
            let labels = self
                .0
                .labels()
                .map(|l| (l.key().to_owned(), l.value().to_owned()))
                .collect();
            self.1
                .lock()
                .expect("gauges")
                .push((self.0.name().to_owned(), labels, value));
        }
    }
    struct Capture(Arc<Gauges>);
    impl Recorder for Capture {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> metrics::Counter {
            metrics::Counter::noop()
        }
        fn register_gauge(&self, key: &Key, _: &Metadata<'_>) -> metrics::Gauge {
            metrics::Gauge::from_arc(Arc::new(Handle(key.clone(), Arc::clone(&self.0))))
        }
        fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> metrics::Histogram {
            metrics::Histogram::noop()
        }
    }

    let (trees, _tree, dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let table_metrics = crate::engine::owned_metrics::TableMetrics::default();
    let table = |name: &str, runs: u64, alive: bool| {
        let tree = lsm_tree::Config::new_with_generators(
            dir.path().join(name),
            Arc::clone(&seqno),
            Arc::clone(&seqno),
        )
        .open()
        .expect("open table tree");
        if let lsm_tree::AnyTree::Standard(t) = &tree {
            t.update_runtime_config(|cfg| {
                cfg.backpressure = lsm_tree::BackpressureThresholds {
                    l0_stop: Some(2),
                    ..lsm_tree::BackpressureThresholds::OFF
                };
            })
            .expect("thresholds");
        }
        // Overlapping runs: each rewrites the same key.
        for round in 0..runs {
            tree.insert(b"key", round.to_le_bytes(), seqno.next());
            tree.rotate_memtable();
            let lock = tree.get_flush_lock();
            tree.flush(&lock, 0).expect("flush");
        }
        let listed = TableTree::listed(
            crate::engine::scope::NamespaceId::from_raw(1),
            name,
            &tree,
            Arc::new(std::sync::atomic::AtomicU8::new(0)),
            table_metrics.of_namespace(crate::engine::scope::NamespaceId::from_raw(1)),
        );
        // The registry's own handle; a dropped table's is closed.
        let held = if alive {
            Some(tree)
        } else {
            let _closing = tree.close();
            None
        };
        (listed, held)
    };
    // `dropped` was listed before its drop closed it.
    let (tables, _held): (Vec<TableTree>, Vec<_>) = [
        table("behind", 3, true),
        table("idle", 0, true),
        table("dropped", 3, false),
    ]
    .into_iter()
    .unzip();
    let (behind, idle) = (
        Arc::clone(&tables[0].pressure),
        Arc::clone(&tables[1].pressure),
    );

    let gauges = Arc::new(Gauges::default());
    let (sender, _receiver) = flume::bounded(64);
    let shutdown = Arc::new(AtomicBool::new(false));
    let write_pressure = Arc::new(std::sync::atomic::AtomicU8::new(0));
    let wake = Arc::new(Wake::default());
    let monitor = {
        let recorder = Capture(Arc::clone(&gauges));
        let cfg = MonitorConfig {
            sender,
            gc_watermarks: GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
            l0_urgent_threshold: 8,
            debt_urgent_bytes: 64 * 1024 * 1024 * 1024,
            write_pressure: Arc::clone(&write_pressure),
            shutdown: Arc::clone(&shutdown),
            strategy: CompactionStrategyKind::Leveled,
            tables: Some(Box::new(move || tables.clone())),
            copies: no_copies(),
        };
        let wake = Arc::clone(&wake);
        std::thread::spawn(move || {
            metrics::with_local_recorder(&recorder, || compaction_monitor_loop(&trees, cfg, &wake));
        })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while behind.load(Ordering::Relaxed) != 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "the table was never judged"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    shutdown.store(true, Ordering::Relaxed);
    wake.notify();
    monitor.join().expect("monitor");

    assert_eq!(
        idle.load(Ordering::Relaxed),
        0,
        "a table is judged on its own tree"
    );
    assert_eq!(
        write_pressure.load(Ordering::Relaxed),
        0,
        "a table's verdict is not the partitions'"
    );
    let gauges = gauges.lock().expect("gauges");
    let last = |name: &str, partition: &str| {
        gauges
            .iter()
            .rev()
            .find(|(n, labels, _)| {
                n == name
                    && labels
                        .iter()
                        .any(|(k, v)| k == "partition" && v == partition)
            })
            .map(|(_, _, value)| *value)
    };
    assert_eq!(
        last("coordinode_storage_backpressure_tier", "tables"),
        Some(2.0)
    );
    assert!(last("coordinode_storage_compaction_debt_bytes", "tables").is_some());
    assert_eq!(
        last("coordinode_storage_backpressure_tier", "node"),
        Some(0.0)
    );
    assert!(
        gauges
            .iter()
            .all(|(_, labels, _)| labels.iter().all(|(k, _)| k == "partition")),
        "the facade series carry no label per table: {gauges:?}"
    );
    // Each live table has its own series; a dropped one has none.
    let mut rendered = String::new();
    table_metrics.render(&mut rendered);
    assert!(
        rendered.contains(
            "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"behind\"} 2\n"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"idle\"} 0\n"
        ),
        "{rendered}"
    );
    assert!(!rendered.contains("dropped"), "{rendered}");
}

/// A request the monitor cannot queue at once is not lost. The queue is full
/// of earlier requests for a partition with nothing to do when a pass finds a
/// table far past its urgent threshold; the workers then take those requests,
/// find nothing and wake no one. The table must still reach a worker: before,
/// its request was dropped and nothing ever asked for it again, so its L0
/// stayed tall for good.
#[test]
fn a_pass_finding_the_queue_full_still_hands_the_table_over() {
    let (trees, partition, dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let table = lsm_tree::Config::new_with_generators(
        dir.path().join("trades"),
        Arc::clone(&seqno),
        Arc::clone(&seqno),
    )
    .open()
    .expect("open table tree");
    // Overlapping runs past the urgent threshold of 8.
    for round in 0_u64..12 {
        table.insert(b"key", round.to_le_bytes(), seqno.next());
        table.rotate_memtable();
        let lock = table.get_flush_lock();
        table.flush(&lock, 0).expect("flush");
    }
    let listed = TableTree::listed(
        crate::engine::scope::NamespaceId::from_raw(1),
        "trades",
        &table,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Arc::default(),
    );
    // The monitor lists the tables at the start of each pass.
    let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // As many earlier requests as the queue takes, at most 64.
    let (sender, receiver) = request_queue();
    let stale = || CompactionRequest {
        tree: TreeRef::Partition(partition.downgrade()),
        source: CompactionSource::Partition(crate::engine::scope::TreeId::namespace(
            crate::engine::scope::NamespaceId::from_raw(1),
            Partition::Node,
        )),
        strategy: CompactionStrategyKind::Leveled.for_tree(),
        priority: CompactionPriority::Normal,
        gc_watermark: 0,
        queued: Arc::default(),
    };
    let mut earlier = 0;
    while earlier < 64 && sender.try_send(stale()).is_ok() {
        earlier += 1;
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let wake = Arc::new(Wake::default());
    let monitor = {
        let cfg = MonitorConfig {
            sender,
            gc_watermarks: GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
            l0_urgent_threshold: 8,
            debt_urgent_bytes: 64 * 1024 * 1024 * 1024,
            write_pressure: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            shutdown: Arc::clone(&shutdown),
            strategy: CompactionStrategyKind::Leveled,
            tables: Some(Box::new({
                let passes = Arc::clone(&passes);
                move || {
                    passes.fetch_add(1, Ordering::SeqCst);
                    vec![listed.clone()]
                }
            })),
            copies: no_copies(),
        };
        let wake = Arc::clone(&wake);
        std::thread::spawn(move || compaction_monitor_loop(&trees, cfg, &wake))
    };

    // Once the first pass has begun, stop the monitor after it: it queues
    // what it can while the queue is still full, and no pass follows.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while passes.load(Ordering::SeqCst) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the monitor never made a pass"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    shutdown.store(true, Ordering::Relaxed);
    wake.notify();
    monitor.join().expect("monitor");

    // The workers' side: every request they take for the partition finds
    // nothing to do, which wakes no one; what the queue holds is all that
    // will ever reach them.
    let handed_over = receiver
        .drain()
        .any(|request| matches!(request.source, CompactionSource::Table));
    assert!(
        handed_over,
        "the table past its urgent threshold never reached a worker"
    );
}

/// The queue holds at most one request per tree: passes made while the
/// workers take nothing (one per flush under a write burst) queue no tree a
/// second time, so the unbounded queue stays as short as the tree list. Once
/// a worker takes a tree's request, the next pass queues the tree again.
#[test]
fn passes_while_the_workers_are_busy_queue_each_tree_once() {
    let (trees, _partition, _dir) = make_test_trees();
    let (sender, receiver) = request_queue();
    let shutdown = Arc::new(AtomicBool::new(false));
    let wake = Arc::new(Wake::default());
    let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let monitor = {
        let cfg = MonitorConfig {
            sender,
            gc_watermarks: GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
            l0_urgent_threshold: 8,
            debt_urgent_bytes: 64 * 1024 * 1024 * 1024,
            write_pressure: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            shutdown: Arc::clone(&shutdown),
            strategy: CompactionStrategyKind::Leveled,
            tables: Some(Box::new({
                let passes = Arc::clone(&passes);
                move || {
                    passes.fetch_add(1, Ordering::SeqCst);
                    Vec::new()
                }
            })),
            copies: no_copies(),
        };
        let wake = Arc::clone(&wake);
        std::thread::spawn(move || compaction_monitor_loop(&trees, cfg, &wake))
    };
    let reached = |count: usize| {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while passes.load(Ordering::SeqCst) < count {
            assert!(
                std::time::Instant::now() < deadline,
                "the monitor never made pass {count}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    // Pass n + 1 begins only after pass n queued what it would.
    for pass in 1..=5 {
        reached(pass);
        wake.notify();
    }
    reached(6);
    assert_eq!(receiver.len(), 1, "the one partition tree queued twice");

    // A worker takes the request: the pass the one notify after that brings
    // queues the tree again. Which pass, the test does not count: an unpark
    // left over from a notify that came during a pass lets the monitor make
    // one more pass of its own. A lost wakeup leaves the queue empty, and the
    // wait below fails at its limit.
    let taken = receiver.try_recv().expect("the queued request");
    taken.queued.store(false, Ordering::Release);
    wake.notify();
    let again = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("the taken tree was not queued again");
    assert!(
        Arc::ptr_eq(&again.queued, &taken.queued),
        "the request queued again is the same tree's"
    );
    shutdown.store(true, Ordering::Relaxed);
    wake.notify();
    monitor.join().expect("monitor");
    assert!(receiver.is_empty(), "the tree was queued twice");
}

#[test]
fn compaction_scheduler_multiple_workers_no_panic() {
    let (trees, _tree, _dir) = make_test_trees();
    let gc_watermark = Arc::new(AtomicU64::new(0));

    let sched = CompactionScheduler::start(
        trees,
        GcWatermarks::uniform(&gc_watermark),
        4, // 4 workers
        8,
        64 * 1024 * 1024 * 1024,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Arc::new(Wake::default()),
        CompactionStrategyKind::Leveled,
        None,
        no_copies(),
    )
    .expect("start CompactionScheduler");

    std::thread::sleep(Duration::from_millis(150));
    drop(sched);
}

/// Two live tables of one name in two namespaces are each judged on their
/// own tree and each asked to compact. The monitor kept a table by its name,
/// so the one listed second replaced the first at every pass, and the first
/// was never judged nor compacted.
#[test]
fn tables_of_one_name_are_each_judged_and_compacted() {
    use crate::engine::scope::NamespaceId;
    use std::sync::atomic::AtomicU8;
    let (trees, _partition, dir) = make_test_trees();
    let seqno: lsm_tree::SharedSequenceNumberGenerator =
        Arc::new(lsm_tree::SequenceNumberCounter::default());
    let metrics = crate::engine::owned_metrics::TableMetrics::default();
    // `runs` overlapping runs against a stop threshold of two.
    let table = |name: &str, runs: u64| {
        let tree = lsm_tree::Config::new_with_generators(
            dir.path().join(name),
            Arc::clone(&seqno),
            Arc::clone(&seqno),
        )
        .open()
        .expect("open table tree");
        if let lsm_tree::AnyTree::Standard(t) = &tree {
            t.update_runtime_config(|cfg| {
                cfg.backpressure = lsm_tree::BackpressureThresholds {
                    l0_stop: Some(2),
                    ..lsm_tree::BackpressureThresholds::OFF
                };
            })
            .expect("thresholds");
        }
        for round in 0..runs {
            tree.insert(b"key", round.to_le_bytes(), seqno.next());
            tree.rotate_memtable();
            let lock = tree.get_flush_lock();
            tree.flush(&lock, 0).expect("flush");
        }
        tree
    };
    // A past its stop threshold, B below it: their verdicts differ.
    let (a, b) = (table("a-trades", 3), table("b-trades", 1));
    // Not judged yet: no verdict a judge latches.
    let (a_pressure, b_pressure) = (
        Arc::new(AtomicU8::new(u8::MAX)),
        Arc::new(AtomicU8::new(u8::MAX)),
    );
    let listed = vec![
        TableTree::listed(
            NamespaceId::from_raw(1),
            "trades",
            &a,
            Arc::clone(&a_pressure),
            metrics.of_namespace(NamespaceId::from_raw(1)),
        ),
        TableTree::listed(
            NamespaceId::from_raw(2),
            "trades",
            &b,
            Arc::clone(&b_pressure),
            metrics.of_namespace(NamespaceId::from_raw(2)),
        ),
    ];

    let (sender, receiver) = flume::bounded(64);
    let shutdown = Arc::new(AtomicBool::new(false));
    let wake = Arc::new(Wake::default());
    let monitor = {
        let cfg = MonitorConfig {
            sender,
            gc_watermarks: GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
            l0_urgent_threshold: 8,
            debt_urgent_bytes: 64 * 1024 * 1024 * 1024,
            write_pressure: Arc::new(AtomicU8::new(0)),
            shutdown: Arc::clone(&shutdown),
            strategy: CompactionStrategyKind::Leveled,
            tables: Some(Box::new(move || listed.clone())),
            copies: no_copies(),
        };
        let wake = Arc::clone(&wake);
        std::thread::spawn(move || compaction_monitor_loop(&trees, cfg, &wake))
    };
    let judged = || {
        a_pressure.load(Ordering::Relaxed) != u8::MAX
            && b_pressure.load(Ordering::Relaxed) != u8::MAX
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !judged() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    // The monitor stops before any assert.
    shutdown.store(true, Ordering::Relaxed);
    wake.notify();
    monitor.join().expect("monitor");

    assert_eq!(
        (
            a_pressure.load(Ordering::Relaxed),
            b_pressure.load(Ordering::Relaxed)
        ),
        (2, 0),
        "each table of the name judged on its own tree"
    );
    // Each table's tree asked to compact; the partition's request is apart.
    let tables = [a.id(), b.id()];
    let asked: std::collections::BTreeSet<_> = receiver
        .drain()
        .filter_map(|request| request.tree.with_live(|tree| tree.id()))
        .filter(|id| tables.contains(id))
        .collect();
    assert_eq!(
        asked,
        std::collections::BTreeSet::from(tables),
        "each table of the name asked to compact"
    );
    // Each table's own verdict in its own series.
    let mut rendered = String::new();
    metrics.render(&mut rendered);
    for line in [
        "coordinode_storage_table_backpressure_tier{namespace=\"1\",table=\"trades\"} 2\n",
        "coordinode_storage_table_backpressure_tier{namespace=\"2\",table=\"trades\"} 0\n",
        "coordinode_storage_table_compaction_debt_bytes{namespace=\"1\",table=\"trades\"} ",
        "coordinode_storage_table_compaction_debt_bytes{namespace=\"2\",table=\"trades\"} ",
    ] {
        assert!(rendered.contains(line), "{line:?} in {rendered}");
    }
}
