use super::*;
use lsm_tree::Config;
use lsm_tree::SharedSequenceNumberGenerator;
use lsm_tree::fs::SyncMode;

/// The engine's defaults for the table trees under `roots` (the first the
/// primary) on `fs`, syncing at `sync`.
fn settings(roots: Vec<PathBuf>, fs: Arc<dyn Fs>, sync: SyncMode) -> TableTreeSettings {
    let seqno: SharedSequenceNumberGenerator =
        std::sync::Arc::new(lsm_tree::SequenceNumberCounter::default());
    let primary = roots[0].clone();
    TableTreeSettings {
        namespace: crate::engine::scope::STORE_NAMESPACE,
        config: Box::new(move |table_id| {
            Config::new_with_generators(primary.join(table_id), seqno.clone(), seqno.clone())
                .with_shared_fs(Arc::clone(&fs))
                .sync_mode(sync)
        }),
        roots,
        cache: std::sync::Arc::new(lsm_tree::Cache::with_capacity_bytes(8 * 1024 * 1024)),
        maintenance: std::sync::Arc::new(RateLimiter::new(0)),
        write_buffer: std::sync::Arc::new(lsm_tree::WriteBufferBudget::default()),
        capacity: std::sync::Arc::new(lsm_tree::CapacityPool::default()),
        column_encoding: TableTreeSettings::column_encoding_from(3),
        backpressure: lsm_tree::BackpressureThresholds::default(),
        metrics: Arc::default(),
    }
}

fn open_columnar_tree() -> (tempfile::TempDir, AnyTree) {
    let dir = tempfile::tempdir().unwrap();
    let tree = Config::new(dir.path(), Default::default(), Default::default())
        .open()
        .unwrap();
    enable_columnar(&tree).unwrap();
    (dir, tree)
}

#[test]
fn batch_rows_round_trip_in_memory() {
    let entries = vec![
        InternalValue::from_components(b"k1".to_vec(), b"v1".to_vec(), 0, ValueType::Value),
        InternalValue::from_components(b"k2".to_vec(), b"v2".to_vec(), 0, ValueType::Value),
    ];
    let batch = entries_to_column_batch(&entries).unwrap();
    let rows = columnar_batch_rows(&batch).unwrap();
    assert_eq!(
        rows,
        vec![
            (b"k1".to_vec(), b"v1".to_vec()),
            (b"k2".to_vec(), b"v2".to_vec()),
        ]
    );
}

#[test]
fn write_columnar_rows_succeeds_on_columnar_tree() {
    let (_dir, tree) = open_columnar_tree();
    let rows = vec![
        ColumnarRow {
            key: b"k1",
            value: b"v1",
        },
        ColumnarRow {
            key: b"k2",
            value: b"v2",
        },
    ];
    write_columnar_rows(&tree, &rows).unwrap();
}

fn new_registry(base: &std::path::Path) -> ColumnarTableRegistry {
    let fs: std::sync::Arc<dyn lsm_tree::fs::Fs> = std::sync::Arc::new(lsm_tree::fs::StdFs);
    let (registry, repairs) = ColumnarTableRegistry::open(
        Arc::clone(&fs),
        settings(vec![base.to_path_buf()], fs, SyncMode::Full),
    )
    .unwrap();
    assert!(repairs.is_empty(), "{repairs:?}");
    registry
}

/// The registry of namespace `namespace` under `base`, its tables' series
/// kept in `metrics` beside the other namespaces', as a deployment opens it.
fn registry_of(
    namespace: u64,
    base: &std::path::Path,
    metrics: &crate::engine::owned_metrics::TableMetrics,
) -> ColumnarTableRegistry {
    let fs: Arc<dyn Fs> = Arc::new(lsm_tree::fs::StdFs);
    let mut settings = settings(vec![base.to_path_buf()], Arc::clone(&fs), SyncMode::Full);
    settings.namespace = crate::engine::scope::NamespaceId::from_raw(namespace);
    settings.metrics = metrics.of_namespace(settings.namespace);
    let (registry, repairs) = ColumnarTableRegistry::open(fs, settings).unwrap();
    assert!(repairs.is_empty(), "{repairs:?}");
    registry
}

/// Publish the verdict of `reg`'s `table` once, as the compaction monitor
/// does when it judges it.
fn publish(reg: &ColumnarTableRegistry, table: &str, tier: u8, debt: u64) {
    reg.settings.metrics.set(table, tier, debt);
}

/// Dropping a table of one namespace leaves the series of the table of the
/// same name in another, both families at their last values. Nothing sets
/// the series between the drop and the read, so a drop that took them away
/// is not covered by a later pass of the monitor.
#[test]
fn a_drop_leaves_the_series_of_a_namesake_in_another_namespace() {
    let (a_dir, b_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let metrics = crate::engine::owned_metrics::TableMetrics::default();
    let b = registry_of(2, b_dir.path(), &metrics);
    drop(b.create_or_open("trades").unwrap());
    publish(&b, "trades", 2, 4096);
    let a = registry_of(1, a_dir.path(), &metrics);
    drop(a.create_or_open("trades").unwrap());

    a.drop_table("trades").unwrap();

    let mut out = String::new();
    metrics.render(&mut out);
    // Whatever other labels a series carries.
    let values = |family: &str| -> Vec<String> {
        out.lines()
            .filter(|line| line.starts_with(family) && line.contains("table=\"trades\""))
            .filter_map(|line| line.rsplit(' ').next().map(str::to_owned))
            .collect()
    };
    assert_eq!(
        (
            values("coordinode_storage_table_backpressure_tier{"),
            values("coordinode_storage_table_compaction_debt_bytes{"),
        ),
        (vec!["2".to_owned()], vec!["4096".to_owned()]),
        "b's series after a's drop: {out}"
    );
    assert!(b.get("trades").is_some(), "b's table lives");
}

#[test]
fn registry_create_get_and_list() {
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    assert!(reg.table_ids().is_empty());

    let tree = reg.create_or_open("trades").unwrap();
    write_columnar_rows(
        &tree,
        &[ColumnarRow {
            key: b"pk1",
            value: b"row1",
        }],
    )
    .unwrap();

    // Second call returns the same registered table.
    assert!(reg.get("trades").is_some());
    assert_eq!(reg.table_ids(), vec!["trades".to_string()]);
    // create_or_open is idempotent for an existing table.
    reg.create_or_open("trades").unwrap();
    assert_eq!(reg.table_ids(), vec!["trades".to_string()]);
}

#[test]
fn registry_drop_removes_table() {
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    reg.create_or_open("t").unwrap();
    assert!(reg.get("t").is_some());

    reg.drop_table("t").unwrap();
    assert!(reg.get("t").is_none());
    assert!(reg.table_ids().is_empty());
    assert!(!dir.path().join("t").exists());
    // Dropping an unknown table is a no-op.
    reg.drop_table("missing").unwrap();
}

/// A drop waits for whatever holds the table's tree (running maintenance, a
/// statement) before its directory goes, and work queued for the tree before
/// the drop finds it gone and does nothing: nothing writes into a directory
/// being removed.
#[test]
fn a_drop_waits_for_the_tree_to_close_and_turns_away_queued_work() {
    let dir = tempfile::tempdir().unwrap();
    let reg = Arc::new(new_registry(dir.path()));
    let tree = reg.create_or_open("t").unwrap();
    let queued = reg.trees().pop().expect("the table").tree;
    let (closed_tx, closed) = std::sync::mpsc::channel();
    *reg.after_close.lock().unwrap() = Some(Box::new(move || closed_tx.send(()).unwrap()));

    let dropper = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.drop_table("t"))
    };
    // The drop has closed the tree and now waits for this test's handle,
    // which it cannot get past.
    closed.recv().unwrap();
    assert!(
        !dropper.is_finished(),
        "the drop did not wait for the held tree"
    );
    assert!(dir.path().join("t").exists());
    assert!(
        queued.upgrade().is_none(),
        "work queued before the drop is turned away while the drop waits"
    );
    // Work on the held tree still runs to its end.
    write_columnar_rows(
        &tree,
        &[ColumnarRow {
            key: b"k",
            value: b"v",
        }],
    )
    .unwrap();
    drop(tree);
    dropper.join().unwrap().unwrap();
    assert!(!dir.path().join("t").exists());
    assert!(queued.upgrade().is_none());
}

/// Wait until the registry's retirement state of `name` satisfies `reached`.
fn wait_for_state(
    reg: &ColumnarTableRegistry,
    name: &str,
    what: &str,
    reached: impl Fn(bool, usize) -> bool,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let (running, waiting) = reg.retirement_state(name);
        if reached(running, waiting) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "never reached: {what}"
        );
        std::thread::yield_now();
    }
}

/// A table created again under a name whose drop is still running waits for
/// the drop to finish: the drop's removal of the old table's directory and
/// series, by name, never reaches the new table.
#[test]
fn a_recreate_waits_for_the_drop_of_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let reg = Arc::new(new_registry(dir.path()));
    let held = reg.create_or_open("t").unwrap();
    let table = reg.trees().pop().expect("the table");

    // The drop has published the name as retiring and waits for the tree.
    let dropper = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.drop_table("t"))
    };
    wait_for_state(&reg, "t", "the drop running", |running, _| running);
    // The re-create waits on the drop.
    let creator = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.create_or_open("t").map(|_| ()))
    };
    wait_for_state(&reg, "t", "the re-create waiting", |running, waiting| {
        running && waiting == 1
    });
    assert!(reg.get("t").is_none(), "nothing is served under the name");

    drop(held);
    dropper.join().unwrap().unwrap();
    creator.join().unwrap().unwrap();
    let new = reg.trees().pop().expect("the new table");
    assert!(
        !Arc::ptr_eq(&new.pressure, &table.pressure),
        "the new table is a table of its own"
    );
    assert!(new.tree.upgrade().is_some(), "the new table lives");
    assert!(table.tree.upgrade().is_none(), "the old one is closed");
    assert!(
        dir.path().join("t").exists(),
        "the drop removed the new table's directory"
    );
}

/// Work on a table through `with_live` (a flush, a checkpoint capture) holds
/// the table's drop off its folder until it is done, and work asked for once
/// the drop has taken the table does not run at all.
#[test]
fn work_on_a_live_table_holds_its_drop_and_none_runs_after() {
    let dir = tempfile::tempdir().unwrap();
    let reg = Arc::new(new_registry(dir.path()));
    reg.create_or_open("t").unwrap();

    let (started_tx, started) = std::sync::mpsc::channel();
    let (finish, finish_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || {
            reg.with_live("t", |_tree| {
                started_tx.send(()).unwrap();
                let _released = finish_rx.recv();
            })
        })
    };
    started.recv().unwrap();
    let dropper = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.drop_table("t"))
    };
    wait_for_state(&reg, "t", "the drop running", |running, _| running);
    assert!(
        dir.path().join("t").exists(),
        "the drop removed the folder under running work"
    );
    finish.send(()).unwrap();
    assert_eq!(worker.join().unwrap(), Some(()));
    dropper.join().unwrap().unwrap();
    assert!(!dir.path().join("t").exists());

    assert_eq!(
        reg.with_live("t", |_tree| ()),
        None,
        "no work runs on a dropped table"
    );
}

/// The labels of the registry's `table`'s series.
fn labels_of(reg: &ColumnarTableRegistry, table: &str) -> String {
    format!(
        "{{namespace=\"{}\",table=\"{table}\"}}",
        reg.settings.namespace.as_raw()
    )
}

/// The series `metrics` renders for `reg`'s `table`, as `(tier, debt)` lines.
fn series_of(
    metrics: &crate::engine::owned_metrics::TableMetrics,
    reg: &ColumnarTableRegistry,
    table: &str,
) -> Vec<String> {
    let mut out = String::new();
    metrics.render(&mut out);
    out.lines()
        .filter(|line| line.contains(&labels_of(reg, table)))
        .map(str::to_owned)
        .collect()
}

/// Two drops of one table and a create under its name meet, in the order
/// that matters: the first drop finishes, the create registers the new table
/// and publishes its series, and only then does the second drop, which
/// waited on the first, go on. It drops the same, old table, so it returns
/// and the new table, its directory and its series survive; the old table's
/// series went with the first drop.
#[test]
fn a_second_drop_of_a_table_never_drops_the_one_created_after() {
    let dir = tempfile::tempdir().unwrap();
    let metrics = crate::engine::owned_metrics::TableMetrics::default();
    let reg = Arc::new(registry_of(1, dir.path(), &metrics));
    let held = reg.create_or_open("t").unwrap();
    let old = reg.trees().pop().expect("the table");
    publish(&reg, "t", 2, 100);
    assert_eq!(
        series_of(&metrics, &reg, "t").len(),
        2,
        "the old table's series"
    );

    let first = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.drop_table("t"))
    };
    wait_for_state(&reg, "t", "the first drop running", |running, _| running);
    // The second drop stops, once the first is done, until the test lets it on.
    let (paused_tx, paused) = std::sync::mpsc::channel::<()>();
    let (resume, resume_rx) = std::sync::mpsc::channel::<()>();
    *reg.pause_after_drop_wait.lock().unwrap() = Some(Box::new(move || {
        paused_tx.send(()).unwrap();
        resume_rx.recv().unwrap();
    }));
    let second = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || reg.drop_table("t"))
    };
    wait_for_state(&reg, "t", "the second drop waiting", |_, waiting| {
        waiting == 1
    });

    drop(held);
    first.join().unwrap().unwrap();
    paused.recv().unwrap();
    assert!(
        series_of(&metrics, &reg, "t").is_empty(),
        "the old table's series went with its drop"
    );

    // The new table registers and its monitor publishes its series while the
    // second drop is held after its wait.
    reg.create_or_open("t").unwrap();
    let new = reg.trees().pop().expect("the new table");
    assert!(!Arc::ptr_eq(&new.pressure, &old.pressure));
    publish(&reg, "t", 0, 7);
    resume.send(()).unwrap();
    second.join().unwrap().unwrap();

    assert!(reg.get("t").is_some(), "the new table is still registered");
    assert!(new.tree.upgrade().is_some(), "the new table lives");
    assert!(dir.path().join("t").exists(), "its directory is in place");
    assert_eq!(
        series_of(&metrics, &reg, "t"),
        vec![
            format!(
                "coordinode_storage_table_backpressure_tier{} 0",
                labels_of(&reg, "t")
            ),
            format!(
                "coordinode_storage_table_compaction_debt_bytes{} 7",
                labels_of(&reg, "t")
            ),
        ],
        "its series is in place"
    );
}

/// A drop that fails before its directories are gone leaves the name refused:
/// a create would open what is left of the dropped table. A second drop
/// finishes the removal, and the name is free again.
#[test]
fn a_name_whose_drop_failed_is_refused_until_a_drop_finishes() {
    use lsm_tree::fs::{Fault, FaultInjector, FaultOp, FaultRule};

    let dir = tempfile::tempdir().unwrap();
    let injector = Arc::new(FaultInjector::new());
    let fs: Arc<dyn Fs> = Arc::new(lsm_tree::fs::FaultFs::with_injector(
        lsm_tree::fs::StdFs,
        Arc::clone(&injector),
    ));
    let reg = ColumnarTableRegistry::open(
        Arc::clone(&fs),
        settings(vec![dir.path().to_path_buf()], fs, SyncMode::Normal),
    )
    .unwrap()
    .0;
    reg.create_or_open("t").unwrap();

    injector.arm(
        FaultRule::new(
            FaultOp::RemoveDirAll,
            Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied),
        )
        .once(),
    );
    assert!(reg.drop_table("t").is_err(), "the armed removal fails");
    assert!(reg.get("t").is_none(), "the dropped table is not served");
    assert!(
        reg.create_or_open("t").is_err(),
        "a create over the unfinished drop is refused"
    );

    reg.drop_table("t").unwrap();
    assert!(!dir.path().join("t").exists());
    reg.create_or_open("t").unwrap();
    assert!(reg.get("t").is_some());
}

#[test]
fn registry_recovers_tables_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let reg = new_registry(dir.path());
        reg.create_or_open("orders").unwrap();
        reg.create_or_open("trades").unwrap();
    }
    // A fresh registry over the same base dir re-opens the on-disk tables.
    let reopened = new_registry(dir.path());
    assert_eq!(
        reopened.table_ids(),
        vec!["orders".to_string(), "trades".to_string()]
    );
}

/// A columnar table's tree syncs at the registry's mode, the same as the
/// engine's partition trees, both on first creation and on reopen.
#[test]
fn table_trees_sync_at_the_registry_mode() {
    for mode in [SyncMode::Normal, SyncMode::Full] {
        let dir = tempfile::tempdir().unwrap();
        let injector = std::sync::Arc::new(lsm_tree::fs::FaultInjector::new());
        let open = || {
            let fs: std::sync::Arc<dyn lsm_tree::fs::Fs> =
                std::sync::Arc::new(lsm_tree::fs::FaultFs::with_injector(
                    lsm_tree::fs::StdFs,
                    std::sync::Arc::clone(&injector),
                ));
            ColumnarTableRegistry::open(
                Arc::clone(&fs),
                settings(vec![dir.path().to_path_buf()], fs, mode),
            )
            .unwrap()
            .0
        };

        let tree = open().create_or_open("orders").unwrap();
        let rows = [ColumnarRow {
            key: b"k1",
            value: b"v1",
        }];
        write_columnar_rows(&tree, &rows).unwrap();
        drop(tree);
        let reopened = open().get("orders").expect("reopened table");
        let rows = [ColumnarRow {
            key: b"k2",
            value: b"v2",
        }];
        write_columnar_rows(&reopened, &rows).unwrap();

        let modes = injector.sync_modes_for("orders");
        assert!(!modes.is_empty(), "{mode:?}: nothing was synced");
        assert!(
            modes.iter().all(|m| *m == mode),
            "{mode:?}: table files synced at {modes:?}"
        );
    }
}
