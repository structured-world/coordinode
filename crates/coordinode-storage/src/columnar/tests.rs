use super::*;
use lsm_tree::Config;
use lsm_tree::SharedSequenceNumberGenerator;
use lsm_tree::fs::SyncMode;
use lsm_tree::table::columnar::column_batch_into_entries;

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

/// A batch of two rows, the second one's value too long to be kept inline.
fn two_row_batch() -> ColumnBatch {
    let entries = [
        InternalValue::from_components(b"k1".to_vec(), b"v1".to_vec(), 0, ValueType::Value),
        InternalValue::from_components(b"k2".to_vec(), vec![7u8; 4096], 0, ValueType::Value),
    ];
    entries_to_column_batch(&entries).unwrap()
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

/// The rows taken out of a batch as a table's are written are those it was
/// made of, a long value lent from the batch's own column, and the room asked
/// for them is exactly the columns and the list of the rows.
#[test]
fn the_rows_of_a_batch_are_views_into_it() {
    let batch = two_row_batch();
    let columns: usize = batch.columns.iter().map(|c| c.data.len()).sum();
    let values = batch.columns[3].data.clone();
    let room = batch_room(&batch);

    let mut rebuilt = 0;
    let rows = column_batch_into_entries(batch, &mut rebuilt).unwrap();
    assert_eq!(rebuilt, 0);

    let read: Vec<(&[u8], &[u8])> = rows
        .iter()
        .map(|row| (&*row.key.user_key, &*row.value))
        .collect();
    assert_eq!(read, [(&b"k1"[..], &b"v1"[..]), (b"k2", &[7u8; 4096])]);
    assert!(
        values.as_ptr_range().contains(&rows[1].value.as_ptr()),
        "the long value was copied out of its column"
    );
    let list = rows.capacity() * size_of::<InternalValue>();
    assert_eq!(room, (columns + list) as u64);
}

/// The engine also takes batches whose values it has to rebuild for a reader,
/// nullable or split into columns: the room asked for one covers the rebuilt
/// values, and as much again to put one together, beside the columns they are
/// rebuilt from.
#[test]
fn the_room_for_a_batch_covers_the_values_rebuilt_from_it() {
    let mut nullable = two_row_batch();
    nullable.columns[3].validity = Some(vec![0b11]);
    let mut split = two_row_batch();
    let mut second = split.columns[3].clone();
    second.column_id += 1;
    split.columns.push(second);
    let mut split_nullable = split.clone();
    split_nullable.columns[4].validity = Some(vec![0b10]);
    for (batch, what) in [
        (nullable, "nullable"),
        (split, "split"),
        (split_nullable, "split, nullable"),
    ] {
        let columns: usize = batch.columns.iter().map(|c| c.data.len()).sum();
        let room = batch_room(&batch);
        let mut rebuilt = 0;
        let rows = column_batch_into_entries(batch, &mut rebuilt).unwrap();
        assert_eq!(rows.len(), 2, "{what}");
        assert!(rebuilt > 4096, "{what}: {rebuilt} bytes rebuilt");
        let list = rows.capacity() * size_of::<InternalValue>();
        assert!(
            (columns + list + 2 * rebuilt) as u64 <= room,
            "{what}: {columns} + {list} + 2 * {rebuilt} bytes in the room of {room}"
        );
    }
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

/// A replacement carries its position and its record with the rows, an empty
/// table's included, and takes the earlier rows away. The floor it left goes
/// into the record later: once, whoever completes it, and never the floor a
/// repair left, which is another one.
/// Bug prevented: a process stopped between the rows and a separate write of
/// both left a table that looked like it held only what its log covered.
#[test]
fn a_replacement_carries_its_position_and_its_record() {
    use lsm_tree::AbstractTree as _;
    let row = |key: &[u8], value: &[u8]| (key.to_vec(), value.to_vec());
    for (rows, repaired) in [
        (vec![row(b"k2", b"new")], false),
        (Vec::new(), false),
        (Vec::new(), true),
    ] {
        let (_dir, tree) = open_columnar_tree();
        write_columnar_rows(
            &tree,
            &[ColumnarRow {
                key: b"k1",
                value: b"old",
            }],
        )
        .unwrap();
        coverage::complete_replaced(&tree, repaired).unwrap();
        assert_eq!(coverage::replaced_floor(&tree).unwrap(), None, "no record");

        replace_columnar_rows(&tree, &rows, Some((9, b"id-of-8"))).unwrap();
        assert_eq!(
            coverage::read_base(&tree, Domain::Raft).unwrap(),
            Some((9, b"id-of-8".to_vec()))
        );
        assert!(
            matches!(
                coverage::replaced_floor(&tree),
                Err(StorageError::Serialization(_))
            ),
            "the floor is not told before it is known"
        );
        let value = tree.get(b"k1", lsm_tree::SeqNo::MAX).unwrap();
        assert!(value.is_none(), "the earlier rows are gone");
        for (key, value) in &rows {
            let held = tree.get(key, lsm_tree::SeqNo::MAX).unwrap();
            assert_eq!(held.as_deref(), Some(value.as_slice()));
        }

        coverage::complete_replaced(&tree, repaired).unwrap();
        let floor = if repaired { 0 } else { tree.retention_floor() };
        assert_eq!(coverage::replaced_floor(&tree).unwrap(), Some(floor));
        coverage::complete_replaced(&tree, !repaired).unwrap();
        assert_eq!(
            coverage::replaced_floor(&tree).unwrap(),
            Some(floor),
            "a complete record is left as it is"
        );
    }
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

/// Create `table` for a transaction, `declared` telling whether the catalog
/// declares it, stamped `stamp`.
fn create_for(
    reg: &ColumnarTableRegistry,
    table: &str,
    declared: bool,
    stamp: u64,
) -> StorageResult<u64> {
    let declared = || Ok(LabelId::new(1).filter(|_| declared));
    reg.create_undecided(table, None, declared, || stamp, |_| Ok(()))
}

/// One creation finds what an unfinished drop left and gives the lock back to
/// remove it; another creation of the name comes in that moment. One of them
/// gets the name, and its tree, undecided or not, with the row in it, is not
/// removed by the other.
/// Bug prevented: the first decided to clear the name, let go of the lock,
/// and then dropped whatever stood under the name, the second's tree
/// included.
#[test]
fn a_leftover_is_never_removed_from_under_a_later_creation() {
    use lsm_tree::AbstractTree as _;
    use lsm_tree::fs::{Fault, FaultInjector, FaultOp, FaultRule};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().unwrap();
    let injector = Arc::new(FaultInjector::new());
    let fs: Arc<dyn Fs> = Arc::new(lsm_tree::fs::FaultFs::with_injector(
        lsm_tree::fs::StdFs,
        Arc::clone(&injector),
    ));
    let reg = Arc::new(
        ColumnarTableRegistry::open(
            Arc::clone(&fs),
            settings(vec![dir.path().to_path_buf()], fs, SyncMode::Normal),
        )
        .unwrap()
        .0,
    );
    reg.create_or_open("t").unwrap();
    injector.arm(
        FaultRule::new(
            FaultOp::RemoveDirAll,
            Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied),
        )
        .once(),
    );
    assert!(reg.drop_table("t").is_err(), "the armed removal fails");

    /// Create `t` stamped `stamp` and write the stamp as its row.
    fn create(reg: &ColumnarTableRegistry, stamp: u64) -> StorageResult<u64> {
        create_for(reg, "t", false, stamp)?;
        let value = stamp.to_be_bytes();
        let row = ColumnarRow {
            key: b"k",
            value: &value,
        };
        write_columnar_rows(&reg.get("t").unwrap(), &[row]).unwrap();
        Ok(stamp)
    }

    let (answer, answered) = mpsc::channel();
    let second = Arc::clone(&reg);
    *reg.before_leftover_removal.lock().unwrap() = Some(Box::new(move || {
        let (done, finished) = mpsc::channel();
        let creating = Arc::clone(&second);
        std::thread::spawn(move || {
            answer.send(create(&creating, 2)).unwrap();
            done.send(()).unwrap();
        });
        // It either finishes here or waits for the removal under way.
        let deadline = Instant::now() + Duration::from_secs(10);
        while finished.try_recv().is_err() && second.retirement_state("t").1 == 0 {
            assert!(Instant::now() < deadline, "the second creation is stuck");
            std::thread::yield_now();
        }
    }));
    let first = create(&reg, 1);
    let second = answered.recv_timeout(Duration::from_secs(10)).unwrap();

    let winner = match (first, second) {
        (Ok(stamp), Err(StorageError::Conflict)) | (Err(StorageError::Conflict), Ok(stamp)) => {
            stamp
        }
        other => panic!("one creation gets the name: {other:?}"),
    };
    assert_eq!(reg.stamp("t"), Some(winner));
    let row = reg.get("t").unwrap().get(b"k", u64::MAX).unwrap();
    assert_eq!(row.as_deref(), Some(&winner.to_be_bytes()[..]));
}

/// A table's replacement stands beside it under an id of its own, and which
/// of the two the name means follows the identity the catalog gives it. A
/// transaction that set out to replace the old table is refused from the
/// moment the replacement is declared, while the old tree still stands, and
/// the replacement keeps its rows whatever becomes of that transaction. What
/// a crash left of either tree is found once the identity in force is known.
/// Bug prevented: with the replacement decided and the old tree not removed
/// yet, a stale replacer took the tree in force for a leftover and removed it.
#[test]
fn a_replacement_stands_beside_the_table_it_replaces() {
    use lsm_tree::AbstractTree as _;

    let label = |raw: u32| LabelId::new(raw);
    let (old, winner) = (label(5).unwrap(), label(9).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    let first = tree_id("t", old);
    create_for(&reg, &first, false, 1).unwrap();
    reg.decide(&first, 1);
    let new = tree_id("t", winner);
    assert_eq!(table_of_tree(&new), "t");
    let replace = |tree: &str, declared: LabelId, stamp: u64| {
        reg.create_undecided(
            tree,
            Some((first.as_str(), old)),
            || Ok(Some(declared)),
            || stamp,
            |_| Ok(()),
        )
    };
    replace(&new, old, 2).unwrap();
    let row = ColumnarRow {
        key: b"k",
        value: b"winner",
    };
    write_columnar_rows(&reg.get(&new).unwrap(), &[row]).unwrap();

    // A third transaction replaces neither while the second is undecided.
    let third = tree_id("t", label(10).unwrap());
    assert!(matches!(
        replace(&third, old, 3),
        Err(StorageError::Conflict)
    ));
    // In no order of their own.
    let left = |reg: &ColumnarTableRegistry, declared| {
        let mut left = reg.left_over(|_| Ok(declared)).unwrap();
        left.sort();
        left
    };
    assert_eq!(left(&reg, Declared::Table(winner)), [(first.clone(), 1)]);
    assert_eq!(left(&reg, Declared::NoTable), [(first.clone(), 1)]);
    assert!(
        left(&reg, Declared::Table(old)).is_empty(),
        "a tree a transaction holds is its own"
    );

    // The second is declared, and its removal of the old tree is still to
    // come: the third, which dropped the old table in its own view, comes in
    // between and then ends.
    reg.decide(&new, 2);
    assert!(reg.get(&first).is_some());
    assert!(matches!(
        replace(&third, winner, 4),
        Err(StorageError::Conflict)
    ));
    reg.drop_stamped(&third, 4).unwrap();
    let kept = reg.get(&new).expect("the tree in force stands");
    let kept_row = kept.get(b"k", u64::MAX).unwrap();
    assert_eq!(kept_row.as_deref(), Some(&b"winner"[..]));
    drop(kept);
    drop(reg);

    let reg = new_registry(dir.path());
    assert_eq!(left(&reg, Declared::Table(old)), [(new.clone(), 0)]);
    assert_eq!(
        left(&reg, Declared::NoTable),
        [(first.clone(), 0), (new.clone(), 0)]
    );
    assert!(left(&reg, Declared::Unbound).is_empty());
    reg.drop_table(&first).unwrap();
    assert!(left(&reg, Declared::Table(winner)).is_empty());
}

/// The tree of a table named as another's tree id is never mistaken for it:
/// `t` declared under the identity 9 lives in `t@9`, the table `t@9` under
/// the identity 12 in a tree of its own, and the end of one leaves the other.
#[test]
fn a_table_named_as_a_tree_id_keeps_its_own_tree() {
    let of_t = LabelId::new(9).unwrap();
    let of_named = LabelId::new(12).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    let short = tree_id("t", of_t);
    let named = tree_id("t@9", of_named);
    for id in [&short, &named] {
        create_for(&reg, id, false, 1).unwrap();
        reg.decide(id, 1);
    }
    assert_eq!(short, "t@9");
    assert_eq!(reg.decided("t"), [(short.clone(), 1)]);
    assert_eq!(reg.decided("t@9"), [(named.clone(), 1)]);
    assert!(reg.undeclared_ids().is_empty());
    reg.drop_stamped(&named, 1).unwrap();
    assert!(reg.decided("t@9").is_empty());
    assert!(reg.get(&short).is_some());
}

/// Whatever its name holds, a table's tree id names the table and its
/// declaration, and an id that is a bare name names none.
#[test]
fn a_tree_id_names_its_table_and_its_declaration() {
    let label = LabelId::new(4).unwrap();
    for name in ["t", "t@9", "@9", "t@9@4294967295", "t@", "t@09", "a@b", ""] {
        let id = tree_id(name, label);
        assert_eq!(id, format!("{name}@4"));
        assert_eq!(table_of_tree(&id), name);
        assert_eq!(undeclared_tree_id(&id), None);
    }
    for plain in ["t", "t@", "t@09", "t@0", "t@x", "t@4294967296", "a@b"] {
        assert_eq!(table_of_tree(plain), plain);
        assert_eq!(undeclared_tree_id(plain), Some(plain));
    }
}

/// A table being created is refused to everyone else until it is decided,
/// and then for as long as it is declared; a drop meant for another table of
/// the name, by its stamp, leaves it.
#[test]
fn a_table_being_created_is_kept_from_others() {
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    assert_eq!(create_for(&reg, "t", false, 7).unwrap(), 7);
    assert!(matches!(
        create_for(&reg, "t", false, 8),
        Err(StorageError::Conflict)
    ));
    reg.drop_stamped("t", 8).unwrap();
    assert_eq!(reg.stamp("t"), Some(7));

    reg.decide("t", 7);
    assert!(matches!(
        create_for(&reg, "t", true, 8),
        Err(StorageError::Conflict)
    ));
    reg.drop_stamped("t", 7).unwrap();
    assert_eq!(reg.stamp("t"), None);
}

/// A member of a group makes a table beside what earlier ones of the name
/// left, which stays: its log may bring their entries again. The catalog has
/// the last word on whether the name is free, and one creation at a time is
/// undecided. Bug prevented: a creation removed the tree of a dropped table
/// whose drop was not on disk yet.
#[test]
fn a_table_made_beside_another_leaves_it_and_follows_the_catalog() {
    let label = |raw: u32| LabelId::new(raw).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let reg = new_registry(dir.path());
    let beside = |id: u32, replaces: Option<u32>, declared: Option<u32>, stamp: u64| {
        let old = replaces.map(|old| (tree_id("t", label(old)), label(old)));
        reg.create_beside(
            &tree_id("t", label(id)),
            old.as_ref().map(|(tree, label)| (tree.as_str(), *label)),
            || Ok(declared.map(label)),
            || stamp,
            |_| Ok(()),
        )
    };
    let refused = |made: StorageResult<u64>| matches!(made, Err(StorageError::Conflict));

    assert_eq!(beside(1, None, None, 10).unwrap(), 10);
    assert!(refused(beside(2, None, None, 11)), "the first is undecided");
    reg.decide(&tree_id("t", label(1)), 10);
    assert!(refused(beside(2, None, Some(1), 12)), "the name is taken");

    // Dropped, its tree left where it is.
    assert_eq!(beside(2, None, None, 13).unwrap(), 13);
    reg.decide(&tree_id("t", label(2)), 13);
    assert!(refused(beside(3, Some(1), Some(2), 14)), "1 is replaced");
    assert!(refused(beside(3, Some(9), Some(9), 15)), "9 has no tree");
    assert_eq!(beside(3, Some(2), Some(2), 16).unwrap(), 16);
    let trees = [1, 2, 3].map(|id| tree_id("t", label(id)));
    assert_eq!(reg.table_ids(), trees, "no earlier tree is removed");
}

/// The tree an applied declaration needs is made once: applied again, the
/// declaration finds the tree with its rows, under the stamp it had while
/// undecided and a new one after. What a failed removal left under the id is
/// gone first. Bug prevented: a member replaying its log emptied the table,
/// or gave a new one the rows of a tree whose removal had failed.
#[test]
fn a_provided_table_is_made_once() {
    use lsm_tree::AbstractTree as _;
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
    let provide = |stamp: u64| reg.provide("t@1", || stamp, |_| Ok(())).unwrap();
    let held = || {
        let tree = reg.get("t@1").unwrap();
        tree.get(b"k", u64::MAX).unwrap().is_some()
    };
    assert_eq!(provide(5), 5);
    let row = ColumnarRow {
        key: b"k",
        value: b"v",
    };
    write_columnar_rows(&reg.get("t@1").unwrap(), &[row]).unwrap();
    assert_eq!(provide(6), 5, "still undecided");
    reg.decide("t@1", 5);
    assert_eq!(provide(7), 7);
    assert!(held(), "the rows stay");

    // Undecided, or found under another stamp, it is nobody's to remove.
    reg.remove_left("t@1", 7).unwrap();
    assert!(reg.get("t@1").is_some(), "a declaration is on its way");
    reg.decide("t@1", 7);
    reg.remove_left("t@1", 5).unwrap();
    assert!(reg.get("t@1").is_some(), "found before it was provided");

    injector.arm(
        FaultRule::new(
            FaultOp::RemoveDirAll,
            Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied),
        )
        .once(),
    );
    assert!(
        matches!(reg.remove_left("t@1", 7), Err(StorageError::Engine(_))),
        "the armed removal fails"
    );
    assert_eq!(provide(8), 8);
    assert!(!held(), "the new table has no row");
    reg.decide("t@1", 8);
    reg.remove_left("t@1", 8).unwrap();
    assert!(reg.get("t@1").is_none());
}

/// A tree found under a name no table is declared by, left by a drop cut short
/// after its commit or by a removal that failed, is removed before a new one
/// is made: none of its rows show in the new table.
#[test]
fn a_new_table_starts_without_what_an_old_one_left() {
    use lsm_tree::AbstractTree as _;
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
    for removal_failed in [false, true] {
        let row = ColumnarRow {
            key: b"k1",
            value: b"v1",
        };
        write_columnar_rows(&reg.create_or_open("t").unwrap(), &[row]).unwrap();
        if removal_failed {
            injector.arm(
                FaultRule::new(
                    FaultOp::RemoveDirAll,
                    Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied),
                )
                .once(),
            );
            assert!(reg.drop_table("t").is_err(), "the armed removal fails");
        }
        let stamp = create_for(&reg, "t", false, 9).unwrap();
        let tree = reg.get("t").unwrap();
        assert!(
            tree.get(b"k1", u64::MAX).unwrap().is_none(),
            "removal failed {removal_failed}"
        );
        drop(tree);
        reg.drop_stamped("t", stamp).unwrap();
    }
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
