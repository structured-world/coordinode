//! A store of several namespaces whose own journal was purged while some of
//! them held no trees or closed ones: it opens again with everything written
//! to them, and a tree that lost what the purge removed is still refused.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::Journal;
use lsm_tree::fs::{Fault, FaultOp, FaultRule, SyncKind};

use super::{PowerRig, recovery_files};
use crate::engine::config::StorageConfig;
use crate::engine::core::Deployment;
use crate::engine::core::namespace_gates::AFTER_TAKEN;
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};

mod records_rebuild;
mod volatile_endpoints;

const COUNTER: &[u8] = b"counter:rows";

/// What gives the journal's covered entries back.
#[derive(Debug, Clone, Copy)]
enum Purge {
    /// The retention pass.
    Expired,
    /// The reclamation of a footprint near its limit.
    Reclaimed,
}

const PURGES: [Purge; 2] = [Purge::Expired, Purge::Reclaimed];

/// Two entries a segment, each expired as soon as it is written.
fn config_of(rig: &PowerRig) -> StorageConfig {
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    config
}

struct Store {
    deployment: Arc<Deployment>,
    oracle: Arc<TimestampOracle>,
}

impl Store {
    fn try_open(config: &StorageConfig) -> StorageResult<Self> {
        let oracle = Arc::new(TimestampOracle::new());
        let deployment = Deployment::open_embedded(config, Arc::clone(&oracle))?;
        Ok(Self { deployment, oracle })
    }

    fn open(config: &StorageConfig, case: &str) -> Self {
        Self::try_open(config).unwrap_or_else(|e| panic!("{case}: open: {e}"))
    }

    fn create(&self, name: &str) -> NamespaceId {
        self.deployment.create_namespace(name).expect("create")
    }

    /// Commit, durable in the journal, a row named `key` of `namespace` and
    /// one more on its count of rows.
    fn try_write(&self, namespace: NamespaceId, key: &str) -> StorageResult<()> {
        let put = Mutation::Put {
            partition: PartitionId::Node,
            key: key.as_bytes().to_vec(),
            value: b"x".to_vec(),
        };
        let count = Mutation::Merge {
            partition: PartitionId::Counter,
            key: COUNTER.to_vec(),
            operand: crate::engine::merge::encode_counter_delta(1),
        };
        self.deployment.engine(namespace)?.commit_logged(
            &in_namespace(namespace, [put, count]),
            self.oracle.next().as_raw(),
            Journal::Journal,
        )
    }

    fn write(&self, namespace: NamespaceId, keys: &[&str]) {
        for key in keys {
            self.try_write(namespace, key).expect("commit");
        }
    }

    /// The first index the journal still holds, and the one it gives next.
    fn journal(&self) -> (u64, u64) {
        let journal = self.deployment.journal_in_use().expect("a journal");
        let journal = journal.lock().expect("journal lock");
        (journal.first_index(), journal.next_index())
    }

    fn try_purge(&self, purge: Purge) -> StorageResult<()> {
        match purge {
            Purge::Expired => self
                .deployment
                .oplog_purge_expired(4_000_000_000, u64::MAX)
                .map(drop),
            Purge::Reclaimed => self.deployment.reclaim_journal(),
        }
    }

    /// Purge what is covered, keeping every entry from `keep` on.
    fn try_purge_below(&self, purge: Purge, keep: u64) -> StorageResult<()> {
        match purge {
            Purge::Expired => self
                .deployment
                .oplog_purge_expired(4_000_000_000, keep)
                .map(drop),
            Purge::Reclaimed => {
                self.deployment.set_journal_keep_from(keep);
                self.deployment.reclaim_journal()
            }
        }
    }

    /// Write rows of `busy` past every entry so far and purge those entries.
    fn purge_all_so_far(&self, purge: Purge, busy: NamespaceId, round: &str) {
        let (_, reached) = self.journal();
        for i in 0..4 {
            self.write(busy, &[&format!("{round}-{i}")]);
        }
        self.try_purge(purge).expect("purge");
        let (first, _) = self.journal();
        assert!(first >= reached, "{purge:?}: {first} is kept of {reached}");
    }

    /// Run idle passes until `namespace` is closed.
    fn close(&self, namespace: NamespaceId) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while self.deployment.namespace_is_open(namespace) {
            assert!(std::time::Instant::now() < deadline, "never closed");
            self.deployment.close_idle_namespaces().expect("pass");
        }
    }

    /// `namespace` holds the rows `keys`, each counted once.
    fn assert_holds(&self, namespace: NamespaceId, keys: &[&str], case: &str) {
        let engine = self.deployment.engine(namespace).expect("bind");
        for key in keys {
            let row = engine.get(Partition::Node, key.as_bytes()).expect("get");
            assert_eq!(row.as_deref(), Some(b"x".as_slice()), "{case}: {key}");
        }
        let counted = engine.get(Partition::Counter, COUNTER).expect("get");
        let rows = i64::try_from(keys.len()).expect("a few rows");
        let expected = (rows > 0).then(|| rows.to_le_bytes().to_vec());
        assert_eq!(
            counted.map(|count| count.to_vec()),
            expected,
            "{case}: rows counted"
        );
    }
}

fn tree_dir(config: &StorageConfig, namespace: NamespaceId, part: Partition) -> PathBuf {
    config.endpoints[0]
        .path
        .join(TreeId::namespace(namespace, part).dir())
}

/// Removed through the rig's file system: one it did not see removed comes
/// back at the next power cut.
fn lose(config: &StorageConfig, dir: &Path) {
    let fs = config.fs.as_ref().expect("the rig's file system");
    fs.remove_dir_all(dir).expect("lose the tree");
}

pub(super) fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create");
    for entry in std::fs::read_dir(from).expect("list") {
        let entry = entry.expect("entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("kind").is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).expect("copy");
        }
    }
}

/// Two opens refuse the store for `tree` and change nothing of what a
/// recovery would need.
fn assert_refused(config: &StorageConfig, tree: TreeId, case: &str) {
    let before = recovery_files(config);
    for open in 0..2 {
        let refused = Store::try_open(config).err();
        assert!(
            matches!(
                &refused,
                Some(StorageError::CoverageUnprovable { tree: named, .. })
                    if *named == tree.to_string()
            ),
            "{case}, open {open}: {tree} lost entries, got {refused:?}"
        );
        assert!(
            recovery_files(config) == before,
            "{case}, open {open}: the refused store changed"
        );
    }
}

/// A namespace created after the purge took none of what was purged: the
/// store opens with its rows, in a table by then or not, and again after the
/// next purge removed the entry that created it.
#[test]
fn a_namespace_created_behind_a_purged_journal_reopens() {
    for purge in PURGES {
        for flushed in [true, false] {
            let case = format!("{purge:?}, flushed {flushed}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let busy = store.create("busy");
            store.purge_all_so_far(purge, busy, "first");
            let late = store.create("late");
            store.write(late, &["a"]);
            if flushed {
                store.deployment.persist().expect("persist");
            }
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(late, &["a"], &case);
            store.write(late, &["b"]);
            store.purge_all_so_far(purge, busy, "second");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(late, &["a", "b"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// A namespace nothing used while the entry that created it was purged is
/// empty, not lost: the store opens, the namespace takes its first rows, in
/// the run that purged or after a restart, and keeps them.
#[test]
fn an_unused_namespace_outlives_the_entry_that_created_it() {
    for purge in PURGES {
        for restarted in [true, false] {
            let case = format!("{purge:?}, restarted {restarted}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let mut store = Store::open(&config, &case);
            let busy = store.create("busy");
            let unused = store.create("unused");
            store.purge_all_so_far(purge, busy, "first");
            assert!(!store.deployment.namespace_is_open(unused), "{case}");
            if restarted {
                rig.cut(store.deployment);
                store = Store::open(&config, &case);
                store.assert_holds(unused, &[], &case);
            }
            store.write(unused, &["a"]);
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(unused, &["a"], &case);
            store.purge_all_so_far(purge, busy, "second");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(unused, &["a"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// A namespace closed for being idle keeps its rows through a purge of their
/// entries, with trees that hold markers alone or an older base, and so does
/// one opened again, written to and closed over a second purge.
#[test]
fn a_namespace_closed_over_a_journal_purge_reopens() {
    for purge in PURGES {
        for based in [true, false] {
            let case = format!("{purge:?}, based {based}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            store.write(idle, &["a"]);
            if based {
                store.purge_all_so_far(purge, busy, "base");
            }
            store.write(idle, &["b"]);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "first");
            assert!(!store.deployment.namespace_is_open(idle), "{case}");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(idle, &["a", "b"], &case);
            store.write(idle, &["c"]);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "second");
            // Used again in the run that purged past it.
            store.write(idle, &["d"]);
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(idle, &["a", "b", "c", "d"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// Damage each table of the tree in `dir` at the first byte of its data, and
/// lose the tree's manifest: the next open of the tree repairs it and loses
/// what the tables held.
fn damage_tree(dir: &Path) {
    let mut damaged = 0;
    for entry in std::fs::read_dir(dir.join("tables")).expect("list the tables") {
        let path = entry.expect("entry").path();
        let mut bytes = std::fs::read(&path).expect("read a table");
        // Files made ahead of their tables are empty.
        if bytes.is_empty() {
            continue;
        }
        let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
            .expect("read the table layout");
        let data = archive.toc().section(b"data").expect("data section");
        bytes[usize::try_from(data.pos()).expect("data position")] ^= 0xFF;
        std::fs::write(&path, &bytes).expect("write the damage");
        damaged += 1;
    }
    assert!(damaged > 0, "no table in {}", dir.display());
    crate::engine::core::deployment_bootstrap_tests::lose_manifest(dir);
}

/// A namespace whose tree was damaged while it was closed for being idle is
/// not served what is left of it: every use of it in the same run is refused
/// as owed a rebuild, the namespace beside it goes on, and the next open of
/// the store still has the loss to restore. Bug prevented: the namespace
/// opened without its rows, read as if they were never written.
#[test]
fn a_namespace_damaged_while_closed_is_refused_in_the_same_run() {
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let store = Store::open(&config, "open");
    let (busy, idle) = (store.create("busy"), store.create("idle"));
    store.write(busy, &["a"]);
    store.write(idle, &["a"]);
    store.close(idle);
    damage_tree(&tree_dir(&config, idle, Partition::Node));

    for attempt in 0..2 {
        let read = store
            .deployment
            .engine(idle)
            .and_then(|engine| engine.get(Partition::Node, b"a"));
        assert!(
            matches!(&read, Err(StorageError::RebuildOwed { .. })),
            "read {attempt}: {read:?}"
        );
        let written = store.try_write(idle, "b");
        assert!(
            matches!(&written, Err(StorageError::RebuildOwed { .. })),
            "write {attempt}: {written:?}"
        );
        assert!(!store.deployment.namespace_is_open(idle), "{attempt}");
    }
    store.write(busy, &["b"]);
    store.assert_holds(busy, &["a", "b"], "beside it");
    rig.kill(store.deployment);

    let store = Store::open(&config, "reopen");
    let owed: Vec<TreeId> = store
        .deployment
        .owed_open_repairs()
        .iter()
        .map(|repair| repair.tree)
        .collect();
    assert_eq!(owed, [TreeId::namespace(idle, Partition::Node)]);
    store.assert_holds(busy, &["a", "b"], "reopen");
    rig.cut(store.deployment);
}

/// The columnar rows of a namespace closed for being idle are there after a
/// purge of their entries, and none is replayed twice.
#[cfg(feature = "columnar")]
#[test]
fn a_closed_namespaces_columnar_rows_outlive_a_journal_purge() {
    for purge in PURGES {
        let case = format!("{purge:?}");
        let rig = PowerRig::new();
        let config = config_of(&rig);
        let store = Store::open(&config, &case);
        let (busy, idle) = (store.create("busy"), store.create("idle"));
        let row = |key: &str| (key.as_bytes().to_vec(), format!("row {key}").into_bytes());
        let insert = |store: &Store, key: &str| {
            let engine = store.deployment.engine(idle).expect("bind");
            let (key, value) = row(key);
            engine
                .columnar_insert("t", key, value, store.oracle.next().as_raw())
                .expect("insert");
        };
        let rows = |store: &Store| {
            let engine = store.deployment.engine(idle).expect("bind");
            engine.columnar_scan("t", u64::MAX).expect("scan")
        };
        insert(&store, "a");
        store.close(idle);
        store.purge_all_so_far(purge, busy, "first");
        rig.cut(store.deployment);

        let store = Store::open(&config, &case);
        assert_eq!(rows(&store), [row("a")], "{case}");
        insert(&store, "b");
        store.close(idle);
        store.purge_all_so_far(purge, busy, "second");
        rig.cut(store.deployment);

        let store = Store::open(&config, &case);
        assert_eq!(rows(&store), [row("a"), row("b")], "{case}");
        rig.cut(store.deployment);
    }
}

/// Close `namespace`, running `during` once its set is taken out of the
/// engine and before any of it is written. Returns what the close returned.
#[cfg(feature = "columnar")]
fn close_with(
    store: &Store,
    namespace: NamespaceId,
    during: impl FnOnce(&Store) + 'static,
) -> StorageResult<usize> {
    let inside = Store {
        deployment: Arc::clone(&store.deployment),
        oracle: Arc::clone(&store.oracle),
    };
    AFTER_TAKEN.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            assert!(!inside.deployment.namespace_is_open(namespace), "not taken");
            during(&inside);
        }));
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let closed = store.deployment.close_idle_namespaces();
        if AFTER_TAKEN.with(|hook| hook.borrow().is_none()) {
            return closed;
        }
        closed.expect("a pass that closed nothing");
        assert!(std::time::Instant::now() < deadline, "never taken");
    }
}

/// A columnar row the disk refuses to take into a table file has its journal
/// entry for its only copy, and a purge that comes due while the namespace is
/// being closed leaves it there. The namespace opens again with that row and
/// with the one written to the table before, each once, after a power cut
/// that follows at once and after the next purge.
#[cfg(feature = "columnar")]
fn a_refused_columnar_row_outlives_a_purge_in_an_idle_close(purge: Purge) {
    use crate::engine::scope::Scope;

    let rig = PowerRig::new();
    let config = config_of(&rig);
    let store = Store::open(&config, "first open");
    let (busy, idle) = (store.create("busy"), store.create("idle"));
    let row = |key: &str| (key.as_bytes().to_vec(), format!("row {key}").into_bytes());
    let insert = |store: &Store, key: &str| {
        let engine = store.deployment.engine(idle).expect("bind");
        let (key, value) = row(key);
        engine
            .columnar_insert("t", key, value, store.oracle.next().as_raw())
            .expect("insert");
    };
    let rows = |store: &Store| {
        let engine = store.deployment.engine(idle).expect("bind");
        engine.columnar_scan("t", u64::MAX).expect("scan")
    };
    insert(&store, "control");
    store.deployment.persist().expect("the control row's table");
    insert(&store, "new");
    // One past the row's entry, the only one the insert journalled.
    let (_, past_row) = store.journal();
    // Synced with these commits, the row's entry is durable.
    for i in 0..4 {
        store.write(busy, &[&format!("later-{i}")]);
    }
    assert_eq!(rows(&store), [row("control"), row("new")], "before the cut");
    let bounds = |store: &Store, when: &str| {
        let (first, next) = store.journal();
        eprintln!(
            "{purge:?}: {when}: the journal holds [{first}, {next}), the row's entry is {}",
            past_row - 1
        );
        first
    };

    // From here on no file takes the row. A purge due while the namespace is
    // open writes every other tree and stops at the table.
    let mut table = config.endpoints[0]
        .path
        .join(Scope::Namespace(idle).dir())
        .join(crate::columnar::TABLES_DIR)
        .join("t")
        .display()
        .to_string();
    // Kept off a table named alike.
    table.push(std::path::MAIN_SEPARATOR);
    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    rig.faults
        .arm(FaultRule::new(FaultOp::Write, refuse).on_path(table));
    let refused = store.try_purge(purge).expect_err("a refused table write");
    assert!(
        refused.to_string().contains("injected fault on Write"),
        "{refused}"
    );
    assert!(bounds(&store, "after a refused purge") < past_row);

    // The same purge again with the set taken out, no entry journalled
    // since. The busy namespace is held, so the idle one is what closes.
    let held = store.deployment.engine(busy).expect("bind");
    let closed = close_with(&store, idle, move |during| {
        let purged = during.try_purge(purge);
        eprintln!("{purge:?}: the purge inside the close: {purged:?}");
        if let Err(e) = purged {
            assert!(e.to_string().contains("injected fault on Write"), "{e}");
        }
    });
    drop(held);
    let refused = closed.expect_err("a refused table write").to_string();
    assert!(refused.contains("injected fault on Write"), "{refused}");
    // A set whose close failed is among the open ones again.
    assert!(store.deployment.namespace_is_open(idle));
    let first = bounds(&store, "at the cut");
    rig.cut(store.deployment);

    let reopened = Store::try_open(&config);
    eprintln!("{purge:?}: reopened: {:?}", reopened.as_ref().err());
    let store = reopened.expect("the store opens");
    let found = rows(&store);
    eprintln!("{purge:?}: rows after the cut: {found:?}");
    assert!(found.contains(&row("control")), "the row in a file is lost");
    assert_eq!(found, [row("control"), row("new")], "after the cut");
    assert!(first < past_row, "the row's only copy was purged");
    store.close(idle);
    store.purge_all_so_far(purge, busy, "after");
    rig.cut(store.deployment);

    let store = Store::open(&config, "after the next purge");
    let found = rows(&store);
    eprintln!("{purge:?}: rows after the next purge: {found:?}");
    assert_eq!(found, [row("control"), row("new")], "after the next purge");
    rig.cut(store.deployment);
}

#[cfg(feature = "columnar")]
#[test]
fn a_refused_columnar_row_outlives_a_retention_purge_in_an_idle_close() {
    a_refused_columnar_row_outlives_a_purge_in_an_idle_close(Purge::Expired);
}

#[cfg(feature = "columnar")]
#[test]
fn a_refused_columnar_row_outlives_a_reclamation_in_an_idle_close() {
    a_refused_columnar_row_outlives_a_purge_in_an_idle_close(Purge::Reclaimed);
}

/// A columnar row acknowledged before its namespace's set was taken out to be
/// closed, and only in memory when a journal purge comes due: the purge has it
/// in a table file first, whether the close then ends or its last device sync
/// is refused. The exact row is there after a power cut that follows at once
/// and after the next purge.
#[cfg(feature = "columnar")]
#[test]
fn a_journal_purge_during_an_idle_close_keeps_the_columnar_row_in_memory() {
    for purge in PURGES {
        for device_refused in [false, true] {
            let case = format!("{purge:?}, device refused {device_refused}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            let row = (b"key".to_vec(), b"exact value".to_vec());
            {
                let engine = store.deployment.engine(idle).expect("bind");
                engine
                    .columnar_insert(
                        "t",
                        row.0.clone(),
                        row.1.clone(),
                        store.oracle.next().as_raw(),
                    )
                    .expect("insert");
            }
            let rows = |store: &Store| {
                let engine = store.deployment.engine(idle).expect("bind");
                engine.columnar_scan("t", u64::MAX).expect("scan")
            };

            let faults = Arc::clone(&rig.faults);
            let closed = close_with(&store, idle, move |during| {
                // Synced with these commits, the row's entry is durable.
                for i in 0..4 {
                    during.write(busy, &[&format!("during-{i}")]);
                }
                during.try_purge(purge).expect("purge");
                if device_refused {
                    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
                    faults.arm(FaultRule::new(FaultOp::SyncDevice, refuse));
                }
            });
            rig.faults.clear();
            assert_eq!(closed.is_err(), device_refused, "{case}: {closed:?}");
            // A set whose close failed is among the open ones again.
            let open = store.deployment.namespace_is_open(idle);
            assert_eq!(open, device_refused, "{case}: open");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            assert_eq!(rows(&store), std::slice::from_ref(&row), "{case}");
            store.close(idle);
            store.purge_all_so_far(purge, busy, "after");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            assert_eq!(rows(&store), [row], "{case}: after the next purge");
            rig.cut(store.deployment);
        }
    }
}

/// A row of a columnar table an acknowledged commit left in the journal alone
/// has its only copy there for a build without columnar support, which has no
/// tree to apply it to. No purge of that build takes the entry, in the run
/// that found it or in the next one, until the row's namespace is dropped.
#[cfg(not(feature = "columnar"))]
#[test]
fn a_columnar_row_this_build_cannot_apply_keeps_its_journal_entry() {
    use coordinode_core::schema::label_id::LabelId;

    use crate::oplog::convert::resolve_entry_ops;
    use crate::oplog::entry::OplogOp;

    for purge in PURGES {
        let case = format!("{purge:?}");
        let rig = PowerRig::new();
        let config = config_of(&rig);
        let store = Store::open(&config, &case);
        let (busy, idle) = (store.create("busy"), store.create("idle"));
        let row = Mutation::TableRow {
            tree: "t@1".into(),
            label: LabelId::new(1).expect("a label id"),
            key: b"key".to_vec(),
            value: b"exact value".to_vec(),
        };
        // As a build with the support left it: journalled, in no file.
        let index = {
            let journal = store.deployment.journal_in_use().expect("a journal");
            let mut journal = journal.lock().expect("journal lock");
            let unit = in_namespace(idle, [row]);
            let ts = store.oracle.next().as_raw();
            journal.append(&unit, ts, Journal::Journal).expect("append")
        };
        rig.kill(store.deployment);

        for run in 0..2 {
            let case = format!("{case}, run {run}");
            let store = Store::open(&config, &case);
            for i in 0..4 {
                store.write(busy, &[&format!("{run}-{i}")]);
            }
            store.try_purge(purge).expect("purge");
            let (first, _) = store.journal();
            assert!(first <= index, "{case}: {first} is kept of {index}");
            let engine = store.deployment.engine(busy).expect("bind");
            let entries = engine.oplog_read_since(index).expect("read");
            let entries = entries.expect("a journal");
            assert_eq!(entries[0].index, index, "{case}");
            let ops = resolve_entry_ops(&entries[0].ops).expect("decode");
            let kept = ops.iter().any(|op| {
                matches!(
                    op,
                    OplogOp::ColumnarInsert { table_id, key, value, label: Some(1) }
                        if table_id == "t@1" && key == b"key" && value == b"exact value"
                )
            });
            assert!(kept, "{case}: {ops:?}");
            drop(engine);
            rig.kill(store.deployment);
        }

        let store = Store::open(&config, &case);
        store.deployment.drop_namespace("idle").expect("drop");
        store.deployment.persist().expect("persist");
        rig.kill(store.deployment);
        let store = Store::open(&config, &case);
        store.purge_all_so_far(purge, busy, "after the drop");
        rig.cut(store.deployment);
    }
}

/// A tree of a closed namespace that is gone, or is the one it was before the
/// namespace was last written to, lacks entries the journal no longer holds:
/// what is recorded of its namespace and of the trees beside it does not
/// stand in for them, nor does a change of the namespace's settings the
/// journal still holds: it writes the namespace's record and creates nothing.
#[test]
fn a_lost_or_stale_tree_of_a_closed_namespace_is_refused() {
    for purge in PURGES {
        for (stale, altered) in [(true, false), (false, false), (false, true)] {
            let case = format!("{purge:?}, stale {stale}, altered {altered}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            store.write(idle, &["a"]);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "first");
            rig.cut(store.deployment);
            let node = tree_dir(&config, idle, Partition::Node);
            let kept = tempfile::tempdir().expect("dir");
            copy_dir(&node, kept.path());

            let store = Store::open(&config, &case);
            store.write(idle, &["b"]);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "second");
            if altered {
                let change = coordinode_core::namespace::NamespaceStorage {
                    dictionaries: Some(false),
                    ..Default::default()
                };
                let altered = store.deployment.set_namespace_storage("idle", change);
                altered.expect("alter");
            }
            rig.cut(store.deployment);

            lose(&config, &node);
            if stale {
                copy_dir(kept.path(), &node);
            }
            assert_refused(&config, TreeId::namespace(idle, Partition::Node), &case);
        }
    }
}

/// Two commits to one namespace reach its trees in the other order than the
/// journal's. A copy of a tree from between them ends at the same entry as
/// the tree the namespace closed with, and lacks the earlier one, which the
/// purge then removed: put back, it is refused, and the tree it stands for is
/// not.
#[test]
fn a_tree_from_before_a_late_apply_is_refused() {
    use crate::engine::coverage::{Domain, TreeCoverage};

    for purge in PURGES {
        for put_back in [true, false] {
            let case = format!("{purge:?}, put back {put_back}");
            let rig = PowerRig::new();
            let mut config = config_of(&rig);
            // The copy is taken of a running store: nothing rewrites a table
            // meanwhile.
            config.compaction_workers = 0;
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            let node = tree_dir(&config, idle, Partition::Node);
            let held = |store: &Store| {
                let engine = store.deployment.engine(idle).expect("bind");
                let tree = engine.tree(Partition::Node).expect("tree").clone();
                TreeCoverage::read(&tree, Domain::Journal).expect("coverage")
            };

            // The first commit is journalled and held before its apply.
            let (journalled, appended) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel::<()>();
            let released = parking_lot::Mutex::new(Some(released));
            *store.deployment.on_journalled.lock() = Some(Arc::new(move |index| {
                // Out of the lock before waiting: the next writer runs this
                // hook too.
                let receiver = released.lock().take();
                if let Some(receiver) = receiver {
                    journalled.send(index).expect("signal");
                    receiver.recv().expect("release");
                }
            }));
            let writer = Store {
                deployment: Arc::clone(&store.deployment),
                oracle: Arc::clone(&store.oracle),
            };
            let applying = std::thread::spawn(move || writer.try_write(idle, "late"));
            let late = appended.recv().expect("journalled");
            store.write(idle, &["next"]);
            let between = held(&store);
            assert!(!between.contains(late, 0), "{case}");
            assert!(between.contains(late + 1, 0), "{case}");
            store.deployment.persist().expect("persist");
            let kept = tempfile::tempdir().expect("dir");
            copy_dir(&node, kept.path());

            release.send(()).expect("release");
            applying.join().expect("writer").expect("the late commit");
            *store.deployment.on_journalled.lock() = None;
            let whole = held(&store);
            assert!(whole.contains(late, 0), "{case}");
            assert_eq!(whole.next_uncovered(), between.next_uncovered(), "{case}");
            store.close(idle);
            store.purge_all_so_far(purge, busy, "after");
            rig.cut(store.deployment);

            if put_back {
                lose(&config, &node);
                copy_dir(kept.path(), &node);
                assert_refused(&config, TreeId::namespace(idle, Partition::Node), &case);
                continue;
            }
            let store = Store::open(&config, &case);
            store.assert_holds(idle, &["late", "next"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// What is recorded of a namespace when it closes ends with the first purge
/// that finds it open, opened for a use or by the start of the store itself:
/// its trees carry the purge's bound from then on, and one lost later is
/// refused, not taken for one that was idle.
#[test]
fn a_record_of_a_closed_namespace_ends_at_the_next_purge_of_an_open_one() {
    use crate::engine::closed_sets::recorded;

    for purge in PURGES {
        for restarted in [true, false] {
            let case = format!("{purge:?}, restarted {restarted}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let mut store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            let is_recorded = |store: &Store, namespace| {
                let records = store.deployment.system_tree(Partition::Deployment);
                recorded(records.expect("records"), namespace).expect("read")
            };
            store.write(idle, &["a"]);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "first");
            assert!(is_recorded(&store, idle), "{case}");
            assert!(!is_recorded(&store, busy), "{case}: an open one");
            if restarted {
                rig.cut(store.deployment);
                store = Store::open(&config, &case);
            } else {
                store.assert_holds(idle, &["a"], &case);
            }
            assert!(store.deployment.namespace_is_open(idle), "{case}");
            assert!(is_recorded(&store, idle), "{case}: before the purge");
            store.purge_all_so_far(purge, busy, "second");
            assert!(!is_recorded(&store, idle), "{case}: after the purge");
            rig.cut(store.deployment);

            lose(&config, &tree_dir(&config, idle, Partition::Node));
            assert_refused(&config, TreeId::namespace(idle, Partition::Node), &case);
        }
    }
}

/// Nothing is recorded of a dropped namespace, closed or never used, and a
/// store it was dropped from opens after its entries were purged.
#[test]
fn a_dropped_namespace_leaves_no_record_behind() {
    for purge in PURGES {
        let case = format!("{purge:?}");
        let rig = PowerRig::new();
        let config = config_of(&rig);
        let store = Store::open(&config, &case);
        let (busy, idle) = (store.create("busy"), store.create("idle"));
        let unused = store.create("unused");
        store.write(idle, &["a"]);
        store.close(idle);
        let recorded = |store: &Store| {
            let records = store.deployment.system_tree(Partition::Deployment);
            let rows = crate::engine::closed_sets::rows(records.expect("records"));
            let keys = rows.expect("read").into_iter().map(|(key, _)| key);
            keys.filter_map(|key| crate::engine::closed_sets::namespace_of(&key))
                .collect::<Vec<_>>()
        };
        let before = recorded(&store);
        assert!(before.contains(&idle) && before.contains(&unused), "{case}");
        for name in ["idle", "unused"] {
            store.deployment.drop_namespace(name).expect("drop");
        }
        let after = recorded(&store);
        assert!(!after.contains(&idle) && !after.contains(&unused), "{case}");
        store.purge_all_so_far(purge, busy, "after");
        rig.cut(store.deployment);

        let store = Store::open(&config, &case);
        let after = recorded(&store);
        assert!(!after.contains(&idle) && !after.contains(&unused), "{case}");
        rig.cut(store.deployment);
    }
}

/// A columnar table dropped and made again under the same name is judged by
/// the entries of the one that is there: the store opens with its rows alone,
/// and the files of the dropped one put in its place are refused.
#[cfg(feature = "columnar")]
#[test]
fn the_files_of_a_dropped_table_do_not_pass_for_the_one_made_again() {
    use crate::engine::scope::Scope;

    /// How the namespace stands at the purge.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum At {
        Closed,
        Open,
        /// Open, purged, and opened again by the start of the store, with a
        /// purge after that.
        OpenAfterRestart,
    }

    for purge in PURGES {
        for (at, put_back) in [At::Closed, At::Open, At::OpenAfterRestart]
            .into_iter()
            .flat_map(|at| [(at, true), (at, false)])
        {
            let case = format!("{purge:?}, {at:?}, put back {put_back}");
            let rig = PowerRig::new();
            let mut config = config_of(&rig);
            config.compaction_workers = 0;
            let mut store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            let table = config.endpoints[0]
                .path
                .join(Scope::Namespace(idle).dir())
                .join(crate::columnar::TABLES_DIR)
                .join("t");
            let row = |key: &str| (key.as_bytes().to_vec(), format!("row {key}").into_bytes());
            let insert_to = |store: &Store, table: &str, key: &str| {
                let engine = store.deployment.engine(idle).expect("bind");
                let (key, value) = row(key);
                engine
                    .columnar_insert(table, key, value, store.oracle.next().as_raw())
                    .expect("insert");
            };
            let insert = |store: &Store, key: &str| insert_to(store, "t", key);
            let rows = |store: &Store, table: &str| {
                let engine = store.deployment.engine(idle).expect("bind");
                engine.columnar_scan(table, u64::MAX).expect("scan")
            };
            // Takes no row again: whole, though it ends before every purge.
            insert_to(&store, "quiet", "quiet");
            insert(&store, "old");
            store.deployment.persist().expect("persist");
            let kept = tempfile::tempdir().expect("dir");
            copy_dir(&table, kept.path());
            {
                let engine = store.deployment.engine(idle).expect("bind");
                engine.drop_columnar_table("t").expect("drop");
            }
            insert(&store, "new");
            if at == At::Closed {
                store.close(idle);
            }
            store.purge_all_so_far(purge, busy, "after");
            if at == At::OpenAfterRestart {
                rig.cut(store.deployment);
                store = Store::open(&config, &case);
                store.purge_all_so_far(purge, busy, "again");
            }
            let open = store.deployment.namespace_is_open(idle);
            assert_eq!(open, at != At::Closed, "{case}: open");
            rig.cut(store.deployment);

            if put_back {
                lose(&config, &table);
                copy_dir(kept.path(), &table);
                let before = recovery_files(&config);
                let refused = match Store::try_open(&config) {
                    Err(refused) => Some(refused),
                    Ok(store) => panic!("{case}: opened with {:?}", rows(&store, "t")),
                };
                assert!(
                    matches!(
                        &refused,
                        Some(StorageError::CoverageUnprovable { tree, .. })
                            if tree.starts_with("t columnar table of ")
                    ),
                    "{case}: {refused:?}"
                );
                assert!(recovery_files(&config) == before, "{case}: changed");
                continue;
            }
            let store = Store::open(&config, &case);
            assert_eq!(rows(&store, "t"), [row("new")], "{case}");
            assert_eq!(rows(&store, "quiet"), [row("quiet")], "{case}");
            rig.cut(store.deployment);
        }
    }
}

/// A declared table without a tree, whose rows an earlier release journalled
/// under the table's name alone: the journal holds every entry from the first,
/// and still does not tell whose the rows are. Both opens are refused for that
/// reason, not for a beginning the journal has, and change nothing. Bug
/// prevented: the refusal named an empty range of entries as missing.
#[cfg(feature = "columnar")]
#[test]
fn a_whole_journal_that_does_not_tell_whose_the_rows_are_refuses_the_table() {
    use coordinode_core::schema::definition::{
        LabelSchema, StorageLayout, encode_label_current_revision_key, encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};

    use crate::engine::rebuild::RebuildRefusal;
    use crate::engine::scope::Scope;

    for declared_first in [true, false] {
        let case = format!("declared first {declared_first}");
        let rig = PowerRig::new();
        let config = config_of(&rig);
        let store = Store::open(&config, &case);
        let own = store.create("own");
        let declare = || {
            let id = LabelId::new(1).expect("a label id");
            let mut schema = LabelSchema::new_node_id("T");
            schema.set_storage_layout(StorageLayout::Columnar);
            let binding = LabelBinding {
                id,
                revision: 1,
                state: BindingState::Declared,
            };
            let puts = [
                (
                    encode_label_schema_key(id, 1),
                    schema.to_msgpack().expect("encode"),
                ),
                (
                    encode_label_current_revision_key("T"),
                    binding.encode().to_vec(),
                ),
            ]
            .map(|(key, value)| Mutation::Put {
                partition: PartitionId::Schema,
                key,
                value,
            });
            let engine = store.deployment.engine(own).expect("bind");
            let ts = store.oracle.next().as_raw();
            engine
                .commit_logged(&in_namespace(own, puts), ts, Journal::Journal)
                .expect("declare");
        };
        if declared_first {
            declare();
        }
        let (_, row_at) = store.journal();
        store
            .deployment
            .engine(own)
            .expect("bind")
            .columnar_insert(
                "T",
                b"key".to_vec(),
                b"row".to_vec(),
                store.oracle.next().as_raw(),
            )
            .expect("insert");
        if !declared_first {
            declare();
        }
        assert_eq!(store.journal().0, 0, "{case}: the journal is whole");
        rig.kill(store.deployment);
        let tables = config.endpoints[0]
            .path
            .join(Scope::Namespace(own).dir())
            .join(crate::columnar::TABLES_DIR);
        lose(&config, &tables.join("T"));

        let expected = if declared_first {
            RebuildRefusal::CatalogChanged { index: row_at }
        } else {
            RebuildRefusal::TableUndeclared
        };
        let before = recovery_files(&config);
        for open in 0..2 {
            let refused = Store::try_open(&config).err();
            assert!(
                matches!(
                    &refused,
                    Some(StorageError::TreeUnrecoverable { tree, reason, .. })
                        if tree.starts_with("T@1 columnar table of ") && *reason == expected
                ),
                "{case}, open {open}: {refused:?}"
            );
            assert!(recovery_files(&config) == before, "{case}: changed");
        }
    }
}

/// A columnar table that was repaired with nothing lost, and whose report was
/// not taken note of yet, is judged by the entries it holds like any other:
/// the table itself opens with every row, an older copy in its place, short
/// of a row the purge took from the journal, is refused by every open, with
/// the report still there. Were the repair taken for a loss a rebuild makes
/// good, the store would open without the row.
#[cfg(feature = "columnar")]
#[test]
fn an_older_table_repaired_without_a_loss_is_refused() {
    use crate::engine::routing::PartitionRouting;
    use crate::engine::scope::Scope;

    let lost_nothing = |report: &lsm_tree::RepairReport, case: &str| {
        assert!(
            matches!(
                report.wal_replay_scope(),
                lsm_tree::WalReplayScope::TailOnly
            ),
            "{case}: {report:?}"
        );
    };
    for purge in PURGES {
        for put_back in [true, false] {
            let case = format!("{purge:?}, put back {put_back}");
            let rig = PowerRig::new();
            let mut config = config_of(&rig);
            config.compaction_workers = 0;
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            let table = config.endpoints[0]
                .path
                .join(Scope::Namespace(idle).dir())
                .join(crate::columnar::TABLES_DIR)
                .join("t");
            let row = |key: &str| (key.as_bytes().to_vec(), format!("row {key}").into_bytes());
            let insert = |store: &Store, key: &str| {
                let engine = store.deployment.engine(idle).expect("bind");
                let (key, value) = row(key);
                engine
                    .columnar_insert("t", key, value, store.oracle.next().as_raw())
                    .expect("insert");
            };
            insert(&store, "old");
            store.deployment.persist().expect("persist");
            let kept = tempfile::tempdir().expect("dir");
            copy_dir(&table, kept.path());
            insert(&store, "new");
            store.close(idle);
            store.purge_all_so_far(purge, busy, "after");
            rig.cut(store.deployment);

            if put_back {
                lose(&config, &table);
                copy_dir(kept.path(), &table);
            }
            // The stopped table, with the settings the store opens it with.
            let stopped = || {
                let routing = PartitionRouting::default_for_endpoints(&config.endpoints);
                let codecs = config
                    .namespace_compression_policy(
                        Partition::Node,
                        &coordinode_core::namespace::NamespaceStorage::default(),
                    )
                    .expect("codecs");
                let seqno = lsm_tree::SharedSequenceNumberGenerator::from(
                    lsm_tree::SequenceNumberCounter::default(),
                );
                config
                    .to_table_tree_config(idle, "t", seqno, Some(&routing))
                    .data_block_compression_policy(codecs)
            };
            let repaired = stopped().repair().expect("repair the table");
            lost_nothing(&repaired, &case);
            let before = recovery_files(&config);
            if put_back {
                for open in 0..2 {
                    let refused = Store::try_open(&config).err();
                    assert!(
                        matches!(
                            &refused,
                            Some(StorageError::CoverageUnprovable { tree, .. })
                                if tree.starts_with("t columnar table of ")
                        ),
                        "{case}, open {open}: {refused:?}"
                    );
                    assert!(recovery_files(&config) == before, "{case}: changed");
                }
                let (_, owed) = stopped()
                    .open_or_repair(lsm_tree::RepairPolicy::default())
                    .expect("open the table");
                let owed = owed.unwrap_or_else(|| panic!("{case}: the report is gone"));
                assert_eq!(owed.id, repaired.id, "{case}");
                continue;
            }
            let store = Store::open(&config, &case);
            let rows = {
                let engine = store.deployment.engine(idle).expect("bind");
                engine.columnar_scan("t", u64::MAX).expect("scan")
            };
            assert_eq!(rows, [row("new"), row("old")], "{case}");
            assert!(
                store
                    .deployment
                    .pending_table_rebuilds()
                    .expect("intents")
                    .is_empty(),
                "{case}: a rebuild is owed"
            );
            rig.cut(store.deployment);
        }
    }
}

/// The deployment's records are damaged behind a purge that a closed
/// namespace slept through. What the damaged tree still says of that
/// namespace is not taken: with a checkpoint that holds the record and
/// reaches the entries purged, the store is rebuilt and has every row. With
/// one the purge went past, or none, it is refused at every open with nothing
/// changed.
#[test]
fn damaged_records_are_proved_by_a_checkpoint_or_refused() {
    use crate::engine::core::deployment_bootstrap_tests::{
        coverage_record_table, damage_records_tables,
    };

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Base {
        /// The journal kept every entry the checkpoint lacks.
        Reached,
        /// The purge took entries the checkpoint lacks too.
        PurgedPast,
        Missing,
    }

    for purge in PURGES {
        for base in [Base::Reached, Base::PurgedPast, Base::Missing] {
            let case = format!("{purge:?}, {base:?}");
            let rig = PowerRig::new();
            let mut config = config_of(&rig);
            config.compaction_workers = 0;
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            store.write(idle, &["a"]);
            store.close(idle);
            store.write(busy, &["k0", "k1", "k2"]);
            let root = config.endpoints[0].path.clone();
            let floor = (base != Base::Missing).then(|| {
                let made = store.deployment.create_rebuild_base(1).expect("checkpoint");
                // The checkpoint opened it.
                store.close(idle);
                store
                    .deployment
                    .checkpoint_replay_floor(&made)
                    .expect("floor")
            });
            // Enough to fill the segment the floor lies in and begin another.
            store.write(busy, &["k3", "k4", "k5"]);
            let keep = floor.filter(|_| base == Base::Reached).unwrap_or(u64::MAX);
            store.try_purge_below(purge, keep).expect("purge");
            let (first, _) = store.journal();
            assert!(first > 0, "{case}: nothing purged");
            if let Some(floor) = floor {
                let past = first > floor;
                assert_eq!(past, base == Base::PurgedPast, "{case}: {first}, {floor}");
            }
            assert!(!store.deployment.namespace_is_open(idle), "{case}");
            let victims = {
                let engine = store.deployment.engine(busy).expect("bind");
                coverage_record_table(&engine)
            };
            rig.cut(store.deployment);
            assert_eq!(damage_records_tables(&root, &victims), 1, "{case}");

            if base == Base::Reached {
                for open in 0..2 {
                    let case = format!("{case}, open {open}");
                    let store = Store::open(&config, &case);
                    store.assert_holds(idle, &["a"], &case);
                    store.assert_holds(busy, &["k0", "k1", "k2", "k3", "k4", "k5"], &case);
                    rig.cut(store.deployment);
                }
                continue;
            }
            let of_idle = |named: &str| {
                Partition::all()
                    .iter()
                    .any(|&part| TreeId::namespace(idle, part).to_string() == named)
            };
            let before = recovery_files(&config);
            for open in 0..2 {
                let refused = Store::try_open(&config).err();
                assert!(
                    matches!(
                        &refused,
                        Some(StorageError::CoverageUnprovable { tree, .. }) if of_idle(tree)
                    ),
                    "{case}, open {open}: {refused:?}"
                );
                assert!(
                    recovery_files(&config) == before,
                    "{case}, open {open}: changed"
                );
            }
        }
    }
}

/// A namespace first used behind a purge: a tree of it lost while the journal
/// holds everything written to it is filled again from the journal, and one
/// lost after those entries were purged is refused.
#[test]
fn a_lost_tree_of_a_later_namespace_is_replayed_or_refused() {
    for purge in PURGES {
        for purged in [true, false] {
            let case = format!("{purge:?}, purged {purged}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let busy = store.create("busy");
            store.purge_all_so_far(purge, busy, "first");
            let late = store.create("late");
            store.write(late, &["a"]);
            store.deployment.persist().expect("persist");
            if purged {
                store.purge_all_so_far(purge, busy, "second");
            }
            rig.cut(store.deployment);
            lose(&config, &tree_dir(&config, late, Partition::Node));

            if purged {
                assert_refused(&config, TreeId::namespace(late, Partition::Node), &case);
                continue;
            }
            let store = Store::open(&config, &case);
            store.assert_holds(late, &["a"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// A purge due while an idle namespace is being closed, its set out of the
/// open ones and its rows in no table yet: whether the close then succeeds or
/// fails, a power cut after it loses no row.
#[test]
fn a_journal_purge_during_an_idle_close_keeps_the_closing_rows() {
    for purge in PURGES {
        for close_fails in [true, false] {
            let case = format!("{purge:?}, close fails {close_fails}");
            let rig = PowerRig::new();
            let config = config_of(&rig);
            let store = Store::open(&config, &case);
            let (busy, idle) = (store.create("busy"), store.create("idle"));
            store.write(idle, &["a"]);
            let during = Store {
                deployment: Arc::clone(&store.deployment),
                oracle: Arc::clone(&store.oracle),
            };
            let faults = Arc::clone(&rig.faults);
            AFTER_TAKEN.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || {
                    for i in 0..4 {
                        during.write(busy, &[&format!("during-{i}")]);
                    }
                    during.try_purge(purge).expect("purge while closing");
                    if close_fails {
                        let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
                        faults.arm(FaultRule::new(FaultOp::SyncDevice, refuse));
                    }
                }));
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let closed = loop {
                let closed = store.deployment.close_idle_namespaces();
                if AFTER_TAKEN.with(|hook| hook.borrow().is_none()) {
                    break closed;
                }
                closed.expect("a pass that closed nothing");
                assert!(std::time::Instant::now() < deadline, "{case}: never taken");
            };
            rig.faults.clear();
            assert_eq!(closed.is_err(), close_fails, "{case}: {closed:?}");
            // A set whose flush failed is among the open ones again.
            let open = store.deployment.namespace_is_open(idle);
            assert_eq!(open, close_fails, "{case}: open");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(idle, &["a"], &case);
            store.close(idle);
            store.purge_all_so_far(purge, busy, "after");
            rig.cut(store.deployment);

            let store = Store::open(&config, &case);
            store.assert_holds(idle, &["a"], &case);
            rig.cut(store.deployment);
        }
    }
}

/// What a tree answers a persist with once a sync of one of its flushed files
/// was refused to another caller.
const REFUSED_BEFORE: &str = "a file a deferred install wrote failed to sync";

/// How many of `syncs` are the syncs `op` stands for.
fn syncs_asked(syncs: &[(PathBuf, SyncKind)], op: FaultOp) -> u64 {
    let kind = match op {
        FaultOp::SyncAll => SyncKind::File,
        FaultOp::SyncData => SyncKind::FileData,
        FaultOp::SyncDevice => SyncKind::Device,
        _ => return 0,
    };
    let asked = syncs.iter().filter(|(_, of)| *of == kind).count();
    u64::try_from(asked).expect("a count")
}

/// Whether `e` is the disk's refusal of an `op`. A flush worker may be the one
/// the disk refused: the file's tree then tells every later persist, and not
/// in the disk's words, which counts only if the disk `did_refuse` one.
fn is_refused_sync(e: &StorageError, op: FaultOp, did_refuse: bool) -> bool {
    let said = e.to_string();
    said.contains(&format!("injected fault on {op:?}"))
        || (did_refuse && said.contains(REFUSED_BEFORE))
}

/// One sync, the one after `skip`, is refused during a purge and every later
/// one is accepted; the power is cut after that purge, or after another one
/// `again`. Either way the store opens with every acknowledged row. A purge
/// tried again over a file whose sync was refused is refused as well, since
/// the disk may have dropped what it did not write, and neither purge has then
/// removed anything. Returns whether a sync was refused, and whether the purge
/// tried again was.
fn purge_cut_after_a_refused_sync(
    purge: Purge,
    op: FaultOp,
    skip: u64,
    again: bool,
) -> (bool, bool) {
    let case = format!("{purge:?}, {op:?} {skip}, again {again}");
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let store = Store::open(&config, &case);
    let busy = store.create("busy");
    store.write(busy, &["k0", "k1", "k2", "k3"]);
    let (whole_from, _) = store.journal();

    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    rig.faults.arm(FaultRule::new(op, refuse).skip(skip).once());
    drop(rig.faults.take_syncs());
    let first = store.try_purge(purge);
    let stopped = syncs_asked(&rig.faults.take_syncs(), op) > skip;
    if let Err(e) = &first {
        assert!(is_refused_sync(e, op, stopped), "{case}: {e}");
    }

    let refused_again = again && {
        let (kept_from, _) = store.journal();
        match store.try_purge(purge) {
            Ok(_) => false,
            Err(e) => {
                assert!(e.to_string().contains(REFUSED_BEFORE), "{case}: {e}");
                assert_eq!(store.journal().0, kept_from, "{case}: purged");
                if first.is_err() {
                    assert_eq!(kept_from, whole_from, "{case}: purged at first");
                }
                true
            }
        }
    };
    rig.cut(store.deployment);

    let store = Store::open(&config, &case);
    store.assert_holds(busy, &["k0", "k1", "k2", "k3"], &case);
    rig.cut(store.deployment);
    (stopped, refused_again)
}

/// Whichever sync of a purge the disk refuses, what the refused purge leaves
/// of the journal recovers every row, and so does what the next one leaves.
#[test]
fn a_purge_after_a_refused_sync_keeps_the_journal_it_needs() {
    for purge in PURGES {
        let mut refused_again = 0;
        for op in [FaultOp::SyncAll, FaultOp::SyncData] {
            for skip in 0.. {
                purge_cut_after_a_refused_sync(purge, op, skip, false);
                let (stopped, again) = purge_cut_after_a_refused_sync(purge, op, skip, true);
                refused_again += usize::from(again);
                if !stopped {
                    break;
                }
            }
        }
        assert!(refused_again > 0, "{purge:?}: no table's sync was refused");
    }
}

/// The disk stops accepting `op`s, `skip` after the close of an idle
/// namespace begins, and the power is cut once a purge was tried too. The
/// store opens with every acknowledged row, of the closed namespace, of one
/// not used yet and of the one that stayed open. Whether the disk stopped
/// anything; if not, the namespace closed and its entries were purged.
fn close_and_purge_cut_at(purge: Purge, op: FaultOp, skip: u64) -> bool {
    let case = format!("{purge:?}, {op:?} {skip}");
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let store = Store::open(&config, &case);
    let (busy, idle) = (store.create("busy"), store.create("idle"));
    let unused = store.create("unused");
    store.write(idle, &["a", "b"]);
    let (_, past_idle) = store.journal();
    store.write(busy, &["k0", "k1", "k2", "k3"]);
    // In use: no pass closes it.
    let in_use = store.deployment.engine(busy).expect("bind");
    // Counts the uses before it; the next one closes the namespace.
    store.deployment.close_idle_namespaces().expect("pass");

    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    rig.faults.arm(FaultRule::new(op, refuse).skip(skip));
    // Counted from after the rule is armed, so never more than it has seen.
    drop(rig.faults.take_syncs());
    let closed = store.deployment.close_idle_namespaces().map(drop);
    let purged = store.try_purge(purge);
    assert!(store.deployment.namespace_is_open(busy), "{case}");
    // The first error is the disk's: any other would end no search for the
    // last cut.
    let first = closed
        .err()
        .map(|e| ("close", e))
        .or(purged.err().map(|e| ("purge", e)));
    match &first {
        Some((step, e)) => {
            let refused = syncs_asked(&rig.faults.take_syncs(), op) > skip;
            assert!(is_refused_sync(e, op, refused), "{case}: {step}: {e}");
        }
        None => {
            assert!(!store.deployment.namespace_is_open(idle), "{case}: open");
            let (kept_from, _) = store.journal();
            assert!(kept_from >= past_idle, "{case}: nothing purged");
        }
    }
    let stopped = first.is_some();
    drop(in_use);
    rig.cut(store.deployment);

    let store = Store::open(&config, &case);
    store.assert_holds(idle, &["a", "b"], &case);
    store.assert_holds(busy, &["k0", "k1", "k2", "k3"], &case);
    store.assert_holds(unused, &[], &case);
    rig.cut(store.deployment);
    stopped
}

/// The bound a purge relies on is on disk before anything is removed: a power
/// cut at any write or sync of the close, of the flush and of the bound's own
/// record leaves the journal long enough for the next open.
#[test]
fn a_power_cut_anywhere_in_a_close_and_a_purge_loses_no_row() {
    for purge in PURGES {
        for op in [
            FaultOp::Write,
            FaultOp::SyncAll,
            FaultOp::SyncData,
            FaultOp::SyncDevice,
        ] {
            let stops = (0..)
                .take_while(|&skip| close_and_purge_cut_at(purge, op, skip))
                .count();
            // Which of the syncs a platform's flush goes through differs.
            assert!(
                stops > 0 || !matches!(op, FaultOp::Write),
                "{purge:?}: no write was stopped"
            );
        }
    }
}
