//! Namespaces of one deployment: each its own set of trees, created and
//! dropped through the catalog, never seeing another's data.

use std::sync::Arc;

use coordinode_core::namespace::DEFAULT_NAMESPACE;
use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
use coordinode_core::txn::timestamp::TimestampOracle;
use tempfile::TempDir;

use super::{Deployment, StorageEngine, namespace_dirs};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::open_sets::SetTrees;
use crate::engine::partition::Partition;
use crate::engine::rebuild::Rebuild;
use crate::engine::scope::{NamespaceId, Scope};
use crate::error::StorageError;

fn durable_cfg(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// A store whose table writes can be refused, for a crash: what was only in
/// the memtables and the journal is all a reopen finds.
struct Crashable {
    dir: TempDir,
    faults: Arc<lsm_tree::fs::FaultInjector>,
    config: StorageConfig,
}

impl Crashable {
    fn new() -> Self {
        let dir = TempDir::new().expect("tmp");
        let faults = Arc::new(lsm_tree::fs::FaultInjector::new());
        let fs: Arc<dyn lsm_tree::fs::Fs> = Arc::new(lsm_tree::fs::FaultFs::with_injector(
            lsm_tree::fs::StdFs,
            Arc::clone(&faults),
        ));
        let config = durable_cfg(&dir).with_fs(fs);
        Self {
            dir,
            faults,
            config,
        }
    }

    /// Take the store away with every table write refused, so the flush
    /// its close attempts never lands: the journal keeps what it took.
    fn crash(&self, deployment: Arc<Deployment>) {
        use lsm_tree::fs::{Fault, FaultOp, FaultRule};
        let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
        for op in [FaultOp::Open, FaultOp::Write, FaultOp::Rename] {
            self.faults.arm(FaultRule::new(op, refuse));
        }
        drop(deployment);
        self.faults.clear();
    }
}

/// A journaled deployment with no namespace yet: what a host opens before it
/// chooses its own store or a group to join.
fn open_deployment(config: &StorageConfig) -> (Arc<Deployment>, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let deployment = Deployment::open_embedded(config, Arc::clone(&oracle)).expect("open");
    (deployment, oracle)
}

/// Commit `mutations` of `engine`'s namespace through its journal.
fn commit(engine: &StorageEngine, oracle: &TimestampOracle, mutations: Vec<Mutation>) {
    engine
        .commit_journaled(
            &in_namespace(engine.namespace(), mutations),
            oracle.next().as_raw(),
        )
        .expect("commit");
}

fn put(key: &[u8], value: &[u8]) -> Mutation {
    Mutation::Put {
        partition: PartitionId::Node,
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

/// Whether `dir`, a dropped namespace's directory, is gone within a bound:
/// it goes once the last of its trees closes, which the background work
/// still running in a tree after the drop (a flush's file pool, its deleter)
/// may delay a little past the drop itself.
fn removed_once_closed(dir: &std::path::Path) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while dir.exists() {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    true
}

/// Every file under `dir`, for a failure to name what stayed.
fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

fn node(engine: &StorageEngine, key: &[u8]) -> Option<Vec<u8>> {
    engine
        .get(Partition::Node, key)
        .expect("get")
        .map(|v| v.to_vec())
}

/// Opening a deployment creates no namespace: a fresh store holds its system
/// trees alone until the host chooses it as its own.
#[test]
fn a_fresh_deployment_holds_no_namespace() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    assert!(deployment.live_namespaces().expect("catalog").is_empty());
    assert!(
        !dir.path()
            .join(crate::engine::scope::NAMESPACES_DIR)
            .exists(),
        "a namespace's trees exist without a namespace"
    );
}

/// Two namespaces with the same keys never see each other's rows, through a
/// point read, a scan or a snapshot read, before and after a reopen.
#[test]
fn two_namespaces_with_the_same_keys_stay_apart() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    {
        let (deployment, oracle) = open_deployment(&config);
        let a = deployment
            .engine(deployment.create_namespace("a").expect("create a"))
            .expect("bind a");
        let b = deployment
            .engine(deployment.create_namespace("b").expect("create b"))
            .expect("bind b");
        assert_ne!(a.namespace(), b.namespace());
        commit(&a, &oracle, vec![put(b"k", b"of-a"), put(b"only-a", b"1")]);
        commit(&b, &oracle, vec![put(b"k", b"of-b")]);

        assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
        assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b"[..]));
        assert_eq!(node(&b, b"only-a"), None, "b reads a's row");
        let scanned: Vec<Vec<u8>> = b
            .prefix_scan(Partition::Node, b"")
            .expect("scan")
            .map(|guard| guard.into_owned().expect("row").0)
            .collect();
        assert_eq!(scanned, vec![b"k".to_vec()]);
        let snapshot = b.snapshot();
        assert_eq!(
            b.snapshot_get(&snapshot, Partition::Node, b"only-a")
                .expect("snapshot get"),
            None
        );
    }
    let (deployment, _) = open_deployment(&config);
    let a = deployment.engine_named("a").expect("a again");
    let b = deployment.engine_named("b").expect("b again");
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b"[..]));
    assert_eq!(node(&b, b"only-a"), None);
}

/// A namespace nothing holds and nothing reached for a pass closes, its
/// trees flushed first: the next use opens it again from disk with every row
/// it had. A namespace a handle holds, or one reached since the last pass,
/// stays open.
#[test]
fn an_idle_namespace_closes_and_opens_again_with_its_rows() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let held = deployment
        .engine(deployment.create_namespace("held").expect("create held"))
        .expect("bind held");
    let idle_id = deployment.create_namespace("idle").expect("create idle");
    {
        let idle = deployment.engine(idle_id).expect("bind idle");
        commit(&idle, &oracle, vec![put(b"k", b"kept")]);
    }
    let open = |id| deployment.coordinator.sets().namespace(id).is_some();
    // The first pass finds both reached since the open.
    assert_eq!(deployment.close_idle_namespaces().expect("pass"), 0);
    // A background pass (flush, compaction, capacity) holding the set for a
    // moment keeps it open that pass: the next one closes it.
    let close_idle = || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while open(idle_id) {
            assert!(std::time::Instant::now() < deadline, "never closed");
            deployment.close_idle_namespaces().expect("pass");
        }
    };
    close_idle();
    assert!(open(held.namespace()), "a held namespace stays open");

    // The reopen waits for the closed trees to let go of their files, which
    // no background holder delays past its work.
    let started = std::time::Instant::now();
    let again = deployment.engine(idle_id).expect("open again");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "the reopen waited {:?}",
        started.elapsed()
    );
    assert_eq!(
        node(&again, b"k").as_deref(),
        Some(&b"kept"[..]),
        "a closed namespace keeps its rows"
    );
    drop(again);
    // Reached by the read: the next pass leaves it open.
    assert_eq!(deployment.close_idle_namespaces().expect("pass"), 0);
    assert!(open(idle_id));
    close_idle();

    // Dropped while closed: its directories go with it.
    deployment.drop_namespace("idle").expect("drop");
    for gone in namespace_dirs(&deployment.endpoints, idle_id) {
        assert!(
            removed_once_closed(&gone),
            "a closed namespace's files stayed: {:?}",
            walk(&gone)
        );
    }
}

/// While one namespace's set is held opening or closing, every other
/// namespace's set opens, and another namespace is created, opened and
/// dropped, without waiting for it; the held one opens with its rows once
/// let go. Bug prevented: one slow open or close of a namespace held every
/// other namespace's first use and every drop applied meanwhile.
#[test]
fn a_namespace_held_opening_holds_no_other_namespace_back() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    let b = deployment.create_namespace("b").expect("create b");
    for id in [a, b] {
        let engine = deployment.engine(id).expect("bind");
        commit(&engine, &oracle, vec![put(b"k", b"kept")]);
    }
    close_idle(&deployment, &[a, b]);

    // Each step the other work passes, with when; then what it read.
    enum Progress {
        Step(&'static str, std::time::Duration),
        Done(Option<Vec<u8>>),
    }
    let (done, finished) = std::sync::mpsc::channel();
    // What arrived while `a` was held, taken before it is let go: a result
    // arriving only after the release is a wait, not a pass.
    let while_held = std::thread::scope(|scope| {
        let held = deployment.hold_namespace_opening(a);
        scope.spawn(|| {
            let started = std::time::Instant::now();
            // The receiver may have stopped waiting already.
            let step = |name| drop(done.send(Progress::Step(name, started.elapsed())));
            let b = deployment.engine(b).expect("b opens");
            step("b opened");
            let kept = node(&b, b"k");
            step("b read");
            let c = deployment.create_namespace("c").expect("create c");
            step("c created");
            drop(deployment.engine(c).expect("c opens"));
            step("c opened");
            deployment.drop_namespace("c").expect("drop c");
            step("c dropped");
            let _ = done.send(Progress::Done(kept));
        });
        // Work that waits for `a` never finishes while `a` is held, so this
        // bound only limits how long the test waits to tell; it is set past
        // what opening a namespace takes on a loaded host with slow syncs,
        // where the steps before it took 2.5 s and a fresh namespace's open
        // had not ended in the 7.5 s left of a ten-second bound.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut steps = Vec::new();
        let arrived = loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            match finished.recv_timeout(left) {
                Ok(Progress::Step(name, at)) => steps.push((name, at)),
                Ok(Progress::Done(kept)) => break Ok(kept),
                Err(_) => break Err(steps),
            }
        };
        drop(held);
        arrived
    });
    let kept = while_held.unwrap_or_else(|steps| {
        panic!("the other namespaces' work waited for the held one; steps passed: {steps:?}")
    });
    assert_eq!(kept.as_deref(), Some(&b"kept"[..]));
    let again = deployment.engine(a).expect("a opens once let go");
    assert_eq!(node(&again, b"k").as_deref(), Some(&b"kept"[..]));
}

/// Close every namespace of `ids` for being idle.
fn close_idle(deployment: &Deployment, ids: &[NamespaceId]) {
    let open = |id| deployment.coordinator.sets().namespace(id).is_some();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while ids.iter().any(|&id| open(id)) {
        assert!(std::time::Instant::now() < deadline, "never closed");
        deployment.close_idle_namespaces().expect("pass");
    }
}

/// Open namespace `id`'s set as its first use does, up to its publication,
/// within `turn`: the trees an idle close left closing let go of their files
/// first, as the first use waits for them.
fn open_unpublished(
    deployment: &Deployment,
    turn: &super::namespace_gates::Turn<'_>,
    id: NamespaceId,
) -> Arc<SetTrees> {
    for tree in turn.take_closing() {
        tree.wait();
    }
    let (set, _) = deployment
        .opener
        .open_namespace(
            id,
            deployment
                .system_tree(Partition::Deployment)
                .expect("records"),
        )
        .expect("open");
    if let (Some(idx), Some(installations)) = (set.get(Partition::Idx), set.installations()) {
        installations
            .settle(idx, deployment.next_seqno())
            .expect("settle");
    }
    Arc::new(set)
}

/// Storage settings committed after a namespace's trees opened with the
/// earlier ones and before its set is published apply to what it writes
/// next. Bug prevented: the change found no open set, was skipped, and the
/// set published with the settings read before it.
#[cfg(feature = "lz4")]
#[test]
fn a_storage_change_during_an_open_applies_to_the_published_set() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let hot = |codec| NamespaceStorage {
        compression: Some(codec),
        ..NamespaceStorage::default()
    };
    let a = deployment
        .create_namespace_with("a", hot(BlockCodec::None))
        .expect("create a");
    drop(deployment.engine(a).expect("a opens"));
    close_idle(&deployment, &[a]);

    let mut turn = deployment.namespace_turn(a);
    let set = open_unpublished(&deployment, &turn, a);
    deployment
        .set_namespace_storage("a", hot(BlockCodec::Lz4))
        .expect("alter while a opens");
    turn.publish(set).expect("publish");
    drop(turn);

    let engine = deployment.engine(a).expect("a");
    write_rows(&engine, &oracle, "a", 0..200);
    let codecs: Vec<_> = node_tables(&engine).iter().map(|t| t.codec).collect();
    assert_eq!(codecs, vec![lsm_tree::CompressionType::Lz4]);
}

/// A namespace dropped while its set opens is never published: the open
/// fails as for any unknown namespace, the drop returns without waiting for
/// it, and the directories go once the opened trees close. Bug prevented: a
/// drop applied during an open removed nothing and the open published a set
/// of a namespace the catalog no longer holds.
#[test]
fn a_namespace_dropped_while_it_opens_is_not_published_and_its_dirs_go() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    {
        let engine = deployment.engine(a).expect("a");
        commit(&engine, &oracle, vec![put(b"k", b"v")]);
        engine.persist().expect("persist");
    }
    close_idle(&deployment, &[a]);
    let a_dir = dir.path().join(Scope::Namespace(a).dir());

    let mut turn = deployment.namespace_turn(a);
    let set = open_unpublished(&deployment, &turn, a);
    deployment.drop_namespace("a").expect("drop while a opens");
    assert!(matches!(
        turn.publish(set),
        Err(StorageError::UnknownNamespace { .. })
    ));
    drop(turn);
    assert!(deployment.coordinator.sets().namespace(a).is_none());
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace's trees stay: {:?}",
        walk(&a_dir)
    );
}

/// An open that read the catalog before the drop and takes its tables' series
/// after it leaves none behind, whether it reached its publication or failed
/// before it: no later drop would remove them.
#[cfg(feature = "columnar")]
#[test]
fn an_open_overtaken_by_its_drop_leaves_no_series() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    for (name, published) in [("published", true), ("failed", false)] {
        let id = deployment.create_namespace(name).expect("create");
        let mut turn = deployment.namespace_turn(id);
        deployment.drop_namespace(name).expect("drop");
        let set = open_unpublished(&deployment, &turn, id);
        assert!(
            deployment.table_metrics.keeps(id),
            "{name}: the open took its tables' series"
        );
        if published {
            assert!(matches!(
                turn.publish(set),
                Err(StorageError::UnknownNamespace { .. })
            ));
        } else {
            drop(set);
        }
        drop(turn);
        assert!(
            !deployment.table_metrics.keeps(id),
            "{name}: the dropped namespace's series stay"
        );
    }
}

/// Write `rounds` flushed rounds of the same keys to `engine`: overlapping
/// L0 runs its compaction folds together.
fn pile_up_runs(engine: &StorageEngine, oracle: &TimestampOracle, rounds: u32) {
    for round in 0..rounds {
        let mutations = (0..16u32)
            .map(|i| put(format!("row:{i:04}").as_bytes(), &round.to_le_bytes()))
            .collect();
        commit(engine, oracle, mutations);
        engine.persist().expect("persist");
    }
}

/// An open namespace dropped with nothing else holding it leaves its trees'
/// close to the reaper: the drop is done, its trees still open while the
/// reaper is held, and another namespace goes on, its compaction included.
/// Once let go, the trees close and the directories go. Bug prevented: the
/// drop's apply let go of the set last and so closed its trees in place,
/// flushing and recording the close before the next apply.
#[test]
fn a_drop_of_an_open_namespace_leaves_its_close_to_the_reaper() {
    use lsm_tree::AbstractTree as _;
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    let b = deployment.create_namespace("b").expect("create b");
    let watched = {
        let engine = deployment.engine(a).expect("a");
        commit(&engine, &oracle, vec![put(b"k", b"v")]);
        engine.tree(Partition::Node).expect("a's tree").downgrade()
    };
    let a_dir = dir.path().join(Scope::Namespace(a).dir());

    deployment.hold_namespace_closes(true);
    deployment.drop_namespace("a").expect("drop a");
    assert!(matches!(
        deployment.engine(a),
        Err(StorageError::UnknownNamespace { .. })
    ));
    assert!(
        watched.upgrade().is_some(),
        "the drop closed a's trees itself"
    );
    // Another namespace writes, reads and compacts meanwhile.
    let other = deployment.engine(b).expect("b");
    pile_up_runs(&other, &oracle, 12);
    let tree = other.tree(Partition::Node).expect("b's tree");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tree.l0_run_count() >= 12 {
        assert!(
            std::time::Instant::now() < deadline,
            "b's runs were not compacted while the reaper was held"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        node(&other, b"row:0000").as_deref(),
        Some(&11u32.to_le_bytes()[..])
    );

    deployment.hold_namespace_closes(false);
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace's trees stay: {:?}",
        walk(&a_dir)
    );
    assert!(watched.upgrade().is_none(), "a's trees stay open");
}

/// A store reopened over a drop whose files were left behind serves at once:
/// the dropped namespace stays unknown, its name is taken again under a new
/// id that works in full, and the old files go behind the open. Bug
/// prevented: the open removed every dropped namespace's files before it
/// served anything.
#[test]
fn a_reopen_serves_before_a_dropped_namespaces_files_go() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let old = {
        let (deployment, oracle) = open_deployment(&config);
        let a = deployment.create_namespace("a").expect("create a");
        let engine = deployment.engine(a).expect("a");
        commit(&engine, &oracle, vec![put(b"k", b"old")]);
        engine.persist().expect("persist");
        drop(engine);
        deployment.hold_namespace_removals(true);
        deployment.drop_namespace("a").expect("drop a");
        a
    };
    let old_dir = dir.path().join(Scope::Namespace(old).dir());
    assert!(old_dir.exists(), "the left-behind files are the case");

    crate::engine::namespace_reaper::START_HELD.store(true, std::sync::atomic::Ordering::Release);
    let (deployment, oracle) = open_deployment(&config);
    assert!(
        old_dir.exists(),
        "the open removed the files before it served"
    );
    assert!(matches!(
        deployment.engine(old),
        Err(StorageError::UnknownNamespace { .. })
    ));
    let again = deployment.create_namespace("a").expect("the name again");
    assert_ne!(again, old, "an id was handed out twice");
    let engine = deployment.engine(again).expect("new a");
    assert_eq!(
        node(&engine, b"k"),
        None,
        "the new namespace holds the old rows"
    );
    commit(&engine, &oracle, vec![put(b"k", b"new")]);
    engine.persist().expect("persist");

    deployment.hold_namespace_removals(false);
    assert!(
        removed_once_closed(&old_dir),
        "the dropped namespace's files stay: {:?}",
        walk(&old_dir)
    );
    assert_eq!(node(&engine, b"k").as_deref(), Some(&b"new"[..]));
}

/// A reopen hands the reaper only dropped namespaces whose files are still
/// on disk: drops whose files are gone leave it nothing. Bug prevented: the
/// open queued a removal for every drop the catalog ever recorded.
#[test]
fn a_reopen_hands_over_no_drop_whose_files_are_gone() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    {
        let (deployment, oracle) = open_deployment(&config);
        for name in ["a", "b", "c"] {
            let id = deployment.create_namespace(name).expect("create");
            let engine = deployment.engine(id).expect("open");
            commit(&engine, &oracle, vec![put(b"k", b"v")]);
            engine.persist().expect("persist");
            drop(engine);
            deployment.drop_namespace(name).expect("drop");
            assert!(removed_once_closed(
                &dir.path().join(Scope::Namespace(id).dir())
            ));
        }
    }
    let (deployment, _) = open_deployment(&config);
    assert_eq!(
        deployment.reaper.made_ready(),
        0,
        "the open queued drops already gone"
    );
}

/// A drop of a namespace this store never opened leaves the reaper nothing
/// and reads nothing of the disk on the way: the store's open opened every
/// live namespace with files. Bug prevented: the drop's apply asked the
/// file system whether the namespace had directories, holding every later
/// apply behind a slow stat.
#[test]
fn a_drop_of_a_namespace_never_opened_hands_nothing_over() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    // What a stat of its directory would find: the drop must not look.
    std::fs::create_dir_all(dir.path().join(Scope::Namespace(a).dir())).expect("dir");
    let before = deployment.reaper.made_ready();
    deployment.drop_namespace("a").expect("drop a");
    assert_eq!(
        deployment.reaper.made_ready(),
        before,
        "the drop looked at the disk"
    );
}

/// An open that failed part way, leaving files, has them removed by a later
/// drop although no set of the namespace was ever open. Bug prevented: the
/// failed open's files stayed on disk for good once the namespace was
/// dropped.
#[test]
fn a_drop_after_a_failed_open_removes_what_it_left() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    let a_dir = dir.path().join(Scope::Namespace(a).dir());
    // A file where one of its trees' directories goes fails the open.
    std::fs::create_dir_all(&a_dir).expect("dir");
    std::fs::write(a_dir.join(Partition::Blob.name()), b"in the way").expect("file");
    assert!(deployment.engine(a).is_err(), "the open went through");
    deployment.drop_namespace("a").expect("drop a");
    assert!(
        removed_once_closed(&a_dir),
        "the failed open's files stay: {:?}",
        walk(&a_dir)
    );
}

/// A namespace whose first open failed, opened again and dropped before
/// that open publishes, leaves the removal to the set and no entry behind
/// among the turns. Bug prevented: the failed open's mark outlived the
/// drop and kept the dropped id's entry for good.
#[test]
fn a_drop_during_a_reopen_after_a_failed_open_leaves_no_entry() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    let a_dir = dir.path().join(Scope::Namespace(a).dir());
    let in_the_way = a_dir.join(Partition::Blob.name());
    std::fs::create_dir_all(&a_dir).expect("dir");
    std::fs::write(&in_the_way, b"in the way").expect("file");
    assert!(deployment.engine(a).is_err(), "the open went through");
    std::fs::remove_file(&in_the_way).expect("clear the way");

    let mut turn = deployment.namespace_turn(a);
    let set = open_unpublished(&deployment, &turn, a);
    deployment.drop_namespace("a").expect("drop while a opens");
    assert!(matches!(
        turn.publish(set),
        Err(StorageError::UnknownNamespace { .. })
    ));
    drop(turn);
    assert!(!deployment.gate_kept(a), "the dropped id's entry stays");
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace's files stay: {:?}",
        walk(&a_dir)
    );
}

/// With the removal itself held, one name created, used and dropped again
/// and again closes every old incarnation's trees and another namespace is
/// served; the old directories stay, still charged, until the removal is
/// let go, which takes them all without another drop, and the live
/// incarnation stays whole. Bug prevented: a removal stuck behind the file
/// system held every later drop's trees open with it.
#[test]
fn a_held_removal_holds_no_later_drops_trees_open() {
    let dir = TempDir::new().expect("tmp");
    let mut config = durable_cfg(&dir);
    // A limit far above what the test writes: only so the endpoint keeps
    // its files charged.
    for endpoint in &mut config.endpoints {
        endpoint.hard_limit_bytes = 1 << 40;
    }
    let (deployment, oracle) = open_deployment(&config);
    // What the endpoint charges for files under `dir`.
    let charged = |dir: &std::path::Path| -> u64 {
        deployment
            .footprints
            .for_path(dir)
            .map(|footprint| {
                footprint
                    .charges()
                    .into_iter()
                    .filter(|(path, _)| path.starts_with(dir))
                    .map(|(_, bytes)| bytes)
                    .sum()
            })
            .unwrap_or(0)
    };
    let b = deployment.create_namespace("b").expect("create b");
    deployment.hold_namespace_removals(true);
    let ready_before = deployment.reaper.made_ready();
    let mut old = Vec::new();
    for round in 0..3u8 {
        let a = deployment.create_namespace("a").expect("create a");
        let watched = {
            let engine = deployment.engine(a).expect("a");
            commit(&engine, &oracle, vec![put(b"k", &[round])]);
            engine.persist().expect("persist");
            engine.tree(Partition::Node).expect("a's tree").downgrade()
        };
        deployment.drop_namespace("a").expect("drop a");
        old.push((dir.path().join(Scope::Namespace(a).dir()), watched));
    }
    // Every old incarnation's trees let go: each one is ready for removal,
    // which only the last of its trees to close makes it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while deployment.reaper.made_ready() < ready_before + old.len() {
        assert!(
            std::time::Instant::now() < deadline,
            "an old incarnation's trees stay open behind the held removal"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(old.iter().all(|(_, watched)| watched.upgrade().is_none()));
    let other = deployment.engine(b).expect("b");
    commit(&other, &oracle, vec![put(b"k", b"b")]);
    assert_eq!(node(&other, b"k").as_deref(), Some(&b"b"[..]));
    for (dir, _) in &old {
        assert!(dir.exists(), "a removal ran while held");
        assert!(
            charged(dir) > 0,
            "an old incarnation's files were uncharged before they went"
        );
    }
    let live = deployment.create_namespace("a").expect("the name again");
    let engine = deployment.engine(live).expect("live a");
    commit(&engine, &oracle, vec![put(b"k", b"live")]);

    deployment.hold_namespace_removals(false);
    for (dir, _) in &old {
        assert!(
            removed_once_closed(dir),
            "an old incarnation's files stay: {:?}",
            walk(dir)
        );
        // Uncharged right after the removal, not before it.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while charged(dir) > 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the removed files stay charged"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    assert_eq!(node(&engine, b"k").as_deref(), Some(&b"live"[..]));
}

/// A storage settings change and a scan read-ahead change reaching one open
/// namespace at once take turns at its trees' runtime settings, and both
/// stay: the trees scan with the new limit and the next table is written
/// with the new codec. Bug prevented: the two changes each copied the
/// tree's settings and stored their copy, the later one wiping the other,
/// so the catalog named a codec the trees no longer wrote with.
#[cfg(feature = "lz4")]
#[test]
fn a_codec_change_and_a_scan_limit_change_at_once_both_stay() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let hot = |codec| NamespaceStorage {
        compression: Some(codec),
        ..NamespaceStorage::default()
    };
    let b = deployment
        .create_namespace_with("b", hot(BlockCodec::None))
        .expect("create b");
    let engine = deployment.engine(b).expect("b");
    let set = deployment
        .coordinator
        .sets()
        .namespace(b)
        .expect("b is open");

    let (done, finished) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let held = set.config_change();
        let codec_done = done.clone();
        let deployment = &deployment;
        scope.spawn(move || {
            let changed = deployment.set_namespace_storage("b", hot(BlockCodec::Lz4));
            let _ = codec_done.send(("codec", changed));
        });
        scope.spawn(|| {
            let changed = deployment.set_scan_read_ahead(12_345);
            let _ = done.send(("scan", changed));
        });
        let early = finished.recv_timeout(std::time::Duration::from_millis(300));
        drop(held);
        assert!(
            early.is_err(),
            "a change reached b's trees while another held them: {:?}",
            early.map(|(what, _)| what)
        );
        for _ in 0..2 {
            let (what, changed) = finished
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("both changes end once let go");
            changed.unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    });

    let tree = engine.tree(Partition::Node).expect("tree");
    let inner = match tree {
        lsm_tree::AnyTree::Standard(t) => t,
        lsm_tree::AnyTree::Blob(bt) => &bt.index,
    };
    assert_eq!(inner.runtime_config().scan_read_ahead, 12_345);
    write_rows(&engine, &oracle, "b", 0..200);
    let codecs: Vec<_> = node_tables(&engine).iter().map(|t| t.codec).collect();
    assert_eq!(codecs, vec![lsm_tree::CompressionType::Lz4]);
}

/// A drop of a namespace closed for being idle, whose trees have all let go
/// of their directories, leaves the files to the reaper: the drop is done
/// and another namespace works while the reaper is held, and the
/// directories go once it is let go. Bug prevented: the drop's apply
/// removed the files itself, through the last closed tree's callback run in
/// place, holding every later apply behind the file system.
#[test]
fn a_drop_leaves_the_removal_of_closed_trees_to_the_reaper() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("create a");
    let b = deployment.create_namespace("b").expect("create b");
    {
        let engine = deployment.engine(a).expect("a");
        commit(&engine, &oracle, vec![put(b"k", b"v")]);
        engine.persist().expect("persist");
    }
    close_idle(&deployment, &[a]);
    {
        // Every closed tree has let go before the drop.
        let turn = deployment.namespace_turn(a);
        let closing = turn.take_closing();
        assert!(
            !closing.is_empty(),
            "a's closed trees are kept for its next open"
        );
        for tree in &closing {
            tree.wait();
        }
        turn.put_closing(closing);
    }
    let a_dir = dir.path().join(Scope::Namespace(a).dir());

    deployment.hold_namespace_removals(true);
    deployment.drop_namespace("a").expect("drop a");
    assert!(
        matches!(
            deployment.engine(a),
            Err(StorageError::UnknownNamespace { .. })
        ),
        "the drop is done"
    );
    assert!(a_dir.exists(), "the drop removed the files itself");
    let other = deployment.engine(b).expect("b");
    commit(&other, &oracle, vec![put(b"k", b"b")]);
    assert_eq!(node(&other, b"k").as_deref(), Some(&b"b"[..]));

    deployment.hold_namespace_removals(false);
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace's trees stay: {:?}",
        walk(&a_dir)
    );
}

/// One unit writing two namespaces lands in both trees at one timestamp, and
/// a crash before any flush brings both back from the journal.
#[test]
fn a_unit_spanning_two_namespaces_replays_into_both() {
    let store = Crashable::new();
    let (a_id, b_id) = {
        let (deployment, oracle) = open_deployment(&store.config);
        let a_id = deployment.create_namespace("a").expect("a");
        let b_id = deployment.create_namespace("b").expect("b");
        let mut unit = in_namespace(a_id, [put(b"k", b"a-side")]);
        unit.extend(in_namespace(b_id, [put(b"k", b"b-side")]));
        deployment
            .commit_journaled(&unit, oracle.next().as_raw())
            .expect("commit");
        {
            let a = deployment.engine(a_id).expect("a");
            let b = deployment.engine(b_id).expect("b");
            assert_eq!(node(&a, b"k").as_deref(), Some(&b"a-side"[..]));
            assert_eq!(node(&b, b"k").as_deref(), Some(&b"b-side"[..]));
        }
        // Nothing flushed: the journal alone holds the unit.
        store.crash(deployment);
        (a_id, b_id)
    };
    let (deployment, _) = open_deployment(&store.config);
    let a = deployment.engine(a_id).expect("a after the crash");
    let b = deployment.engine(b_id).expect("b after the crash");
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"a-side"[..]));
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"b-side"[..]));
}

/// Every namespace's trees take the journal's base before it is purged: a
/// store whose journal no longer holds the commits reopens with both
/// namespaces whole.
#[test]
fn a_purged_journal_leaves_every_namespace_whole() {
    let dir = TempDir::new().expect("tmp");
    let mut config = durable_cfg(&dir);
    config.oplog_segment_max_entries = 8;
    config.oplog_retention_secs = 1;
    let commits = crate::engine::coverage::FOLD_EVERY + 50;
    {
        let (deployment, oracle) = open_deployment(&config);
        let a = deployment
            .engine(deployment.create_namespace("a").expect("a"))
            .expect("bind a");
        let b = deployment
            .engine(deployment.create_namespace("b").expect("b"))
            .expect("bind b");
        for i in 0..commits {
            let key = format!("k{i}");
            // Left to the persist below: no crash is under test here.
            for (engine, value) in [(&a, &b"a"[..]), (&b, &b"b"[..])] {
                engine
                    .commit_logged(
                        &in_namespace(engine.namespace(), [put(key.as_bytes(), value)]),
                        oracle.next().as_raw(),
                        coordinode_core::txn::write_concern::Journal::Cache,
                    )
                    .expect("commit");
            }
        }
        deployment.persist().expect("persist");
        let purged = deployment
            .oplog_purge_expired(4_000_000_000, u64::MAX)
            .expect("purge");
        assert!(purged > 0, "the journal kept every segment");
    }
    let (deployment, _) = open_deployment(&config);
    for (name, value) in [("a", &b"a"[..]), ("b", &b"b"[..])] {
        let engine = deployment.engine_named(name).expect("reopen");
        for i in [0, commits - 1] {
            assert_eq!(
                node(&engine, format!("k{i}").as_bytes()).as_deref(),
                Some(value),
                "{name} lost commit {i}"
            );
        }
    }
}

/// A dropped namespace is gone: its name is free, its trees leave every
/// endpoint, a bind to its id is refused, and another namespace keeps its
/// rows. A namespace created again under the name is a new one, with a new
/// id and none of the old rows.
#[test]
fn a_drop_removes_the_namespace_and_nothing_else() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let (deployment, oracle) = open_deployment(&config);
    let a_id = deployment.create_namespace("a").expect("a");
    let b_id = deployment.create_namespace("b").expect("b");
    {
        let a = deployment.engine(a_id).expect("a");
        let b = deployment.engine(b_id).expect("b");
        commit(&a, &oracle, vec![put(b"k", b"a")]);
        commit(&b, &oracle, vec![put(b"k", b"b")]);
        a.persist().expect("persist");
    }
    let a_dir = dir.path().join(Scope::Namespace(a_id).dir());
    assert!(a_dir.exists());

    assert_eq!(deployment.drop_namespace("a").expect("drop"), a_id);
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace's trees stay: {:?}",
        walk(&a_dir)
    );
    assert!(matches!(
        deployment.engine(a_id),
        Err(StorageError::UnknownNamespace { .. })
    ));
    assert!(matches!(
        deployment.namespace_id("a"),
        Err(StorageError::NoSuchNamespace { .. })
    ));
    let b = deployment.engine(b_id).expect("b");
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"b"[..]));

    let again = deployment.create_namespace("a").expect("a again");
    assert_ne!(again, a_id, "an id was handed out twice");
    let a = deployment.engine(again).expect("new a");
    assert_eq!(node(&a, b"k"), None, "the new namespace holds the old rows");
    drop((a, b));
    drop(deployment);

    let (deployment, _) = open_deployment(&config);
    assert_eq!(
        deployment.live_namespaces().expect("catalog"),
        vec![(b_id, "b".to_owned()), (again, "a".to_owned())]
    );
    assert!(
        removed_once_closed(&a_dir),
        "the dropped namespace came back"
    );
}

/// A dropped namespace's directories go only once its trees are closed:
/// while anything of a tree still works in its directory (here a handle a
/// background pass took before the drop), removing the directory under it
/// races that work and leaves files behind. Once the last handle goes, the
/// directories are removed without another call.
#[test]
fn a_drop_removes_the_directories_once_the_trees_are_closed() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let (deployment, oracle) = open_deployment(&config);
    let a_id = deployment.create_namespace("a").expect("a");
    {
        let a = deployment.engine(a_id).expect("a");
        commit(&a, &oracle, vec![put(b"k", b"a")]);
        a.persist().expect("persist");
    }
    let held = deployment
        .coordinator
        .sets()
        .namespace(a_id)
        .and_then(|set| set.get(Partition::Node).cloned())
        .expect("a's node tree is open");
    let a_dir = dir.path().join(Scope::Namespace(a_id).dir());

    deployment.drop_namespace("a").expect("drop");
    assert!(
        a_dir.exists(),
        "the directories went while a tree still worked in them"
    );
    drop(held);
    assert!(
        removed_once_closed(&a_dir),
        "the closed trees' directories stay: {:?}",
        walk(&a_dir)
    );
}

/// A node row's value: compressible, and its own for every row and
/// namespace, so a read proves the exact value came back.
fn row_value(namespace: &str, row: u32) -> Vec<u8> {
    format!("{namespace}:{row:08};").repeat(64).into_bytes()
}

/// Commit node rows `rows` of `namespace` into `engine` and flush them into
/// one new table.
fn write_rows(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    namespace: &str,
    rows: std::ops::Range<u32>,
) {
    let mutations = rows
        .map(|i| put(format!("row-{i:08}").as_bytes(), &row_value(namespace, i)))
        .collect();
    commit(engine, oracle, mutations);
    engine.persist().expect("persist");
}

/// Every row of `rows` of `namespace` reads back its exact value.
fn assert_rows(engine: &StorageEngine, namespace: &str, rows: std::ops::Range<u32>) {
    for i in rows {
        assert_eq!(
            node(engine, format!("row-{i:08}").as_bytes()),
            Some(row_value(namespace, i)),
            "row {i} of {namespace}"
        );
    }
}

/// One installed table of a node tree, as it lies on disk.
#[derive(Debug)]
struct InstalledTable {
    id: lsm_tree::TableId,
    #[cfg(all(feature = "lz4", feature = "zstd"))]
    level: usize,
    /// The data-block codec the table's own metadata records: the codec is
    /// not repeated per block, a block's header only says it is compressed.
    codec: lsm_tree::CompressionType,
    bytes: Vec<u8>,
}

/// The very table: the same id, codec and bytes. Its level is left out, since
/// the engine's compaction may move a table to a deeper level without
/// rewriting it.
impl PartialEq for InstalledTable {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.codec == other.codec && self.bytes == other.bytes
    }
}

/// The installed tables of `engine`'s node tree, in id order.
fn node_tables(engine: &StorageEngine) -> Vec<InstalledTable> {
    use lsm_tree::AbstractTree;
    let version = engine
        .tree(Partition::Node)
        .expect("tree")
        .current_version();
    let mut tables = Vec::new();
    for level in 0..version.level_count() {
        let Some(runs) = version.level(level) else {
            continue;
        };
        for table in runs.iter().flat_map(|run| run.iter()) {
            tables.push(InstalledTable {
                id: table.id(),
                #[cfg(all(feature = "lz4", feature = "zstd"))]
                level,
                codec: table.metadata.data_block_compression,
                bytes: std::fs::read(table.path.as_path()).expect("table bytes"),
            });
        }
    }
    tables.sort_by_key(|t| t.id);
    tables
}

/// A codec this build does not carry, named for the hot or the cold band, is
/// refused before anything is committed: a creation leaves no namespace, a
/// change leaves the settings, and the namespace goes on writing with them
/// and opens again. Bug prevented: the catalog took the codec first, the
/// trees only warned, and the namespace no longer opened.
#[cfg(not(all(feature = "lz4", feature = "zstd")))]
#[test]
fn a_codec_the_build_lacks_is_refused_and_changes_nothing() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    let absent = [
        #[cfg(not(feature = "lz4"))]
        BlockCodec::Lz4,
        #[cfg(not(feature = "zstd"))]
        BlockCodec::Zstd(3),
    ];
    let plain = NamespaceStorage {
        compression: Some(BlockCodec::None),
        cold_compression: Some(BlockCodec::None),
        dictionaries: None,
    };
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let (deployment, oracle) = open_deployment(&config);
    let a = deployment
        .create_namespace_with("a", plain)
        .expect("create a");
    let engine = deployment.engine(a).expect("a");
    write_rows(&engine, &oracle, "a", 0..200);

    for codec in absent {
        let hot = NamespaceStorage {
            compression: Some(codec),
            ..NamespaceStorage::default()
        };
        let cold = NamespaceStorage {
            cold_compression: Some(codec),
            ..NamespaceStorage::default()
        };
        for asked in [hot, cold] {
            for refusal in [
                deployment.create_namespace_with("new", asked).map(drop),
                deployment.set_namespace_storage("a", asked),
            ] {
                match refusal {
                    Err(StorageError::NamespaceRefused { reason, .. }) => {
                        assert!(reason.contains(&codec.to_string()), "{reason}");
                    }
                    other => panic!("{asked:?} was not refused: {other:?}"),
                }
            }
            assert!(matches!(
                deployment.namespace_id("new"),
                Err(StorageError::NoSuchNamespace { .. })
            ));
            assert_eq!(deployment.namespace_storage("a").expect("settings"), plain);
        }
    }

    write_rows(&engine, &oracle, "a", 200..400);
    let tables = node_tables(&engine);
    assert!(
        !tables.is_empty()
            && tables
                .iter()
                .all(|t| t.codec == lsm_tree::CompressionType::None),
        "{tables:?}"
    );
    drop(engine);
    drop(deployment);

    let (deployment, _) = open_deployment(&config);
    assert_eq!(deployment.namespace_storage("a").expect("settings"), plain);
    let engine = deployment.engine_named("a").expect("a opens again");
    assert_rows(&engine, "a", 0..400);
}

/// The namespace compression policy on real tables, the hot band: two
/// namespaces on one endpoint flush with their own codecs; changing one
/// namespace's codec while its tree is open rewrites nothing, leaves its
/// installed table under the same identity and bytes, and only its next
/// flush writes the new codec while the other namespace keeps its own; both
/// generations read back exactly after a cold reopen.
#[cfg(all(feature = "lz4", feature = "zstd"))]
#[test]
fn a_namespace_codec_change_applies_to_its_next_tables_only() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    use lsm_tree::CompressionType;
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let (deployment, oracle) = open_deployment(&config);
    let hot = |codec| NamespaceStorage {
        compression: Some(codec),
        ..NamespaceStorage::default()
    };
    let first_id = deployment
        .create_namespace_with("first", hot(BlockCodec::Lz4))
        .expect("first");
    let second_id = deployment
        .create_namespace_with("second", hot(BlockCodec::None))
        .expect("second");
    let first = deployment.engine(first_id).expect("first");
    let second = deployment.engine(second_id).expect("second");
    write_rows(&first, &oracle, "first", 0..500);
    write_rows(&second, &oracle, "second", 0..500);
    let first_before = node_tables(&first);
    let second_before = node_tables(&second);
    // A flush writes with the hot codec, wherever the engine then installs
    // the table (into an empty tree it goes straight to the bottom level).
    assert_eq!(
        first_before.iter().map(|t| t.codec).collect::<Vec<_>>(),
        vec![CompressionType::Lz4]
    );
    assert_eq!(
        second_before.iter().map(|t| t.codec).collect::<Vec<_>>(),
        vec![CompressionType::None]
    );

    deployment
        .set_namespace_storage("first", hot(BlockCodec::Zstd(3)))
        .expect("alter");
    // The change itself rewrites nothing: a table installed before it is
    // still the very one. The engine's own compaction may have replaced one
    // by now, which is the machine's timing; what it wrote carries the
    // namespace's codec as it then stands, never the other's.
    for (name, engine, before, codec) in [
        ("first", &first, &first_before, CompressionType::Zstd(3)),
        ("second", &second, &second_before, CompressionType::None),
    ] {
        for table in node_tables(engine) {
            match before.iter().find(|t| t.id == table.id) {
                Some(earlier) => assert_eq!(
                    &table, earlier,
                    "the change rewrote {name}'s table {}",
                    table.id
                ),
                None => assert_eq!(
                    table.codec, codec,
                    "{name}'s compacted table {} carries its own codec",
                    table.id
                ),
            }
        }
    }

    write_rows(&first, &oracle, "first", 500..1000);
    write_rows(&second, &oracle, "second", 500..1000);
    // Each namespace's tables after the next flush: one written before the
    // change and still installed is the very one (same bytes); every table
    // written since, by the flush or by the engine's own compaction of the
    // two, carries that namespace's current codec, never the other's. Whether
    // a compaction ran by now is the machine's timing, not something the
    // codec change decides.
    let first_after = node_tables(&first);
    let second_after = node_tables(&second);
    for (name, before, after, codec) in [
        (
            "first",
            &first_before,
            &first_after,
            CompressionType::Zstd(3),
        ),
        (
            "second",
            &second_before,
            &second_after,
            CompressionType::None,
        ),
    ] {
        for table in after {
            match before.iter().find(|t| t.id == table.id) {
                Some(earlier) => assert_eq!(
                    table, earlier,
                    "{name}'s table {} written before the change stays the same bytes",
                    table.id
                ),
                None => assert_eq!(
                    table.codec, codec,
                    "{name}'s table {} written since carries its own codec",
                    table.id
                ),
            }
        }
        assert!(
            after.iter().any(|t| before.iter().all(|b| b.id != t.id)),
            "{name}'s next flush wrote a table: {after:?}"
        );
    }
    drop((first, second));
    drop(deployment);

    // After a cold reopen each namespace serves what it had installed: a
    // table still installed is the very one (same bytes), and one the
    // engine's own compaction wrote since carries the namespace's current
    // codec, never the other's; every row of both generations reads back.
    // Whether a compaction ran by the time of the check is the machine's
    // timing, not something the codec change decides.
    let (deployment, _) = open_deployment(&config);
    for (name, installed, codec) in [
        ("first", &first_after, CompressionType::Zstd(3)),
        ("second", &second_after, CompressionType::None),
    ] {
        let engine = deployment.engine_named(name).expect("reopened");
        for table in node_tables(&engine) {
            match installed.iter().find(|t| t.id == table.id) {
                Some(before) => assert_eq!(
                    &table, before,
                    "{name}'s table {} changed across the reopen",
                    table.id
                ),
                None => assert_eq!(
                    table.codec, codec,
                    "{name}'s compacted table {} carries its own codec",
                    table.id
                ),
            }
        }
        assert_rows(&engine, name, 0..1000);
    }
}

/// The namespace compression policy on real tables, the cold band: a
/// compaction onto a cold level writes the namespace's own cold codec,
/// whatever its hot codec; a namespace that sets no cold codec takes the
/// deployment's; and a change naming only the cold codec keeps the hot one
/// across a reopen, which replays the catalog.
#[cfg(all(feature = "lz4", feature = "zstd"))]
#[test]
fn a_cold_level_takes_the_namespaces_own_cold_codec() {
    use coordinode_core::namespace::{BlockCodec, NamespaceStorage};
    use lsm_tree::CompressionType;
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let (deployment, oracle) = open_deployment(&config);
    let first_id = deployment
        .create_namespace_with(
            "first",
            NamespaceStorage {
                compression: Some(BlockCodec::Zstd(3)),
                ..NamespaceStorage::default()
            },
        )
        .expect("first");
    let second_id = deployment
        .create_namespace_with(
            "second",
            NamespaceStorage {
                compression: Some(BlockCodec::None),
                ..NamespaceStorage::default()
            },
        )
        .expect("second");
    deployment
        .set_namespace_storage(
            "first",
            NamespaceStorage {
                cold_compression: Some(BlockCodec::Lz4),
                ..NamespaceStorage::default()
            },
        )
        .expect("alter cold");
    let first = deployment.engine(first_id).expect("first");
    let second = deployment.engine(second_id).expect("second");
    for (engine, name) in [(&first, "first"), (&second, "second")] {
        write_rows(engine, &oracle, name, 0..500);
        write_rows(engine, &oracle, name, 500..1000);
        engine.major_compact(Partition::Node).expect("compact");
    }
    let cold_from = usize::from(config.compression.cold_level_threshold);
    let codecs = |engine: &StorageEngine| {
        let tables = node_tables(engine);
        assert!(
            !tables.is_empty() && tables.iter().all(|t| t.level >= cold_from),
            "the compaction wrote onto a cold level: {tables:?}"
        );
        tables.iter().map(|t| t.codec).collect::<Vec<_>>()
    };
    assert!(codecs(&first).iter().all(|c| *c == CompressionType::Lz4));
    // The deployment's cold codec is zstd at its default level.
    assert!(
        codecs(&second)
            .iter()
            .all(|c| *c == CompressionType::Zstd(3))
    );
    drop((first, second));
    drop(deployment);

    let (deployment, _) = open_deployment(&config);
    assert_eq!(
        deployment.namespace_storage("first").expect("settings"),
        NamespaceStorage {
            compression: Some(BlockCodec::Zstd(3)),
            cold_compression: Some(BlockCodec::Lz4),
            dictionaries: None,
        },
        "the cold change kept the hot codec it did not name"
    );
    for name in ["first", "second"] {
        assert_rows(
            &deployment.engine_named(name).expect("reopened"),
            name,
            0..1000,
        );
    }
}

/// A drop removes the namespace's directory on every endpoint its trees can
/// be placed on, hot and cold alike, and nothing of another namespace on
/// either.
#[test]
fn a_drop_removes_the_namespace_on_every_tier() {
    let hot = TempDir::new().expect("hot");
    let cold = TempDir::new().expect("cold");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "hot",
            hot.path(),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        ),
        EndpointConfig::new(
            "cold",
            cold.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Cold,
        ),
    ]);
    let (deployment, oracle) = open_deployment(&config);
    let a_id = deployment.create_namespace("a").expect("a");
    let b_id = deployment.create_namespace("b").expect("b");
    for id in [a_id, b_id] {
        let engine = deployment.engine(id).expect("bind");
        commit(&engine, &oracle, vec![put(b"k", b"v")]);
        engine.persist().expect("persist");
    }
    // Whatever placement put on the cold tier: a file the namespace holds
    // there, which the drop must take with the rest.
    for id in [a_id, b_id] {
        let on_cold = cold.path().join(Scope::Namespace(id).dir()).join("placed");
        std::fs::create_dir_all(&on_cold).expect("cold dir");
        std::fs::write(on_cold.join("segment"), b"x").expect("cold file");
    }
    deployment.drop_namespace("a").expect("drop");
    for root in [hot.path(), cold.path()] {
        let gone = root.join(Scope::Namespace(a_id).dir());
        assert!(
            removed_once_closed(&gone),
            "left on {root:?}: {:?}",
            walk(&gone)
        );
        assert!(
            root.join(Scope::Namespace(b_id).dir()).exists(),
            "another namespace's files went on {root:?}"
        );
    }
}

/// Two namespaces each with a `STORAGE COLUMNAR` table of the same name keep
/// their own rows, and a crash before any flush replays each journalled row
/// into its own namespace's table, never the other's.
#[cfg(feature = "columnar")]
#[test]
fn columnar_tables_of_one_name_stay_apart_through_a_crash() {
    let store = Crashable::new();
    let rows = |engine: &StorageEngine| -> Vec<(Vec<u8>, Vec<u8>)> {
        engine.columnar_scan("t", engine.snapshot()).expect("scan")
    };
    let (a_id, b_id) = {
        let (deployment, oracle) = open_deployment(&store.config);
        let a = deployment
            .engine(deployment.create_namespace("a").expect("a"))
            .expect("bind a");
        let b = deployment
            .engine(deployment.create_namespace("b").expect("b"))
            .expect("bind b");
        a.create_columnar_table("t").expect("table of a");
        b.create_columnar_table("t").expect("table of b");
        a.columnar_insert("t", b"k".to_vec(), b"of-a".to_vec(), oracle.next().as_raw())
            .expect("row of a");
        b.columnar_insert("t", b"k".to_vec(), b"of-b".to_vec(), oracle.next().as_raw())
            .expect("row of b");
        b.columnar_insert(
            "t",
            b"only-b".to_vec(),
            b"1".to_vec(),
            oracle.next().as_raw(),
        )
        .expect("second row of b");
        assert_eq!(rows(&a), vec![(b"k".to_vec(), b"of-a".to_vec())]);
        assert_eq!(rows(&b).len(), 2);
        let ids = (a.namespace(), b.namespace());
        drop((a, b));
        // The table trees took their rows in memtables only.
        store.crash(deployment);
        ids
    };
    let (deployment, _) = open_deployment(&store.config);
    let a = deployment.engine(a_id).expect("a after the crash");
    let b = deployment.engine(b_id).expect("b after the crash");
    assert_eq!(
        rows(&a),
        vec![(b"k".to_vec(), b"of-a".to_vec())],
        "a's table lost its row or took b's"
    );
    assert_eq!(
        rows(&b),
        vec![
            (b"k".to_vec(), b"of-b".to_vec()),
            (b"only-b".to_vec(), b"1".to_vec())
        ],
        "b's table lost a row or took a's"
    );
}

/// The rounds of overlapping rows a pile writes, each into an L0 run of its
/// own.
#[cfg(feature = "columnar")]
const PILE_ROUNDS: u8 = 12;

/// The runs `engine`'s `trades` holds in L0 now.
#[cfg(feature = "columnar")]
fn l0_runs(engine: &StorageEngine) -> usize {
    use lsm_tree::AbstractTree as _;
    engine
        .columnar_table_tree("trades")
        .expect("trades")
        .l0_run_count()
}

/// Pile [`PILE_ROUNDS`] overlapping L0 runs into `engine`'s `trades`,
/// creating it when missing: round `r` writes the same 16 rows as
/// `[tag, first + r]` and is flushed into a run of its own. Nothing else
/// flushes at the default write buffer, so only the background compaction
/// folds them.
#[cfg(feature = "columnar")]
fn pile_trades(engine: &StorageEngine, oracle: &TimestampOracle, tag: u8, first: u8) {
    if engine.columnar_table_tree("trades").is_none() {
        drop(
            engine
                .create_columnar_table("trades")
                .expect("create trades"),
        );
    }
    for round in 0..PILE_ROUNDS {
        for i in 0..16u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:04}").into_bytes(),
                    vec![tag, first + round],
                    oracle.next().as_raw(),
                )
                .expect("row");
        }
        engine.flush_columnar_table("trades").expect("flush");
    }
}

/// Assert `engine`'s `trades` reads exactly the rows of the round that wrote
/// them as `[tag, round]`: every key once, no other, each at that value.
#[cfg(feature = "columnar")]
fn assert_trades_round(engine: &StorageEngine, tag: u8, round: u8) {
    let expected: Vec<(Vec<u8>, Vec<u8>)> = (0..16u32)
        .map(|i| (format!("row:{i:04}").into_bytes(), vec![tag, round]))
        .collect();
    assert_eq!(
        engine
            .columnar_scan("trades", engine.snapshot())
            .expect("scan"),
        expected,
        "trades of {:?}",
        engine.namespace()
    );
}

/// Wait until the background compaction folded runs of the last pile: its
/// rounds overlap, so all of them left in L0 are at least one run a round,
/// whatever was there before. Then the table reads the pile's last round.
#[cfg(feature = "columnar")]
fn compacted_trades(engine: &StorageEngine, tag: u8, last: u8) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while l0_runs(engine) >= usize::from(PILE_ROUNDS) {
        assert!(
            std::time::Instant::now() < deadline,
            "trades of {:?} was never compacted: {} runs in L0",
            engine.namespace(),
            l0_runs(engine)
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_trades_round(engine, tag, last);
}

/// The two write-pressure families every table has a series of.
#[cfg(feature = "columnar")]
const TABLE_FAMILIES: [&str; 2] = [
    "coordinode_storage_table_backpressure_tier",
    "coordinode_storage_table_compaction_debt_bytes",
];

/// The start of `engine`'s `trades` series in `family`: its namespace and
/// table labels.
#[cfg(feature = "columnar")]
fn trades_series(engine: &StorageEngine, family: &str) -> String {
    format!(
        "{family}{{namespace=\"{}\",table=\"trades\"}} ",
        engine.namespace().as_raw()
    )
}

/// Whether `out` holds a series of `engine`'s `trades` in every family.
#[cfg(feature = "columnar")]
fn has_trades_series(out: &str, engine: &StorageEngine) -> bool {
    TABLE_FAMILIES
        .iter()
        .all(|family| out.contains(&trades_series(engine, family)))
}

/// Whether `out` holds a series of `engine`'s `trades` in any family.
#[cfg(feature = "columnar")]
fn has_any_trades_series(out: &str, engine: &StorageEngine) -> bool {
    TABLE_FAMILIES
        .iter()
        .any(|family| out.contains(&trades_series(engine, family)))
}

/// The write-pressure series of every table now, as an operator scrapes them.
#[cfg(feature = "columnar")]
fn table_series(engine: &StorageEngine) -> String {
    let mut out = String::new();
    engine.table_metrics().render(&mut out);
    out
}

/// Wait until `done` holds of the series, which the compaction monitor sets
/// once it judges a flushed table.
#[cfg(feature = "columnar")]
fn series_until(engine: &StorageEngine, what: &str, done: impl Fn(&str) -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done(&table_series(engine)) {
        assert!(
            std::time::Instant::now() < deadline,
            "{what}: {}",
            table_series(engine)
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Two `STORAGE COLUMNAR` tables of one name in two namespaces are each
/// compacted in the background and each get series of their own in both
/// families, labelled by namespace and table. The compaction monitor and the
/// series kept a table by its name alone: one of the two was never compacted
/// and they shared one series.
#[cfg(feature = "columnar")]
#[test]
fn columnar_tables_of_one_name_are_each_compacted_with_their_own_series() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    // Both tables live before either is piled: the monitors see two tables
    // of the name from their first pass.
    for engine in [&a, &b] {
        drop(
            engine
                .create_columnar_table("trades")
                .expect("create trades"),
        );
    }
    pile_trades(&a, &oracle, b'a', 0);
    pile_trades(&b, &oracle, b'b', 0);
    compacted_trades(&a, b'a', PILE_ROUNDS - 1);
    compacted_trades(&b, b'b', PILE_ROUNDS - 1);
    series_until(&a, "each table's series under its namespace", |out| {
        has_trades_series(out, &a) && has_trades_series(out, &b)
    });
}

/// Dropping one of two `STORAGE COLUMNAR` tables of one name leaves the
/// other's series and its compaction going; the table created again under
/// the name is compacted afresh and gets series of its own beside the
/// other's. The series were kept by the table's name alone, so the drop of
/// one took the other's away.
#[cfg(feature = "columnar")]
#[test]
fn a_columnar_table_dropped_leaves_its_namesake_alone() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    pile_trades(&b, &oracle, b'b', 0);
    compacted_trades(&b, b'b', PILE_ROUNDS - 1);
    pile_trades(&a, &oracle, b'a', 0);
    compacted_trades(&a, b'a', PILE_ROUNDS - 1);
    series_until(&a, "both tables' series", |out| {
        has_trades_series(out, &a) && has_trades_series(out, &b)
    });

    a.drop_columnar_table("trades").expect("drop a's trades");
    let out = table_series(&b);
    assert!(
        has_trades_series(&out, &b) && !has_any_trades_series(&out, &a),
        "b's series alone stays: {out}"
    );

    // The table created again reads nothing of the dropped one, on any level.
    drop(
        a.create_columnar_table("trades")
            .expect("create a's trades again"),
    );
    assert_eq!(
        a.columnar_scan("trades", a.snapshot()).expect("scan a"),
        Vec::new(),
        "the table created again starts empty"
    );
    // The table created again is compacted as a new tree, and b's goes on
    // compacting new runs of its own.
    pile_trades(&a, &oracle, b'c', 0);
    compacted_trades(&a, b'c', PILE_ROUNDS - 1);
    // b kept every row through a's drop and creation, read before it is
    // written again: a new pile over all its keys would hide a loss.
    assert_trades_round(&b, b'b', PILE_ROUNDS - 1);
    pile_trades(&b, &oracle, b'b', PILE_ROUNDS);
    compacted_trades(&b, b'b', 2 * PILE_ROUNDS - 1);
    series_until(&b, "both tables' series again", |out| {
        has_trades_series(out, &a) && has_trades_series(out, &b)
    });
}

/// Namespaces `a` and `b` of one deployment, each with a `trades` of its own
/// rows whose series in both families show.
#[cfg(feature = "columnar")]
struct Namesakes {
    deployment: Arc<Deployment>,
    a: NamespaceId,
    /// The start of each series of a's `trades`.
    a_series: [String; 2],
    a_dir: std::path::PathBuf,
    b: StorageEngine,
}

#[cfg(feature = "columnar")]
impl Namesakes {
    fn open(dir: &TempDir) -> Self {
        let (deployment, oracle) = open_deployment(&durable_cfg(dir));
        let a = deployment
            .engine(deployment.create_namespace("a").expect("a"))
            .expect("bind a");
        let b = deployment
            .engine(deployment.create_namespace("b").expect("b"))
            .expect("bind b");
        pile_trades(&a, &oracle, b'a', 0);
        pile_trades(&b, &oracle, b'b', 0);
        series_until(&b, "both tables' series", |out| {
            has_trades_series(out, &a) && has_trades_series(out, &b)
        });
        Self {
            a: a.namespace(),
            a_series: TABLE_FAMILIES.map(|family| trades_series(&a, family)),
            a_dir: dir.path().join(Scope::Namespace(a.namespace()).dir()),
            b,
            deployment,
        }
    }

    /// Assert both series of each namespace's `trades` show, as b's engine
    /// renders them.
    fn assert_both(&self, when: &str) {
        let out = table_series(&self.b);
        assert!(
            has_trades_series(&out, &self.b) && self.a_series.iter().all(|s| out.contains(s)),
            "{when}, both tables keep both series: {out}"
        );
    }

    /// Assert no series of a's `trades` shows and both of b's do.
    fn assert_b_alone(&self, when: &str) {
        let out = table_series(&self.b);
        assert!(
            has_trades_series(&out, &self.b) && !self.a_series.iter().any(|s| out.contains(s)),
            "{when}, b's series alone show: {out}"
        );
    }

    /// Assert a's files go and that b then still has its series and rows.
    fn assert_a_gone_and_b_whole(&self) {
        assert!(
            removed_once_closed(&self.a_dir),
            "the dropped namespace's files stay: {:?}",
            walk(&self.a_dir)
        );
        self.assert_b_alone("with a's files gone");
        assert_trades_round(&self.b, b'b', PILE_ROUNDS - 1);
    }
}

/// A dropped namespace's tables lose their series with the drop itself, its
/// trees still open behind it, and a monitor pass that listed them before the
/// drop brings none back. The other namespace's table of the name keeps its
/// series and rows. Bug prevented: the drop closed the trees and never
/// removed the series, which showed a dropped table for the engine's life.
#[cfg(feature = "columnar")]
#[test]
fn a_dropped_namespace_takes_its_tables_series_at_once() {
    use crate::engine::compaction::listed_pass::ListedPass;
    let dir = TempDir::new().expect("tmp");
    let namesakes = Namesakes::open(&dir);
    let deployment = &namesakes.deployment;
    let late = ListedPass::over(deployment.coordinator.sets().table_trees());

    deployment.hold_namespace_closes(true);
    deployment.drop_namespace("a").expect("drop a");
    namesakes.assert_b_alone("after the drop");
    assert_eq!(late.judge(), 2, "a's tree is still open to the late pass");
    namesakes.assert_b_alone("after the late pass");

    deployment.hold_namespace_closes(false);
    namesakes.assert_a_gone_and_b_whole();
    assert_eq!(late.judge(), 1, "a's tree stays open");
    namesakes.assert_b_alone("after a pass over the closed tree");
}

/// A live namespace closed for being idle keeps its tables' series, closed
/// and opened again; dropped while closed, it loses them with the drop. Bug
/// prevented: a drop that finds no open set closes nothing, so series
/// removed only with the trees' close would stay.
#[cfg(feature = "columnar")]
#[test]
fn an_idle_namespaces_series_stay_until_its_drop() {
    let dir = TempDir::new().expect("tmp");
    let namesakes = Namesakes::open(&dir);
    let deployment = &namesakes.deployment;

    close_idle(deployment, &[namesakes.a]);
    namesakes.assert_both("with a closed");
    let again = deployment.engine(namesakes.a).expect("a again");
    namesakes.assert_both("with a open again");
    assert_trades_round(&again, b'a', PILE_ROUNDS - 1);
    drop(again);
    close_idle(deployment, &[namesakes.a]);

    deployment.drop_namespace("a").expect("drop a");
    namesakes.assert_b_alone("after the drop");
    namesakes.assert_a_gone_and_b_whole();
}

/// A catalog replaced whole, as an installed snapshot replaces it, takes a
/// namespace it no longer holds live out although its set is closed for being
/// idle: its tables' series and its files go. Bug prevented: only open
/// namespaces were held against the new catalog.
#[cfg(feature = "columnar")]
#[test]
fn a_replaced_catalog_retires_an_idle_namespace_too() {
    use coordinode_core::namespace::{NamespaceState, namespace_record_key};
    let dir = TempDir::new().expect("tmp");
    let namesakes = Namesakes::open(&dir);
    let deployment = &namesakes.deployment;
    close_idle(deployment, &[namesakes.a]);

    // The record lands as a snapshot's rows do: no drop passes through here.
    let mut record = crate::engine::metadata::namespace_record(deployment, namesakes.a)
        .expect("catalog")
        .expect("a's record");
    record.state = NamespaceState::Dropping;
    namesakes
        .b
        .put(
            Partition::Deployment,
            &namespace_record_key(namesakes.a),
            &record.encode(),
        )
        .expect("the new catalog's record");
    namesakes.assert_both("before the catalog is adopted");
    deployment.adopt_catalog().expect("adopt");
    namesakes.assert_b_alone("after the catalog is adopted");
    namesakes.assert_a_gone_and_b_whole();
}

/// A checkpoint holds the rows of a namespace closed for being idle when it
/// was taken, its tables' included, beside those of an open one. The store
/// keeps no journal, so nothing but the copy's trees can hold them.
/// Bug prevented: the copy's catalog named the namespace live and its trees
/// were left out.
#[test]
fn a_checkpoint_holds_a_namespace_closed_when_it_was_taken() {
    let dir = TempDir::new().expect("tmp");
    let backups = TempDir::new().expect("tmp");
    let deployment = Deployment::open(&durable_cfg(&dir)).expect("open");
    let open = deployment
        .engine(deployment.create_namespace("open").expect("create open"))
        .expect("bind open");
    let closed_id = deployment
        .create_namespace("closed")
        .expect("create closed");
    open.put(Partition::Node, b"k", b"of-open").expect("put");
    {
        let closed = deployment.engine(closed_id).expect("bind closed");
        closed
            .put(Partition::Node, b"k", b"of-closed")
            .expect("put");
        #[cfg(feature = "columnar")]
        closed
            .columnar_insert(
                "t",
                b"row".to_vec(),
                b"of-closed".to_vec(),
                closed.next_seqno(),
            )
            .expect("row");
    }
    close_idle(&deployment, &[closed_id]);
    assert!(deployment.namespace_is_open(open.namespace()));

    let checkpoint = backups.path().join("checkpoint");
    deployment
        .create_checkpoint(&checkpoint)
        .expect("checkpoint");
    assert!(
        !checkpoint.join("oplog").exists(),
        "a journal in the copy could bring the rows back"
    );

    let copy = Deployment::open_checkpoint(&checkpoint).expect("open the checkpoint");
    assert_eq!(copy.namespace_id("closed").expect("closed"), closed_id);
    let of_open = copy.engine(open.namespace()).expect("bind open");
    assert_eq!(node(&of_open, b"k").as_deref(), Some(&b"of-open"[..]));
    let of_closed = copy.engine(closed_id).expect("bind closed");
    assert_eq!(
        node(&of_closed, b"k").as_deref(),
        Some(&b"of-closed"[..]),
        "the closed namespace's rows are not in the copy"
    );
    #[cfg(feature = "columnar")]
    assert_eq!(
        of_closed
            .columnar_scan("t", of_closed.snapshot())
            .expect("scan"),
        vec![(b"row".to_vec(), b"of-closed".to_vec())],
        "the closed namespace's table is not in the copy"
    );
}

/// A table rebuilt from a checkpoint takes the checkpoint's copy of its own
/// namespace's table and replays only its own namespace's journalled rows,
/// though a table of the same name in another namespace was written all
/// along.
#[cfg(feature = "columnar")]
#[test]
fn a_table_rebuild_takes_only_its_own_namespaces_rows() {
    let dir = TempDir::new().expect("tmp");
    let backups = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let row = |engine: &StorageEngine, key: &[u8], value: &[u8]| {
        engine
            .columnar_insert("t", key.to_vec(), value.to_vec(), oracle.next().as_raw())
            .expect("row");
    };
    row(&a, b"k", b"of-a");
    row(&b, b"k", b"of-b");
    let checkpoint = backups.path().join("checkpoint");
    deployment
        .create_checkpoint(&checkpoint)
        .expect("checkpoint");
    row(&a, b"later-a", b"1");
    row(&b, b"later-b", b"1");
    let from = deployment
        .checkpoint_replay_floor(&checkpoint)
        .expect("floor");
    let suffix = deployment
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");

    let rebuilt = b
        .repair_table_from_checkpoint(&checkpoint, &suffix, "t", &[])
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    assert_eq!(
        b.columnar_scan("t", b.snapshot()).expect("scan b"),
        vec![
            (b"k".to_vec(), b"of-b".to_vec()),
            (b"later-b".to_vec(), b"1".to_vec())
        ],
        "the rebuilt table holds another namespace's rows"
    );
    assert_eq!(
        a.columnar_scan("t", a.snapshot()).expect("scan a"),
        vec![
            (b"k".to_vec(), b"of-a".to_vec()),
            (b"later-a".to_vec(), b"1".to_vec())
        ],
        "the rebuild touched another namespace's table"
    );
}

/// A partition rebuilt from a checkpoint takes the checkpoint's copy of its
/// own namespace's tree and replays only its own namespace's journalled
/// writes, though another namespace wrote the same keys all along.
#[test]
fn a_partition_rebuild_takes_only_its_own_namespaces_rows() {
    let dir = TempDir::new().expect("tmp");
    let backups = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    commit(&a, &oracle, vec![put(b"k", b"of-a")]);
    commit(&b, &oracle, vec![put(b"k", b"of-b")]);
    let checkpoint = backups.path().join("checkpoint");
    deployment
        .create_checkpoint(&checkpoint)
        .expect("checkpoint");
    commit(&a, &oracle, vec![put(b"later", b"a")]);
    commit(&b, &oracle, vec![put(b"later", b"b")]);
    let from = deployment
        .checkpoint_replay_floor(&checkpoint)
        .expect("floor");
    let suffix = deployment
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");

    let rebuilt = b
        .repair_partition_from_checkpoint(&checkpoint, &suffix, Partition::Node)
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b"[..]));
    assert_eq!(node(&b, b"later").as_deref(), Some(&b"b"[..]));
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
    assert_eq!(node(&a, b"later").as_deref(), Some(&b"a"[..]));
}

/// Lost key ranges rebuilt from a checkpoint come from the checkpoint's copy
/// of the same namespace, and only that namespace's journalled writes are
/// replayed into them, though another namespace wrote the same keys.
#[test]
fn a_range_rebuild_takes_only_its_own_namespaces_rows() {
    let dir = TempDir::new().expect("tmp");
    let backups = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    commit(&a, &oracle, vec![put(b"k", b"of-a")]);
    commit(&b, &oracle, vec![put(b"k", b"of-b")]);
    let checkpoint = backups.path().join("checkpoint");
    deployment
        .create_checkpoint(&checkpoint)
        .expect("checkpoint");
    commit(&a, &oracle, vec![put(b"later", b"a")]);
    commit(&b, &oracle, vec![put(b"later", b"b")]);
    let from = deployment
        .checkpoint_replay_floor(&checkpoint)
        .expect("floor");
    let suffix = deployment
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");

    let lost = [(b"a".to_vec(), b"z".to_vec())];
    let rebuilt = b
        .repair_partition_ranges_from_checkpoint(&checkpoint, &suffix, Partition::Node, &lost)
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b"[..]));
    assert_eq!(node(&b, b"later").as_deref(), Some(&b"b"[..]));
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
    assert_eq!(node(&a, b"later").as_deref(), Some(&b"a"[..]));
}

/// A repair holds its own namespace's tree only: the same partition of
/// another namespace can be repaired meanwhile, and neither shows the other
/// under repair.
#[test]
fn a_repair_holds_only_its_own_namespaces_tree() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let a_node = a.tree_id(Partition::Node);
    let b_node = b.tree_id(Partition::Node);

    let held = deployment.enter_repair(b_node).expect("repair of b");
    assert!(deployment.is_under_repair(b_node));
    assert!(
        !deployment.is_under_repair(a_node),
        "a's tree shows b's repair"
    );
    let other = deployment
        .enter_repair(a_node)
        .expect("a's tree is refused while b's is repaired");
    assert!(
        deployment.enter_repair(b_node).is_err(),
        "a second repair of b's tree ran"
    );
    drop((held, other));
}

/// A rebuild cut short leaves its own namespace's tree owed across a reopen,
/// and only that one: the same partition of another namespace is not owed.
#[test]
fn a_rebuild_cut_short_stays_owed_by_its_own_namespaces_tree() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let b_node = {
        let (deployment, oracle) = open_deployment(&config);
        let a = deployment
            .engine(deployment.create_namespace("a").expect("a"))
            .expect("bind a");
        let b = deployment
            .engine(deployment.create_namespace("b").expect("b"))
            .expect("bind b");
        commit(&a, &oracle, vec![put(b"k", b"a")]);
        commit(&b, &oracle, vec![put(b"k", b"b")]);
        let b_node = b.tree_id(Partition::Node);
        assert!(
            b.clear_partition_with(
                Partition::Node,
                b.tree(Partition::Node).expect("tree"),
                || { Err(StorageError::Io("cut short".into())) }
            )
            .is_err()
        );
        b_node
    };
    let (deployment, _) = open_deployment(&config);
    assert_eq!(deployment.pending_rebuilds().expect("intents"), [b_node]);
    let a = deployment.engine_named("a").expect("a");
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"a"[..]));
}

/// The tiered cache keeps each namespace's values apart: a value one
/// namespace read into the cache is never served to another reading the same
/// key, and a write in one namespace leaves the other's cached value served.
#[test]
fn the_tiered_cache_keeps_namespaces_apart() {
    let dir = TempDir::new().expect("tmp");
    let cache_dir = TempDir::new().expect("tmp");
    let mut config = durable_cfg(&dir);
    config.cache = crate::cache::config::TieredCacheConfig {
        layers: vec![crate::cache::config::CacheLayerConfig {
            path: cache_dir.path().join("layer0.cache"),
            max_bytes: 1 << 20,
            max_entries: 1000,
            compaction_threshold: 0.5,
        }],
        compaction_interval_secs: 0,
        ..Default::default()
    };
    let (deployment, oracle) = open_deployment(&config);
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    commit(&a, &oracle, vec![put(b"k", b"of-a")]);
    commit(&b, &oracle, vec![put(b"k", b"of-b")]);

    // a's read fills the cache; b's read of the same key is b's own row.
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b"[..]));
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));

    commit(&b, &oracle, vec![put(b"k", b"of-b-2")]);
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"of-b-2"[..]));
    assert_eq!(node(&a, b"k").as_deref(), Some(&b"of-a"[..]));
    let values = a.multi_get(Partition::Node, &[b"k"]).expect("multi get");
    assert_eq!(values[0].as_deref(), Some(&b"of-a"[..]));
}

/// A tap on one namespace's partition sees that namespace's writes only:
/// another namespace's writes and range deletes to the same partition reach
/// it neither as keys nor as a replacement.
#[test]
fn a_write_tap_sees_its_own_namespace_only() {
    use crate::engine::tap::Tapped;
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let (tap, _) = a.tap_writes(Partition::Node).expect("tap");

    commit(&b, &oracle, vec![put(b"of-b", b"1")]);
    b.put(Partition::Node, b"direct-b", b"1")
        .expect("direct put");
    assert_eq!(
        tap.take(),
        Tapped::Keys(Vec::new()),
        "a's tap took b's writes"
    );

    b.remove_range(Partition::Node, b"a", b"z")
        .expect("range delete");
    assert_eq!(
        tap.take(),
        Tapped::Keys(Vec::new()),
        "b's range delete replaced a's tap"
    );

    commit(&a, &oracle, vec![put(b"of-a", b"1")]);
    assert_eq!(tap.take(), Tapped::Keys(vec![b"of-a".to_vec()]));
}

/// A follower of one namespace's applied commits hears of that namespace's
/// keys only: another namespace's commit to the same partition queues it no
/// event, and its own commit queues one with its own key.
#[test]
fn an_applied_feed_reports_its_own_namespace_only() {
    use crate::engine::applied::AppliedEvent;
    let dir = TempDir::new().expect("tmp");
    let (deployment, oracle) = open_deployment(&durable_cfg(&dir));
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let feed = a.subscribe_applied(Partition::Node, 16);

    commit(&b, &oracle, vec![put(b"of-b", b"1")]);
    assert_eq!(feed.try_next(), None, "a's feed heard of b's commit");

    commit(&a, &oracle, vec![put(b"of-a", b"1")]);
    match feed.try_next() {
        Some(AppliedEvent::Keys { keys, .. }) => assert_eq!(&*keys, &[b"of-a".to_vec()]),
        other => panic!("a's own commit was not reported: {other:?}"),
    }
}

/// A name a live namespace holds, or one no namespace may have, is refused
/// and changes nothing.
#[test]
fn a_taken_or_invalid_name_is_refused() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let a = deployment.create_namespace("a").expect("a");
    for name in ["a", "A", "", "with space"] {
        assert!(
            matches!(
                deployment.create_namespace(name),
                Err(StorageError::NamespaceRefused { .. })
            ),
            "{name:?} was not refused"
        );
    }
    assert_eq!(
        deployment.live_namespaces().expect("catalog"),
        vec![(a, "a".to_owned())]
    );
}

/// A store opened as a store of one namespace: a fresh one creates its
/// default once, a reopen binds the same one, one holding several asks which,
/// and one whose namespaces were dropped gets none back.
#[test]
fn a_store_of_one_namespace_creates_its_default_once() {
    let dir = TempDir::new().expect("tmp");
    let config = durable_cfg(&dir);
    let first = {
        let engine =
            StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new())).expect("fresh");
        engine.namespace()
    };
    // The namespace tests build units and paths for before holding the
    // store's engine is the one a fresh store creates.
    assert_eq!(first, crate::engine::scope::STORE_NAMESPACE);
    {
        let (deployment, _) = open_deployment(&config);
        assert_eq!(
            deployment.live_namespaces().expect("catalog"),
            vec![(first, DEFAULT_NAMESPACE.to_owned())]
        );
        assert_eq!(deployment.single_store().expect("bind").namespace(), first);
        deployment.create_namespace("other").expect("other");
        assert!(matches!(
            deployment.single_store(),
            Err(StorageError::SeveralNamespaces { .. })
        ));
        deployment.drop_namespace("other").expect("drop other");
        deployment
            .drop_namespace(DEFAULT_NAMESPACE)
            .expect("drop default");
    }
    assert!(matches!(
        StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new())),
        Err(StorageError::NoNamespace { .. })
    ));
}

/// Rows a unit carries for a namespace dropped before it applies are left
/// out, the unit's other rows applied: nothing of the namespace is kept, and
/// a replay of the unit after a crash does the same.
#[test]
fn rows_of_a_dropped_namespace_are_left_out_on_apply_and_replay() {
    let store = Crashable::new();
    let (a_id, b_id) = {
        let (deployment, oracle) = open_deployment(&store.config);
        let a_id = deployment.create_namespace("a").expect("a");
        let b_id = deployment.create_namespace("b").expect("b");
        deployment.drop_namespace("a").expect("drop a");
        let mut unit = in_namespace(a_id, [put(b"k", b"late")]);
        unit.extend(in_namespace(b_id, [put(b"k", b"b")]));
        deployment
            .commit_journaled(&unit, oracle.next().as_raw())
            .expect("commit");
        {
            let b = deployment.engine(b_id).expect("b");
            assert_eq!(node(&b, b"k").as_deref(), Some(&b"b"[..]));
        }
        store.crash(deployment);
        (a_id, b_id)
    };
    let (deployment, _) = open_deployment(&store.config);
    assert!(matches!(
        deployment.engine(a_id),
        Err(StorageError::UnknownNamespace { .. })
    ));
    assert!(removed_once_closed(
        &store.dir.path().join(Scope::Namespace(a_id).dir())
    ));
    let b = deployment.engine(b_id).expect("b after the crash");
    assert_eq!(node(&b, b"k").as_deref(), Some(&b"b"[..]));
}

/// A store that created a namespace, even an empty one, or dropped it again,
/// has a history of its own a group it joins would have to lose: only a
/// store that never created one is free to join. Without the check an empty
/// `default` passed as nothing, and the joiner's catalog was overwritten.
#[test]
fn a_created_namespace_is_local_state_even_empty() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    assert!(
        !deployment
            .holds_local_state()
            .expect("read the fresh store"),
        "a store that never created a namespace holds nothing of its own"
    );

    deployment.create_namespace("scratch").expect("create");
    assert!(
        !deployment.holds_user_data().expect("read"),
        "an empty namespace holds no data"
    );
    assert!(
        deployment.holds_local_state().expect("read"),
        "an empty namespace is still the store's own"
    );

    deployment.drop_namespace("scratch").expect("drop");
    assert!(
        deployment.holds_local_state().expect("read"),
        "a namespace dropped here was still created here"
    );
}

/// A member that joins a group opens with no namespace: its engine reaches
/// the deployment's records at once and binds to the namespace its group's
/// catalog brings on its first use after that.
#[test]
fn a_member_engine_binds_to_the_namespace_its_catalog_brings() {
    let dir = TempDir::new().expect("tmp");
    let (deployment, _) = open_deployment(&durable_cfg(&dir));
    let member = deployment.member_engine();
    assert!(
        deployment.live_namespaces().expect("catalog").is_empty(),
        "a member's engine creates no namespace"
    );
    member
        .put(Partition::Deployment, b"raft:sm:applied", b"1")
        .expect("the deployment's records need no namespace");
    assert!(matches!(
        member.get(Partition::Node, b"k"),
        Err(StorageError::NoNamespace { .. })
    ));

    // The catalog arrives: the next use binds to its one namespace.
    let id = deployment
        .create_namespace(DEFAULT_NAMESPACE)
        .expect("create");
    member.put(Partition::Node, b"k", b"v").expect("put");
    assert_eq!(member.namespace(), id);
    let named = deployment.engine(id).expect("engine");
    assert_eq!(node(&named, b"k").as_deref(), Some(&b"v"[..]));
}
