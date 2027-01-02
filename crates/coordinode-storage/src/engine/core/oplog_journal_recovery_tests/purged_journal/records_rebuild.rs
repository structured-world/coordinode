//! The deployment's records rebuilt from a checkpoint while the store runs:
//! a command acknowledged beside the rebuild is there after it, after the
//! purge of its journal entry and after a restart.

use std::path::PathBuf;
use std::sync::Arc;

use coordinode_core::txn::operation::{
    DEFAULT_ADMISSION_WINDOW, INTENT_DIGEST_LEN, ISSUER_ID_LEN, IntentDigest, IssuerId,
    OperationBinding, OperationCommand, OperationId, OperationOutcome,
};
use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
use coordinode_core::txn::write_concern::Journal;
use lsm_tree::fs::{Fault, FaultOp, FaultRule};

use super::super::PowerRig;
use super::{PURGES, Purge, Store, config_of};
use crate::engine::config::StorageConfig;
use crate::engine::core::Deployment;
use crate::engine::footprint::{Admit, Admitted};
use crate::engine::operations::operation_outcome;
use crate::engine::partition::Partition;
use crate::engine::rebuild::{CHECKPOINT_PREFIX, Rebuild, RebuildRefusal, checkpoint_root};
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::StorageError;

const ISSUER: IssuerId = IssuerId([0x5a; ISSUER_ID_LEN]);
const OPERATION: OperationId = OperationId {
    issuer: ISSUER,
    incarnation: 1,
    sequence: 1,
};
const BOUND_COUNTER: &[u8] = b"counter:bound";

/// What is committed beside the rebuild.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Change {
    Create,
    Drop,
    /// A write bound to a client operation: its outcome is a record too.
    Operation,
}

/// When it is committed.
#[derive(Debug, Clone, Copy, PartialEq)]
enum When {
    /// After the journal was read for the rebuild, before the rebuild starts.
    SinceTheRead,
    /// Once the rebuild read the rows it keeps, before it clears the tree.
    BeforeTheClear,
}

/// One more on [`BOUND_COUNTER`], as the attempt `attempt` of [`OPERATION`].
fn bound_increment(store: &Store, namespace: NamespaceId, attempt: u64) {
    let add = Mutation::Merge {
        partition: PartitionId::Counter,
        key: BOUND_COUNTER.to_vec(),
        operand: crate::engine::merge::encode_counter_delta(1),
    };
    let bind = Mutation::Operation(OperationCommand::Bind(OperationBinding {
        op: OPERATION,
        intent: IntentDigest([7; INTENT_DIGEST_LEN]),
        attempt,
    }));
    store
        .deployment
        .commit_logged(
            &in_namespace(namespace, [add, bind]),
            store.oracle.next().as_raw(),
            Journal::Journal,
        )
        .expect("commit the operation");
}

impl Change {
    fn commit(self, store: &Store, busy: NamespaceId) {
        match self {
            Self::Create => drop(store.create("late")),
            Self::Drop => drop(store.deployment.drop_namespace("doomed").expect("drop")),
            Self::Operation => bound_increment(store, busy, 1),
        }
    }

    /// Whether the lock this change is decided under is held.
    fn is_held_off(self, store: &Store) -> bool {
        match self {
            Self::Create | Self::Drop => store.deployment.metadata_decisions.is_locked(),
            Self::Operation => store.deployment.operation_decisions.is_locked(&ISSUER),
        }
    }

    fn assert_in_force(self, store: &Store, busy: NamespaceId, case: &str) {
        let late = store.deployment.namespace_id("late");
        let doomed = store.deployment.namespace_id("doomed");
        let absent =
            |found: &Result<_, _>| matches!(found, Err(StorageError::NoSuchNamespace { .. }));
        assert_eq!(late.is_ok(), self == Self::Create, "{case}: {late:?}");
        assert!(late.is_ok() || absent(&late), "{case}: {late:?}");
        assert_eq!(doomed.is_ok(), self != Self::Drop, "{case}: {doomed:?}");
        assert!(doomed.is_ok() || absent(&doomed), "{case}: {doomed:?}");
        let outcome = operation_outcome(&store.deployment, &OPERATION).expect("outcome");
        if self == Self::Operation {
            assert!(
                matches!(outcome, OperationOutcome::Committed { attempt: 1, .. }),
                "{case}: {outcome:?}"
            );
            // A client that retries it is not counted twice.
            bound_increment(store, busy, 2);
            let engine = store.deployment.engine(busy).expect("bind");
            let counted = engine.get(Partition::Counter, BOUND_COUNTER).expect("get");
            assert_eq!(
                counted.as_deref(),
                Some(1i64.to_le_bytes().as_slice()),
                "{case}"
            );
        } else {
            assert_eq!(outcome, OperationOutcome::Unknown, "{case}");
        }
    }
}

/// Take a checkpoint of `store`, the `at`-th of the test.
pub(super) fn checkpoint(store: &Store, root: &std::path::Path, at: u32) -> PathBuf {
    let target = checkpoint_root(root).join(format!("{CHECKPOINT_PREFIX}{at:020}"));
    let written = store
        .deployment
        .create_rebuild_base(usize::MAX)
        .expect("checkpoint");
    assert_eq!(written, target);
    target
}

/// Commit `change` beside a rebuild of the records at `when`: it is in force
/// after the rebuild, and after a power cut that follows the purge of its
/// journal entry.
fn a_change_outlives_the_rebuild(change: Change, when: When, purge: Purge) {
    let case = format!("{change:?}, {when:?}, {purge:?}");
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, &case);
    let (busy, doomed) = (store.create("busy"), store.create("doomed"));
    store.write(doomed, &["d"]);
    let enroll = Mutation::Operation(OperationCommand::Enroll {
        issuer: ISSUER,
        incarnation: 1,
        window: DEFAULT_ADMISSION_WINDOW,
    });
    store
        .deployment
        .commit_logged(&[enroll], store.oracle.next().as_raw(), Journal::Journal)
        .expect("enroll");
    let base = checkpoint(&store, &root, 0);
    store.write(busy, &["a"]);

    let engine = store.deployment.engine(busy).expect("bind");
    let floor = engine.checkpoint_replay_floor(&base).expect("floor");
    let since = engine
        .oplog_read_since(floor)
        .expect("read the journal")
        .expect("a journal");
    let inside = || Store {
        deployment: Arc::clone(&store.deployment),
        oracle: Arc::clone(&store.oracle),
    };
    let writer = match when {
        When::SinceTheRead => {
            change.commit(&store, busy);
            None
        }
        When::BeforeTheClear => {
            let (start, started) = std::sync::mpsc::channel();
            let (done, finished) = std::sync::mpsc::channel();
            let (writing, watched) = (inside(), inside());
            *store.deployment.on_rows_kept.lock() = Some(Box::new(move || {
                let held_off = change.is_held_off(&watched);
                start.send(()).expect("the writer waits");
                // A change the rebuild does not hold off is acknowledged
                // here, inside the window; one it does waits for its end.
                if !held_off {
                    finished.recv().expect("the change");
                }
            }));
            Some(std::thread::spawn(move || {
                started.recv().expect("the rebuild kept its rows");
                change.commit(&writing, busy);
                // Nobody listens where the rebuild held the change off.
                let _heard = done.send(()).is_ok();
            }))
        }
    };
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &since, Partition::Deployment)
        .expect("rebuild");
    assert!(
        matches!(rebuilt, Rebuild::Rebuilt { .. }),
        "{case}: {rebuilt:?}"
    );
    if let Some(writer) = writer {
        writer.join().expect("the change is acknowledged");
    }
    drop(engine);
    change.assert_in_force(&store, busy, &case);
    let (_, past_change) = store.journal();
    if change == Change::Create {
        let late = store.deployment.namespace_id("late").expect("late");
        store.write(late, &["l"]);
    }

    // The next checkpoint lets go of what the first one had the journal keep.
    store.write(busy, &["b", "c", "e", "f"]);
    checkpoint(&store, &root, 1);
    store.write(busy, &["g", "h"]);
    store.try_purge(purge).expect("purge");
    let (first, _) = store.journal();
    assert!(first >= past_change, "{case}: {first} of {past_change}");
    rig.cut(store.deployment);

    let store = Store::open(&config, &case);
    change.assert_in_force(&store, busy, &case);
    store.assert_holds(busy, &["a", "b", "c", "e", "f", "g", "h"], &case);
    if change == Change::Create {
        let late = store.deployment.namespace_id("late").expect("late");
        store.assert_holds(late, &["l"], &case);
    }
    if change != Change::Drop {
        store.assert_holds(doomed, &["d"], &case);
    }
    rig.cut(store.deployment);
}

// The two moments are separate tests: a change made since the read can be
// refused before the rebuild starts, one made before the clear is lost by it.

#[test]
fn a_namespace_created_since_the_read_of_a_records_rebuild_stays() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Create, When::SinceTheRead, purge);
    }
}

#[test]
fn a_namespace_created_before_the_clear_of_a_records_rebuild_stays() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Create, When::BeforeTheClear, purge);
    }
}

#[test]
fn a_namespace_dropped_since_the_read_of_a_records_rebuild_stays_dropped() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Drop, When::SinceTheRead, purge);
    }
}

#[test]
fn a_namespace_dropped_before_the_clear_of_a_records_rebuild_stays_dropped() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Drop, When::BeforeTheClear, purge);
    }
}

/// Without its record the operation would read as unknown, and the client's
/// retry of it would apply a second time.
#[test]
fn an_operation_committed_since_the_read_of_a_records_rebuild_counts_once() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Operation, When::SinceTheRead, purge);
    }
}

#[test]
fn an_operation_committed_before_the_clear_of_a_records_rebuild_counts_once() {
    for purge in PURGES {
        a_change_outlives_the_rebuild(Change::Operation, When::BeforeTheClear, purge);
    }
}

/// What a reader without a lock finds of the catalog: the namespace of a name,
/// and how many the catalog lists.
fn read_catalog(deployment: &crate::engine::core::Deployment) -> (Option<NamespaceId>, usize) {
    let named = crate::engine::metadata::namespace_by_name(deployment, "busy").expect("by name");
    let listed = deployment
        .system_prefix_scan(
            Partition::Deployment,
            coordinode_core::namespace::NAMESPACE_RECORD_PREFIX,
        )
        .expect("scan");
    let listed = listed.map(|row| row.into_inner().expect("a record"));
    (named, listed.count())
}

/// The catalog is read without a lock, so a namespace that exists is found at
/// every step of the rebuild: once its rows are kept, and once the tree is
/// changed. A drop of it that met the gap was answered as if it was done.
#[test]
fn a_records_rebuild_never_shows_a_namespace_missing() {
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let (busy, _other) = (store.create("busy"), store.create("other"));
    let before = read_catalog(&store.deployment);
    assert_eq!(before.0, Some(busy));
    let base = checkpoint(&store, &root, 0);

    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let look = |step: &'static str| {
        let (deployment, seen) = (Arc::clone(&store.deployment), Arc::clone(&seen));
        Box::new(move || seen.lock().push((step, read_catalog(&deployment))))
    };
    *store.deployment.on_rows_kept.lock() = Some(look("rows kept"));
    store
        .deployment
        .set_rebuild_cleared_hook(Some(look("tree changed")));
    let engine = store.deployment.engine(busy).expect("bind");
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("rebuild");
    // The hook holds the store.
    store.deployment.set_rebuild_cleared_hook(None);
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    assert_eq!(
        *seen.lock(),
        [("rows kept", before), ("tree changed", before)]
    );
    assert_eq!(read_catalog(&store.deployment), before, "after it");
    drop(engine);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    assert_eq!(read_catalog(&store.deployment), before, "reopened");
    rig.cut(store.deployment);
}

/// A read that took its moment before the records were replaced and reached
/// the tree after is answered from the new ones; one asked for that very
/// moment is refused, not told the namespace does not exist.
#[test]
fn a_read_begun_before_the_records_were_replaced_is_answered() {
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    let base = checkpoint(&store, &root, 0);
    let engine = store.deployment.engine(busy).expect("bind");
    let taken = store.deployment.current_seqno();
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");

    let name = coordinode_core::namespace::namespace_name_key("busy");
    let asked = std::cell::RefCell::new(Vec::new());
    // The first moment asked for is the one taken before the rebuild.
    let read = store
        .deployment
        .read_system_from(Partition::Deployment, taken, |tree, now| {
            use lsm_tree::AbstractTree as _;
            asked.borrow_mut().push(now);
            match tree.get(&name, now) {
                Err(lsm_tree::Error::SnapshotBelowRetention { .. }) => Ok(None),
                read => Ok(Some(read?)),
            }
        })
        .expect("read");
    assert!(read.is_some(), "the namespace's name is gone");
    let asked = asked.into_inner();
    assert!(
        matches!(asked.as_slice(), [first, second] if *first == taken && *second > taken),
        "asked at {asked:?}, taken {taken}"
    );
    let at_it = store
        .deployment
        .system_snapshot_get(&taken, Partition::Deployment, &name);
    assert!(
        matches!(
            at_it,
            Err(StorageError::SnapshotOutsideRetention { snapshot, watermark })
                if snapshot == taken && watermark > taken
        ),
        "{at_it:?}"
    );
    drop(engine);
    rig.cut(store.deployment);
}

/// A rebuild that fails while the new records are written leaves the old ones
/// serving, and stays owed: the next open finishes it.
#[test]
fn a_records_rebuild_cut_before_the_replacement_changes_nothing() {
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    store.write(busy, &["a"]);
    let base = checkpoint(&store, &root, 0);
    let late = store.create("late");
    let before = read_catalog(&store.deployment);
    let records = TreeId::system(Partition::Deployment);
    let tables = config.endpoints[0].path.join(records.dir());

    let faults = Arc::clone(&rig.faults);
    let under = tables.display().to_string();
    *store.deployment.on_rows_kept.lock() = Some(Box::new(move || {
        faults.arm(
            FaultRule::new(FaultOp::Open, Fault::Error(lsm_tree::io::ErrorKind::Other))
                .on_path(under),
        );
    }));
    let engine = store.deployment.engine(busy).expect("bind");
    let since = engine
        .oplog_read_since(engine.checkpoint_replay_floor(&base).expect("floor"))
        .expect("read the journal")
        .expect("a journal");
    let failed = engine.repair_partition_from_checkpoint(&base, &since, Partition::Deployment);
    rig.faults.clear();
    assert!(failed.is_err(), "{failed:?}");
    assert_eq!(read_catalog(&store.deployment), before, "after the failure");
    assert_eq!(store.deployment.namespace_id("late").expect("late"), late);
    assert!(
        store
            .deployment
            .pending_rebuilds()
            .expect("intents")
            .contains(&records),
        "the rebuild is owed no more"
    );
    drop(engine);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    assert_eq!(read_catalog(&store.deployment), before, "reopened");
    store.assert_holds(busy, &["a"], "reopened");
    rig.cut(store.deployment);
}

/// A repair of one range of the records cut short is finished by the next
/// open. Its intent holds none of the store's own records: they were not
/// touched, and that open reads them in the tree.
#[test]
fn a_range_repair_of_the_records_cut_short_is_finished_by_the_next_open() {
    use lsm_tree::AbstractTree as _;
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    store.write(busy, &["a"]);
    let base = checkpoint(&store, &root, 0);
    store.create("late");
    let before = read_catalog(&store.deployment);
    let records = TreeId::system(Partition::Deployment);
    let engine = store.deployment.engine(busy).expect("bind");
    // A record whose removal was lost, for the repair to take out. In a table
    // on disk: from memory alone the cut would take it, repair or none.
    let back = b"catalog:back";
    let tree = engine.tree(Partition::Deployment).expect("the records");
    tree.insert(
        &back[..],
        crate::engine::revision::stored(Partition::Deployment, back, b"old", 1).expect("stored"),
        engine.next_seqno(),
    );
    engine.persist().expect("persist");
    let on_disk = tree.current_version().iter_tables().any(|table| {
        table
            .iter()
            .any(|row| row.expect("read a row").key.user_key[..] == back[..])
    });
    assert!(on_disk, "the record is in no table");

    let faults = Arc::clone(&rig.faults);
    let under = root.join(records.dir()).display().to_string();
    *store.deployment.on_rows_kept.lock() = Some(Box::new(move || {
        faults.arm(
            FaultRule::new(FaultOp::Open, Fault::Error(lsm_tree::io::ErrorKind::Other))
                .on_path(under),
        );
    }));
    let since = engine
        .oplog_read_since(engine.checkpoint_replay_floor(&base).expect("floor"))
        .expect("read the journal")
        .expect("a journal");
    let lost = [(b"catalog:a".to_vec(), b"catalog:z".to_vec())];
    let failed =
        engine.repair_partition_ranges_from_checkpoint(&base, &since, Partition::Deployment, &lost);
    rig.faults.clear();
    assert!(failed.is_err(), "{failed:?}");
    assert_eq!(read_catalog(&store.deployment), before, "after the failure");
    assert_eq!(
        store.deployment.pending_rebuilds().expect("intents"),
        [records],
        "what is owed after the failure"
    );
    assert!(
        crate::engine::core::keeps_no_rows(&root, records).expect("the intent"),
        "the intent copies records the repair does not touch"
    );
    drop(engine);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    assert_eq!(read_catalog(&store.deployment), before, "reopened");
    store.assert_holds(busy, &["a"], "reopened");
    let engine = store.deployment.engine(busy).expect("bind");
    assert_eq!(
        engine
            .get(Partition::Deployment, back)
            .expect("read")
            .as_deref(),
        None,
        "the lost removal"
    );
    assert_eq!(
        store.deployment.pending_rebuilds().expect("intents"),
        [],
        "what is owed once the open has finished the repair"
    );
    drop(engine);
    rig.cut(store.deployment);
}

/// A checkpoint whose copy of the records is damaged is refused as a source:
/// the records stand as they were, no rebuild is owed, and nothing of the copy
/// stays in the store.
#[test]
fn a_records_rebuild_from_a_damaged_checkpoint_is_refused() {
    let rig = PowerRig::new();
    let config = config_of(&rig);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    let base = checkpoint(&store, &root, 0);
    let before = read_catalog(&store.deployment);
    let records = TreeId::system(Partition::Deployment);

    let tables = base.join(records.dir()).join("tables");
    let mut damaged = 0;
    for entry in std::fs::read_dir(&tables).expect("list the copy") {
        let path = entry.expect("entry").path();
        let mut bytes = std::fs::read(&path).expect("read a table");
        // Files made ahead of their tables are empty.
        if bytes.is_empty() {
            continue;
        }
        let len = bytes.len();
        for at in [len / 8, len / 4, len / 2] {
            bytes[at] ^= 0xff;
        }
        // Under a new inode: the checkpoint may share it with the live tree.
        std::fs::remove_file(&path).expect("unlink");
        std::fs::write(&path, &bytes).expect("write the damage");
        damaged += 1;
    }
    assert!(damaged > 0, "the copy holds no table");

    let engine = store.deployment.engine(busy).expect("bind");
    let refused = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("a refusal");
    assert!(
        matches!(refused, Rebuild::Refused(RebuildRefusal::CheckpointDamaged)),
        "{refused:?}"
    );
    assert_eq!(read_catalog(&store.deployment), before);
    let owed = store.deployment.pending_rebuilds().expect("intents");
    assert!(!owed.contains(&records), "{owed:?}");
    assert!(!root.join("deployment-source").exists(), "the copy stays");
    // Nothing holds a later command off.
    store.create("late");
    drop(engine);
    rig.cut(store.deployment);
}

/// Writes under way that were promised all the room `deployment` has.
fn promise_all_room(deployment: &Deployment) -> Vec<Admitted> {
    let promised = (0..=40)
        .rev()
        .filter_map(|bit| deployment.footprints.admit(1 << bit, Admit::Recovery).ok())
        .collect();
    assert!(
        deployment.footprints.admit(1, Admit::Recovery).is_err(),
        "there is room left"
    );
    promised
}

/// A store with a hard limit, its one namespace holding the row `a`, and a
/// checkpoint of it.
fn limited(rig: &PowerRig) -> (StorageConfig, Store, NamespaceId, PathBuf) {
    let mut config = config_of(rig);
    config.endpoints[0] = config.endpoints[0]
        .clone()
        .with_hard_limit_bytes(crate::engine::config::MIN_HARD_LIMIT_BYTES);
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    store.write(busy, &["a"]);
    let base = checkpoint(&store, &config.endpoints[0].path, 0);
    (config, store, busy, base)
}

/// The copy a rebuild is made from takes no room promised to a write already
/// let in: with all of it promised, the rebuild is refused before anything
/// changes, and runs once the room is back. Bug prevented: the copy was
/// charged into the promised room, and the rebuild failed further on.
#[test]
fn a_records_rebuild_leaves_the_room_promised_to_writes() {
    let rig = PowerRig::new();
    let (config, store, busy, base) = limited(&rig);
    let engine = store.deployment.engine(busy).expect("bind");
    let before = read_catalog(&store.deployment);

    // Nothing is left for a flush beside the rebuild: one may take promised
    // room, and the bytes below are to be the copy's alone.
    store.deployment.persist().expect("persist");
    let promised = promise_all_room(&store.deployment);
    let footprint = store.deployment.footprints.iter().next().expect("a limit");
    let admitted = footprint.admitted();
    let refused = engine.repair_partition_from_checkpoint(&base, &[], Partition::Deployment);
    match refused {
        Err(StorageError::CapacityExhausted {
            used_bytes,
            hard_limit_bytes,
            ..
        }) => assert!(
            used_bytes + admitted <= hard_limit_bytes,
            "{used_bytes} are taken and {admitted} promised of {hard_limit_bytes}"
        ),
        other => panic!("not refused for the room: {other:?}"),
    }
    assert_eq!(read_catalog(&store.deployment), before, "after the refusal");
    assert_eq!(
        store.deployment.pending_rebuilds().expect("intents"),
        [],
        "what is owed after the refusal"
    );
    let staged = config.endpoints[0].path.join("deployment-source");
    assert!(!staged.exists(), "the copy stays");

    drop(promised);
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("rebuild with the room back");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    drop(engine);
    store.write(busy, &["b"]);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    store.assert_holds(busy, &["a", "b"], "reopen");
    rig.cut(store.deployment);
}

/// The rows a content tree found damaged is replaced with take no room
/// promised to a write already let in: with all of it promised, the repair is
/// refused, the tree reads as it did and its rebuild stays owed; it runs once
/// the room is back, and nothing is owed any more. Bug prevented: the new files grew into the promised room, and a
/// write let in before the repair found none for its journal entry.
#[test]
fn a_content_replacement_leaves_the_room_promised_to_writes() {
    const KEY: &[u8] = b"blob:aa";
    let rig = PowerRig::new();
    let (config, store, busy, _) = limited(&rig);
    let engine = store.deployment.engine(busy).expect("bind");
    let held = vec![7u8; 64 * 1024];
    engine.put(Partition::Blob, KEY, &held).expect("put");
    let replace = || {
        engine.repair_content(Partition::Blob, None, true, |writer| {
            writer.write(KEY, &held, None)?;
            Ok(None)
        })
    };
    let read = || {
        let value = engine.get(Partition::Blob, KEY).expect("read");
        value.map(|value| value.to_vec())
    };

    // As a check that finds the damage does, before any repair.
    let id = engine.tree_id(Partition::Blob);
    store.deployment.owe_rebuild(id).expect("owe the rebuild");
    let owed = || store.deployment.pending_rebuilds().expect("intents");

    let promised = promise_all_room(&store.deployment);
    let refused = replace();
    match &refused {
        Err(e) if e.is_out_of_room() => {}
        other => panic!("not refused for the room: {other:?}"),
    }
    assert_eq!(read().as_ref(), Some(&held), "after the refusal");
    assert_eq!(owed(), [id], "what is owed after the refusal");

    drop(promised);
    let replaced = replace().expect("replace with the room back");
    assert!(matches!(replaced, Rebuild::Rebuilt { .. }), "{replaced:?}");
    assert_eq!(read().as_ref(), Some(&held), "after the replacement");
    assert_eq!(owed(), [], "what is owed after the replacement");
    drop(engine);
    store.write(busy, &["b"]);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    store.assert_holds(busy, &["a", "b"], "reopen");
    let owed = store.deployment.pending_rebuilds().expect("intents");
    assert_eq!(owed, [], "what is owed after the reopen");
    let engine = store.deployment.engine(busy).expect("bind");
    let value = engine.get(Partition::Blob, KEY).expect("read");
    assert_eq!(value.as_deref(), Some(held.as_slice()), "reopen");
    drop(engine);
    rig.cut(store.deployment);
}

/// The new files of a rebuild take no room promised to a write already let
/// in: with all of it promised once the intent is written, the rebuild gets
/// none and ends refused, the records as they were and the rebuild owed,
/// to be made once the room is back. Bugs prevented: the files grew into the
/// promised room; and a rebuild that asked for room waited for ever, for the
/// journal is reclaimed under the fold lock it holds.
#[test]
fn a_records_rebuild_ends_with_no_room_to_admit_a_write() {
    let rig = PowerRig::new();
    let (config, store, busy, base) = limited(&rig);
    let engine = store.deployment.engine(busy).expect("bind");
    let before = read_catalog(&store.deployment);
    let records = TreeId::system(Partition::Deployment);

    let promised = Arc::new(parking_lot::Mutex::new(None));
    {
        let (deployment, promised) = (Arc::clone(&store.deployment), Arc::clone(&promised));
        *store.deployment.on_rows_kept.lock() = Some(Box::new(move || {
            // One promise that is let in: a refused one asks for a flush.
            let footprint = deployment.footprints.iter().next().expect("a limit");
            let room = footprint.admission_room(Admit::Recovery);
            assert!(room > 0, "no room is left to promise");
            let all = footprint.admit(room, Admit::Recovery).expect("promise it");
            assert_eq!(footprint.admission_room(Admit::Recovery), 0);
            *promised.lock() = Some(all);
        }));
    }
    let refused = engine.repair_partition_from_checkpoint(&base, &[], Partition::Deployment);
    assert!(
        promised.lock().is_some(),
        "the rebuild did not get to its intent: {refused:?}"
    );
    // The rebuild cannot end without writing a file: one that ends well got
    // the room for it out of what is promised.
    match refused {
        Err(e) if e.is_out_of_room() => {}
        other => panic!("not refused for the room: {other:?}"),
    }
    assert_eq!(read_catalog(&store.deployment), before, "after the refusal");
    assert_eq!(
        store.deployment.pending_rebuilds().expect("intents"),
        [records],
        "what is owed after the refusal"
    );

    drop(promised.lock().take());
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("rebuild with the room back");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    assert_eq!(read_catalog(&store.deployment), before, "after the rebuild");
    assert_eq!(
        store.deployment.pending_rebuilds().expect("intents"),
        [],
        "what is owed at the end"
    );
    drop(engine);
    store.write(busy, &["b"]);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    store.assert_holds(busy, &["a", "b"], "reopen");
    rig.cut(store.deployment);
}
