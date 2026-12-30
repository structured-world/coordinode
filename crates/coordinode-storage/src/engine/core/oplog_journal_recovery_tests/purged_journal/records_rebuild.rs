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
use crate::engine::footprint::Admit;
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
fn checkpoint(store: &Store, root: &std::path::Path, at: u32) -> PathBuf {
    let target = checkpoint_root(root).join(format!("{CHECKPOINT_PREFIX}{at:020}"));
    store
        .deployment
        .create_checkpoint(&target)
        .expect("checkpoint");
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
            Err(StorageError::Engine(
                lsm_tree::Error::SnapshotBelowRetention { .. }
            ))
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

/// With no room left to admit a write, the rebuild puts back the rows it kept
/// all the same: asking for the room would have the journal reclaimed, which
/// waits for the fold lock the rebuild holds.
#[test]
fn a_records_rebuild_ends_with_no_room_to_admit_a_write() {
    let rig = PowerRig::new();
    let mut config = config_of(&rig);
    config.endpoints[0] = config.endpoints[0]
        .clone()
        .with_hard_limit_bytes(crate::engine::config::MIN_HARD_LIMIT_BYTES);
    let root = config.endpoints[0].path.clone();
    let store = Store::open(&config, "open");
    let busy = store.create("busy");
    store.write(busy, &["a"]);
    let base = checkpoint(&store, &root, 0);
    let engine = store.deployment.engine(busy).expect("bind");

    // Writes under way that were promised everything there is.
    let promised: Vec<_> = (0..=40)
        .rev()
        .filter_map(|bit| {
            store
                .deployment
                .footprints
                .admit(1 << bit, Admit::Recovery)
                .ok()
        })
        .collect();
    assert!(
        store
            .deployment
            .footprints
            .admit(1, Admit::Recovery)
            .is_err(),
        "there is room left"
    );
    let rebuilt = engine
        .repair_partition_from_checkpoint(&base, &[], Partition::Deployment)
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    drop(promised);
    drop(engine);
    store.write(busy, &["b"]);
    rig.cut(store.deployment);

    let store = Store::open(&config, "reopen");
    store.assert_holds(busy, &["a", "b"], "reopen");
    rig.cut(store.deployment);
}
