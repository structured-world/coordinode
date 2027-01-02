//! A checkpoint of a store that keeps its own records in the member-local
//! journal: the copy has the trees and not the journal, and says so itself.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use lsm_tree::AbstractTree;

use super::{PowerRig, member_put, open_group_deployment, schema_put};
use crate::engine::config::StorageConfig;
use crate::engine::core::raft_coverage::{RaftApplyFence, RaftApplyState};
use crate::engine::core::{Deployment, LocalSync};
use crate::engine::coverage::{Domain, ON_WAIT, TreeCoverage};
use crate::engine::local_journal::{AFTER_APPEND, ON_APPEND_WAIT, RECORDING};
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::StorageResult;

/// How long a test waits for an event before it calls the store hung. No
/// assertion rests on it.
const HUNG: Duration = Duration::from_secs(10);

/// The fence of a store a Raft state machine runs over, with nothing to
/// apply.
struct IdleApplies;

impl RaftApplyFence for IdleApplies {
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
    ) -> StorageResult<()> {
        work(&mut RaftApplyState::new(0), &[])
    }
}

/// The store of the checkpoint in `target`, opened as a member's own.
fn copy_config(rig: &PowerRig, target: &std::path::Path) -> StorageConfig {
    StorageConfig::single_directory(target).with_fs(Arc::clone(&rig.fs))
}

fn schema_record(deployment: &Deployment, id: NamespaceId, key: &[u8]) -> Option<Vec<u8>> {
    deployment
        .engine(id)
        .expect("bind")
        .get(Partition::Schema, key)
        .expect("get")
        .map(|value| value.to_vec())
}

/// Whether the consensus tree and `id`'s Schema tree hold the record `key`.
fn holds(deployment: &Deployment, id: NamespaceId, key: &[u8]) -> [bool; 2] {
    let raft = deployment
        .tree_of(TreeId::system(Partition::Raft))
        .expect("the consensus tree")
        .contains_key(key, lsm_tree::SeqNo::MAX)
        .expect("read");
    [raft, schema_record(deployment, id, key).is_some()]
}

/// Commit one record to the consensus tree and to `id`'s Schema tree.
fn write_both(deployment: &Deployment, id: NamespaceId, key: &[u8]) {
    deployment
        .engine(id)
        .expect("bind")
        .commit_local(
            vec![member_put(key, b"x"), schema_put(key, b"x")],
            LocalSync::BeforeUse,
        )
        .expect("commit");
}

/// A member's checkpoint opens, takes a record of its own, and opens again
/// after a power cut with every record: those of a namespace closed when it
/// was taken, those the journal still held, and the new one. The store it was
/// taken of records nothing of it. Before, the record written to the copy
/// followed indices nothing in it accounted for, and its next open was
/// refused.
#[test]
fn a_member_checkpoint_reopens_after_a_record_of_its_own() {
    for fenced in [false, true] {
        // Every fourth record compacts the journal: never, and once with two
        // records after it.
        for records in [2u8, 5] {
            let case = format!("fenced {fenced}, {records} records");
            let rig = PowerRig::new();
            let mut config = rig.config();
            config.oplog_segment_max_entries = 2;
            config.local_journal_compact_entries = 4;
            let deployment = open_group_deployment(&config).expect("open");
            let idle = deployment.create_namespace("idle").expect("idle");
            let busy = deployment.create_namespace("busy").expect("busy");
            write_both(&deployment, idle, b"idle");
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while deployment.coordinator.sets().namespace(idle).is_some() {
                assert!(std::time::Instant::now() < deadline, "never closed");
                deployment.close_idle_namespaces().expect("pass");
            }
            for i in 0..records {
                write_both(&deployment, busy, &[b'k', i]);
            }
            if fenced {
                deployment.register_raft_fence(Arc::new(IdleApplies));
            }
            let recorded = || {
                let tree = deployment.tree_of(RECORDING).expect("the consensus tree");
                let coverage = TreeCoverage::read(&tree, Domain::Local).expect("coverage");
                coverage
                    .base()
                    .map(|(next, payload)| (next, payload.to_vec()))
            };
            let before = recorded();
            let target = rig.dir.path().join("copy");
            deployment.create_checkpoint(&target).expect("checkpoint");
            assert_eq!(recorded(), before, "{case}: the store itself changed");
            assert!(
                !target.join("local-journal").exists(),
                "{case}: the journal was copied"
            );
            rig.cut(deployment);

            let config = copy_config(&rig, &target);
            for open in 0..3 {
                let copy = open_group_deployment(&config)
                    .unwrap_or_else(|e| panic!("{case}, open {open}: {e}"));
                assert_eq!(holds(&copy, idle, b"idle"), [true, true], "{case}: idle");
                for i in 0..records {
                    assert_eq!(
                        holds(&copy, busy, &[b'k', i]),
                        [true, true],
                        "{case}, open {open}: record {i}"
                    );
                }
                for own in 0..open {
                    assert_eq!(
                        holds(&copy, busy, &[b'o', own]),
                        [true, true],
                        "{case}, open {open}: the copy's record {own}"
                    );
                }
                write_both(&copy, busy, &[b'o', open]);
                rig.cut(copy);
            }
        }
    }
}

/// What a checkpoint and the record beside it did, in the order they did it.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Appended,
    CheckpointWaits,
    Applies,
    Pinned,
}

/// A local record appended and not yet in its trees is waited for: no tree is
/// pinned while one could hold it and another not, and the copy holds it in
/// both.
#[test]
fn a_checkpoint_waits_for_a_local_record_being_applied() {
    for fenced in [false, true] {
        let case = format!("fenced {fenced}");
        let rig = PowerRig::new();
        let deployment = open_group_deployment(&rig.config()).expect("open");
        let id = deployment.create_namespace("a").expect("a");
        if fenced {
            deployment.register_raft_fence(Arc::new(IdleApplies));
        }
        // One channel, so the steps come in the order they were taken.
        let (step, steps) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        {
            let step = step.clone();
            *deployment.on_tree_pinned.lock() = Some(Box::new(move |_| {
                step.send(Step::Pinned).expect("tell the test");
            }));
        }
        let writer = {
            let (deployment, step) = (Arc::clone(&deployment), step.clone());
            std::thread::spawn(move || {
                AFTER_APPEND.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        step.send(Step::Appended).expect("tell the test");
                        released.recv_timeout(HUNG).expect("released");
                        step.send(Step::Applies).expect("tell the test");
                    }));
                });
                write_both(&deployment, id, b"flying");
            })
        };
        assert_eq!(steps.recv_timeout(HUNG), Ok(Step::Appended), "{case}");
        let target = rig.dir.path().join("copy");
        let checkpoint = {
            let (deployment, target) = (Arc::clone(&deployment), target.clone());
            std::thread::spawn(move || {
                ON_WAIT.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        step.send(Step::CheckpointWaits).expect("tell the test");
                    }));
                });
                deployment.create_checkpoint(&target).map(|_| ())
            })
        };
        // A checkpoint that does not wait pins a tree first.
        assert_eq!(
            steps.recv_timeout(HUNG),
            Ok(Step::CheckpointWaits),
            "{case}: beside a record in no tree"
        );
        release.send(()).expect("release the writer");
        writer.join().expect("writer");
        checkpoint
            .join()
            .expect("checkpoint thread")
            .expect("checkpoint");
        *deployment.on_tree_pinned.lock() = None;
        let after: Vec<Step> = steps.try_iter().collect();
        assert_eq!(after.first(), Some(&Step::Applies), "{case}: {after:?}");
        assert!(after.contains(&Step::Pinned), "{case}: {after:?}");
        rig.cut(deployment);

        let copy = open_group_deployment(&copy_config(&rig, &target)).expect("open the copy");
        assert_eq!(holds(&copy, id, b"flying"), [true, true], "{case}");
        rig.cut(copy);
    }
}

/// How far the record written beside the pins got.
#[derive(Debug, PartialEq, Eq)]
enum Late {
    /// Its append waits for the journal, which the cut holds.
    Waits,
    Written,
}

/// A local record written once a tree is pinned is in none of the copy's
/// trees, those pinned after it included, and the copy opens again after a
/// record of its own at the same index. With the applies paused the append
/// waits for the pins; without a fence it lands meanwhile and is left out.
#[test]
fn a_checkpoint_leaves_out_a_local_record_written_beside_its_pins() {
    for fenced in [false, true] {
        let case = format!("fenced {fenced}");
        let rig = PowerRig::new();
        let deployment = open_group_deployment(&rig.config()).expect("open");
        let id = deployment.create_namespace("a").expect("a");
        write_both(&deployment, id, b"early");
        if fenced {
            deployment.register_raft_fence(Arc::new(IdleApplies));
        }
        let (start, started) = mpsc::channel::<()>();
        let (late, lates) = mpsc::channel();
        let writer = {
            let deployment = Arc::clone(&deployment);
            std::thread::spawn(move || {
                started.recv_timeout(HUNG).expect("a tree was pinned");
                if fenced {
                    let late = late.clone();
                    ON_APPEND_WAIT.with(|hook| {
                        *hook.borrow_mut() = Some(Box::new(move || {
                            late.send(Late::Waits).expect("tell the pins");
                        }));
                    });
                }
                write_both(&deployment, id, b"late");
                // Nobody listens once the pins are taken.
                late.send(Late::Written).ok();
            })
        };
        // How far the record was at each pin, the first of which starts it
        // and goes on once it waits or is written.
        let at_pins = Arc::new(parking_lot::Mutex::new(Vec::new()));
        {
            let at_pins = Arc::clone(&at_pins);
            let mut start = Some(start);
            *deployment.on_tree_pinned.lock() = Some(Box::new(move |_| {
                let mut at_pins = at_pins.lock();
                if let Some(start) = start.take() {
                    start.send(()).expect("start the writer");
                    at_pins.push(lates.recv_timeout(HUNG).expect("the writer"));
                } else {
                    at_pins.extend(lates.try_iter());
                }
            }));
        }
        let target = rig.dir.path().join("copy");
        deployment.create_checkpoint(&target).expect("checkpoint");
        writer.join().expect("writer");
        *deployment.on_tree_pinned.lock() = None;
        let expected = if fenced { Late::Waits } else { Late::Written };
        assert_eq!(*at_pins.lock(), [expected], "{case}");
        assert_eq!(holds(&deployment, id, b"late"), [true, true], "{case}");
        rig.cut(deployment);

        let config = copy_config(&rig, &target);
        let copy = open_group_deployment(&config).expect("open the copy");
        assert_eq!(holds(&copy, id, b"early"), [true, true], "{case}");
        assert_eq!(holds(&copy, id, b"late"), [false, false], "{case}");
        write_both(&copy, id, b"own");
        rig.cut(copy);
        let copy = open_group_deployment(&config).expect("open the copy again");
        assert_eq!(holds(&copy, id, b"own"), [true, true], "{case}");
        assert_eq!(holds(&copy, id, b"late"), [false, false], "{case}");
        rig.cut(copy);
    }
}
