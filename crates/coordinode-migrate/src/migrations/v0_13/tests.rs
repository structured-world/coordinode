use std::path::Path;

use coordinode_core::graph::node::{
    NodeId, NodeRecord, VersionBounds, encode_node_history_prefix, encode_node_key,
    encode_temporal_node_key,
};
use coordinode_core::schema::label_id::LabelId;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

fn config(data: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        data,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn record(label: u32) -> NodeRecord {
    NodeRecord::new(LabelId::new(label).expect("a non-zero label id"))
}

/// A 0.13 assertion of a whole state, as that release stored it.
fn old_state(bounds: VersionBounds, record: &NodeRecord) -> Vec<u8> {
    let mut flags = 0u8;
    if bounds.deleted {
        flags |= 1;
    }
    if bounds.valid_to.is_some() {
        flags |= 2;
    }
    let mut out = vec![1, flags];
    if let Some(end) = bounds.valid_to {
        out.extend_from_slice(&end.to_be_bytes());
    }
    out.extend_from_slice(&record.to_msgpack().expect("encode"));
    out
}

fn assertion_key(node: NodeId, valid_from: i64, commit: u64) -> Vec<u8> {
    let mut key = encode_node_history_prefix(1, node, valid_from);
    key.extend_from_slice(&commit.to_be_bytes());
    key
}

/// The versions of `node` known at `known_at`, read back by this build:
/// valid start, bounds and the label of the state.
fn known_at(engine: &StorageEngine, node: NodeId, known_at: u64) -> Vec<(i64, VersionBounds, u32)> {
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut out = Vec::new();
    coordinode_modality::LocalNodeStore::versions_known_at::<coordinode_modality::StoreError>(
        engine,
        1,
        node,
        coordinode_core::txn::timestamp::Timestamp::from_raw(known_at),
        &budget,
        |valid_from, bounds, bytes| {
            let record = NodeRecord::from_msgpack(bytes).expect("a record");
            out.push((
                valid_from,
                bounds,
                record.primary_label().expect("a label").get(),
            ));
            Ok(())
        },
    )
    .expect("history read");
    out
}

/// A 0.13 store keeps each version of a temporal node in the node partition
/// and each assertion as a full record. After the migration the versions
/// are in the timeline under the same keys, nodes' own records stay where
/// they are, and the history answers what was known at each commit as
/// before: a correction from its own commit on, a removal hiding the
/// version from its commit on, bounds kept. A second survey finds nothing.
#[test]
fn a_013_temporal_store_moves_into_the_timeline() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_013_store(&data);

    let found = crate::survey(&data).expect("survey");
    let findings: Vec<_> = found.iter().flat_map(|(_, f)| f).collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].detail.contains("2 temporal node versions"),
        "{}",
        findings[0].detail
    );
    assert!(
        findings[0].detail.contains("4 history assertions"),
        "{}",
        findings[0].detail
    );

    crate::apply(&data, "run").expect("apply");
    assert_converted(&data);
}

/// The temporal node of [`write_013_store`].
fn temporal_node() -> NodeId {
    NodeId::from_raw(7)
}

/// The bounds of the version that starts at 10.
const ENDED: VersionBounds = VersionBounds {
    valid_to: Some(50),
    deleted: false,
};

/// A store at `data` as 0.13 left it: an ordinary node; two versions of a
/// temporal node beside it; commit 100 states both versions, 200 corrects
/// the first, 300 removes the second.
fn write_013_store(data: &Path) {
    let node = temporal_node();
    let ended = ENDED;
    {
        let engine = StorageEngine::open(&config(data)).expect("open");
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                &record(9).to_msgpack().expect("encode"),
            )
            .expect("an ordinary node");
        for (valid_from, label) in [(10, 1), (50, 2)] {
            engine
                .put(
                    Partition::Node,
                    &encode_temporal_node_key(1, node, valid_from),
                    &record(label).to_msgpack().expect("encode"),
                )
                .expect("a version");
        }
        // Commit 100 states both versions, 200 corrects the first, 300
        // removes the second.
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 100),
                &old_state(ended, &record(1)),
            )
            .expect("assertion");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 50, 100),
                &old_state(VersionBounds::default(), &record(2)),
            )
            .expect("assertion");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 200),
                &old_state(ended, &record(3)),
            )
            .expect("assertion");
        engine
            .put(Partition::NodeHistory, &assertion_key(node, 50, 300), &[0])
            .expect("removal");
        engine.persist().expect("persist");
    }
}

/// The store at `data` holds what [`write_013_store`] wrote, in this
/// build's shape: the versions in the timeline under the same keys, the
/// ordinary node where it was, the history answering what was known at each
/// commit as before, and nothing left for a survey.
fn assert_converted(data: &Path) {
    let node = temporal_node();
    let ended = ENDED;
    let engine = StorageEngine::open(&config(data)).expect("reopen");
    for valid_from in [10, 50] {
        let key = encode_temporal_node_key(1, node, valid_from);
        assert!(
            engine.get(Partition::Node, &key).expect("read").is_none(),
            "moved out"
        );
        assert!(
            engine
                .get(Partition::NodeHistory, &key)
                .expect("read")
                .is_some(),
            "moved in"
        );
    }
    assert!(
        engine
            .get(Partition::Node, &encode_node_key(1, NodeId::from_raw(3)))
            .expect("read")
            .is_some(),
        "an ordinary node stays"
    );
    assert!(known_at(&engine, node, 99).is_empty());
    assert_eq!(
        known_at(&engine, node, 100),
        [(10, ended, 1), (50, VersionBounds::default(), 2)]
    );
    assert_eq!(
        known_at(&engine, node, 200),
        [(10, ended, 3), (50, VersionBounds::default(), 2)]
    );
    assert_eq!(known_at(&engine, node, 300), [(10, ended, 3)]);
    drop(engine);

    let again = crate::survey(data).expect("survey again");
    assert!(
        again.iter().all(|(_, f)| f.is_empty()),
        "nothing left of the 0.13 shape: {:?}",
        again.iter().map(|(_, f)| f).collect::<Vec<_>>()
    );
}

/// Every file under `dir`, relative path and bytes, sorted.
fn snapshot_tree(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(std::path::PathBuf, Vec<u8>)>) {
        for entry in std::fs::read_dir(dir).expect("list") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).expect("inside").to_path_buf();
                out.push((relative, std::fs::read(&path).expect("read")));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// A report on a populated 0.13 store changes nothing: every file keeps its
/// name and its bytes. Bug prevented: a report that opens the store leaves
/// what the open writes behind, so the directory a report was asked about
/// is no longer the one the release left.
#[test]
fn a_report_leaves_every_file_as_it_was() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_013_store(&data);
    let before = snapshot_tree(&data);
    let found = crate::survey(&data).expect("survey");
    assert!(found.iter().any(|(_, f)| !f.is_empty()), "found the shape");
    assert_same_tree(&before, &snapshot_tree(&data));
}

/// `after` holds the files of `before`, each with its bytes, and no other;
/// a failure names the files that differ.
fn assert_same_tree(
    before: &[(std::path::PathBuf, Vec<u8>)],
    after: &[(std::path::PathBuf, Vec<u8>)],
) {
    let changed: Vec<_> = before
        .iter()
        .filter(|file| !after.contains(file))
        .chain(after.iter().filter(|file| !before.contains(file)))
        .map(|(path, _)| path)
        .collect();
    assert!(changed.is_empty(), "the directory changed: {changed:?}");
}

/// The backup a run keeps is the store as it was before the run: every
/// file with the bytes it had, and a copy of it still reads as the 0.13
/// store. Bug prevented: the backup holding hard links to files the run
/// then appends to in place (a tree's edit log), so the kept store changed
/// with the migrated one and named tables it never had.
#[test]
fn the_backup_of_a_run_is_the_store_as_it_was() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_013_store(&data);
    let before = snapshot_tree(&data);

    crate::apply(&data, "run").expect("apply");

    let backup = data.join(crate::BACKUP_DIR).join("run");
    let kept = snapshot_tree(&backup);
    assert_same_tree(&before, &kept);
    let restored = dir.path().join("restored");
    copy_tree(&backup, &restored);
    let found = crate::survey(&restored).expect("the kept store opens");
    let findings: Vec<_> = found.iter().flat_map(|(_, f)| f).collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].detail.contains("2 temporal node versions")
            && findings[0].detail.contains("4 history assertions"),
        "the kept store is the 0.13 store: {}",
        findings[0].detail
    );
}

/// A history entry that is neither a 0.13 assertion nor one this build
/// writes, beside a sound 0.13 store, is refused by the report and by a run
/// before anything changes: a value with an unknown flag, one cut short, a
/// key under the history's prefix that names no assertion. Bug prevented: a
/// run rewriting the sound entries, passing over the broken one as already
/// moved, and reporting success over a history no reader can read.
#[test]
fn a_history_entry_of_no_known_shape_is_refused_before_any_change() {
    let node = temporal_node();
    let broken: [(Vec<u8>, Vec<u8>); 3] = [
        (assertion_key(node, 20, 100), vec![1, 4]),
        (assertion_key(node, 30, 100), vec![0x10]),
        (
            b"nhist:no-assertion".to_vec(),
            old_state(VersionBounds::default(), &record(1)),
        ),
    ];
    for (key, value) in broken {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = dir.path().join("data");
        write_013_store(&data);
        {
            let engine = StorageEngine::open(&config(&data)).expect("open");
            engine
                .put(Partition::NodeHistory, &key, &value)
                .expect("a broken entry");
            engine.persist().expect("persist");
        }
        let before = snapshot_tree(&data);
        assert!(
            crate::survey(&data).is_err(),
            "the report refuses {value:?}"
        );
        assert!(
            crate::apply(&data, "run").is_err(),
            "a run refuses {value:?}"
        );
        assert_same_tree(&before, &snapshot_tree(&data));
    }
}

/// A run named like one whose backup was cut short (killed while copying a
/// file) refuses before it changes anything: it never takes the partial
/// copy for the kept original, and never writes over it. Bug prevented: a
/// second run of the same name finding the truncated file, counting it as
/// kept and migrating the store with no whole copy of what it was.
#[test]
fn a_run_never_reuses_the_backup_of_an_earlier_attempt() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_013_store(&data);
    let (relative, bytes) = snapshot_tree(&data)
        .into_iter()
        .find(|(path, bytes)| !crate::report::immutable(path) && bytes.len() > 1)
        .expect("a file the engine writes in place");
    let partial = data.join(crate::BACKUP_DIR).join("run").join(&relative);
    std::fs::create_dir_all(partial.parent().expect("a parent")).expect("create");
    std::fs::write(&partial, &bytes[..bytes.len() / 2]).expect("a cut copy");
    let before = snapshot_tree(&data);

    assert!(
        crate::apply(&data, "run").is_err(),
        "a run refuses the backup an earlier attempt left"
    );
    assert_same_tree(&before, &snapshot_tree(&data));
}

/// A run interrupted before any one of its writes, then run again, ends
/// where an uninterrupted run ends: every version in the timeline and the
/// history answering as before. Bug prevented: a second run after an
/// interruption inside one commit's assertions rebuilt that commit's blocks
/// from the assertions not yet rewritten, so the entries the first run had
/// already rewritten named the wrong states.
#[test]
fn a_run_interrupted_at_any_write_ends_as_one_that_was_not() {
    let mut at = 0;
    loop {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = dir.path().join("data");
        write_013_store(&data);
        super::WRITES_LEFT.set(Some(at));
        let first = crate::apply(&data, "first");
        super::WRITES_LEFT.set(None);
        let interrupted = match first {
            Ok(_) => false,
            Err(e) if e.downcast_ref::<super::Interrupted>().is_some() => true,
            Err(e) => panic!("a real failure, not the interruption: {e:#}"),
        };
        if interrupted {
            crate::apply(&data, "second").expect("the run again");
        }
        assert_converted(&data);
        if !interrupted {
            break;
        }
        at += 1;
    }
    assert!(at > 0, "the run was interrupted at least once");
}

/// One commit asserting more versions of one node than a block holds keeps
/// every state across the blocks it now takes: each bound, each deleted
/// flag, each removal. Bug prevented: a state past the first block named by
/// an entry of the wrong block, or a bound or flag lost in the rewrite.
#[test]
fn a_commit_larger_than_a_block_keeps_every_state() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    let node = temporal_node();
    let commit = 100;
    // Valid start, what the commit stated of it; `None` is a removal.
    let states: Vec<(i64, Option<(VersionBounds, u32)>)> = (0..70)
        .map(|i: i64| {
            let start = i * 10;
            let state = match i % 4 {
                0 => None,
                1 => Some((VersionBounds::default(), 1)),
                2 => Some((
                    VersionBounds {
                        valid_to: Some(start + 5),
                        deleted: false,
                    },
                    2,
                )),
                _ => Some((
                    VersionBounds {
                        valid_to: Some(start + 7),
                        deleted: true,
                    },
                    3,
                )),
            };
            (start, state)
        })
        .collect();
    {
        let engine = StorageEngine::open(&config(&data)).expect("open");
        for (start, state) in &states {
            let value = match state {
                Some((bounds, label)) => old_state(*bounds, &record(*label)),
                None => vec![0],
            };
            engine
                .put(
                    Partition::NodeHistory,
                    &assertion_key(node, *start, commit),
                    &value,
                )
                .expect("assertion");
        }
        engine.persist().expect("persist");
    }

    crate::apply(&data, "run").expect("apply");

    let engine = StorageEngine::open(&config(&data)).expect("reopen");
    let expected: Vec<_> = states
        .iter()
        .filter_map(|(start, state)| state.map(|(bounds, label)| (*start, bounds, label)))
        .collect();
    assert_eq!(known_at(&engine, node, commit), expected);
}

/// Environment naming the store a killed run works on, and the batch it
/// dies before.
const KILL_DATA: &str = "COORDINODE_MIGRATE_KILL_DATA";
const KILL_AT: &str = "COORDINODE_MIGRATE_KILL_AT";

/// The run [`a_run_killed_at_any_write_is_finished_by_the_next`] kills: it
/// aborts the process before the batch named, with no unwinding, no drop of
/// the open store and no flush. Run only as that test's child.
#[test]
#[ignore = "run as a child process by a_run_killed_at_any_write_is_finished_by_the_next"]
fn killed_run() {
    let data = std::env::var(KILL_DATA).expect("the store");
    let at = std::env::var(KILL_AT)
        .expect("the batch")
        .parse()
        .expect("a number");
    super::WRITES_LEFT.set(Some(at));
    super::ABORT.set(true);
    crate::apply(Path::new(&data), "killed").expect("ran through");
}

/// A run killed before any one of its batches (the process aborted: no
/// error path, no drop, nothing flushed after the last persist), then run
/// again, ends where an uninterrupted run ends. This qualifies a killed
/// process; a power cut, which can also lose what the kernel had not yet
/// written, is not exercised here.
#[test]
fn a_run_killed_at_any_write_is_finished_by_the_next() {
    let exe = std::env::current_exe().expect("this test binary");
    let mut at = 0;
    loop {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = dir.path().join("data");
        write_013_store(&data);
        let status = std::process::Command::new(&exe)
            .args([
                "--exact",
                "migrations::v0_13::tests::killed_run",
                "--ignored",
                "--test-threads=1",
            ])
            .env(KILL_DATA, &data)
            .env(KILL_AT, at.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run the child");
        let killed = !status.success();
        if killed {
            // Windows reports an abort as an exit code.
            #[cfg(unix)]
            assert!(
                status.code().is_none(),
                "the child ended by a signal, not a failure: {status}"
            );
            crate::apply(&data, "after").expect("the run again");
        }
        assert_converted(&data);
        if !killed {
            break;
        }
        at += 1;
    }
    assert!(at > 0, "the run was killed at least once");
}

/// A store a release before the supported chain wrote (v0.6.0, embedded
/// and Raft) is refused by the report and by a run, and keeps every file as
/// it was. Bug prevented: a run that brings an unsupported directory part
/// of the way, or writes into it before refusing it.
#[test]
fn a_store_before_the_supported_chain_is_refused_untouched() {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../coordinode-server/tests/fixtures/v0.6.0");
    for name in ["embedded", "raft"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = dir.path().join("data");
        copy_tree(&fixtures.join(name), &data);
        let before = snapshot_tree(&data);
        assert!(crate::survey(&data).is_err(), "{name}: the report refuses");
        assert!(crate::apply(&data, "run").is_err(), "{name}: a run refuses");
        assert_same_tree(&before, &snapshot_tree(&data));
    }
}

/// Copy the tree at `from` to `to`.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create");
    for entry in std::fs::read_dir(from).expect("list") {
        let path = entry.expect("entry").path();
        let target = to.join(path.file_name().expect("a name"));
        if path.is_dir() {
            copy_tree(&path, &target);
        } else {
            std::fs::copy(&path, &target).expect("copy");
        }
    }
}

/// A store holding nothing of the 0.13 shape is not a finding.
#[test]
fn a_current_store_is_left_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    {
        let engine = StorageEngine::open(&config(&data)).expect("open");
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                &record(9).to_msgpack().expect("encode"),
            )
            .expect("an ordinary node");
        engine.persist().expect("persist");
    }
    let found = crate::survey(&data).expect("survey");
    assert!(
        found.iter().all(|(_, f)| f.is_empty()),
        "{:?}",
        found.iter().map(|(_, f)| f).collect::<Vec<_>>()
    );
}

/// A 0.13 assertion decodes to what that release encoded, its bounds
/// included; a state cut short is refused, and bytes of no 0.13 assertion
/// (this build's directory entries among them) are not taken for one.
#[test]
fn old_assertions_decode_and_others_are_not_taken_for_them() {
    use super::OldAssertion;
    for bounds in [
        VersionBounds::default(),
        VersionBounds {
            valid_to: Some(-3),
            deleted: false,
        },
        VersionBounds {
            valid_to: Some(i64::MAX),
            deleted: true,
        },
        VersionBounds {
            valid_to: None,
            deleted: true,
        },
    ] {
        assert_eq!(
            super::decode_old(&old_state(bounds, &record(4))).expect("decode"),
            Some(OldAssertion::State(bounds, record(4)))
        );
    }
    assert_eq!(
        super::decode_old(&[0]).expect("decode"),
        Some(OldAssertion::Removed)
    );
    assert!(
        super::decode_old(&[1, 2, 0, 0]).is_err(),
        "a state cut short"
    );
    for bytes in [&[][..], &[0, 0], &[2], &[1, 4], &[0x10, 0, 0, 0, 0]] {
        assert_eq!(
            super::decode_old(bytes).expect("no 0.13 shape"),
            None,
            "{bytes:?}"
        );
    }
}
