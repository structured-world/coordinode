use std::collections::BTreeMap;
use std::sync::Arc;

use coordinode_core::index::encoding::GENERATION_TAGS;
use lsm_tree::fs::{CountingFs, Fault, FaultFs, FaultOp, FaultRule};
use tempfile::TempDir;

use super::*;
use crate::engine::config::StorageConfig;

fn open(dir: &TempDir) -> StorageEngine {
    StorageEngine::open(&StorageConfig::single_directory(dir.path())).expect("open")
}

/// The replicated partitions of a namespace, as a snapshot carries them.
fn namespace_partitions() -> Vec<Partition> {
    Partition::all()
        .iter()
        .copied()
        .filter(|p| *p != Partition::Raft && !p.is_deployment())
        .collect()
}

fn ids(engine: &StorageEngine, partitions: &[Partition]) -> Vec<TreeId> {
    partitions.iter().map(|p| engine.tree_id(*p)).collect()
}

fn owed(engine: &StorageEngine) -> Vec<TreeId> {
    engine.pending_rebuilds().expect("intents")
}

/// The key of entry `rest` of `generation` in the index tree.
fn entry(tag: u8, generation: u64, rest: &[u8]) -> Vec<u8> {
    let mut key = vec![tag];
    key.extend_from_slice(&generation.to_be_bytes());
    key.extend_from_slice(rest);
    key
}

/// The intents of a group wait for the disk as those of one tree do: each
/// file once, the two directories once, and one sync of their directory when
/// they go. Written and removed one by one, a snapshot install waited for two
/// directories and a removal per tree, 48 waits in turn for 12 trees.
#[test]
fn a_group_of_intents_syncs_its_directories_once() {
    let store = TempDir::new().expect("dir");
    let engine = open(&store);
    let trees = ids(&engine, &namespace_partitions());
    for count in [1, trees.len()] {
        let dir = TempDir::new().expect("dir");
        let fs = CountingFs::new(Arc::new(StdFs));
        let targets: Vec<_> = trees[..count]
            .iter()
            .map(|id| RebuildTarget::Tree(*id))
            .collect();
        let intents: Vec<_> = targets.iter().map(|target| (*target, Vec::new())).collect();
        write_intents(&fs, dir.path(), &intents, &engine.footprints).expect("write");
        let written = fs.stats().snapshot();
        assert_eq!(written.files().syncs, count as u64, "each file, once");
        assert_eq!(written.directory.syncs, 2, "their directory and its own");
        assert_eq!(
            read_rebuild_intents(dir.path())
                .expect("read")
                .trees
                .into_iter()
                .collect::<std::collections::HashSet<_>>(),
            trees[..count].iter().copied().collect()
        );

        remove_intents(&fs, dir.path(), &targets, &engine.footprints).expect("remove");
        let removed = fs.stats().snapshot().since(&written).expect("counters");
        assert_eq!(removed.syncs(), 1, "one sync for all removed");
        assert!(
            read_rebuild_intents(dir.path())
                .expect("read")
                .trees
                .is_empty()
        );
    }
}

/// The directory of the intents is synced though it exists: one left by a
/// sync that failed is no proof that it is durable.
#[test]
fn an_existing_directory_of_intents_is_synced_again() {
    let store = TempDir::new().expect("dir");
    let engine = open(&store);
    let id = engine.tree_id(Partition::Node);
    let dir = TempDir::new().expect("dir");
    let faulty = FaultFs::new(StdFs);
    let injector = faulty.injector();
    let fs = CountingFs::new(Arc::new(faulty));
    let intents = [(RebuildTarget::Tree(id), Vec::new())];
    injector.arm(
        FaultRule::new(
            FaultOp::SyncDirectory,
            Fault::Error(lsm_tree::io::ErrorKind::Other),
        )
        .times(1),
    );
    assert!(matches!(
        write_intents(&fs, dir.path(), &intents, &engine.footprints),
        Err(StorageError::Io(_))
    ));
    assert!(dir.path().join(REBUILD_INTENT_DIR).exists());
    let before = fs.stats().snapshot();
    write_intents(&fs, dir.path(), &intents, &engine.footprints).expect("write again");
    let again = fs.stats().snapshot().since(&before).expect("counters");
    assert_eq!(again.directory.syncs, 2);
}

/// A member stopped while it writes the intent of its deployment tree again,
/// the intent of an unfinished install still standing, opens with its own
/// records: the standing intent holds them until a whole one takes its name.
/// Emptied first and then written, a stop in between left an intent that
/// proves nothing, and the open refused a store whose tree was whole. The
/// stop is at each step of the write; what it leaves on disk stays, as no
/// cleanup runs in a stopped process.
#[test]
fn a_member_stopped_while_it_writes_an_intent_again_keeps_its_records() {
    const PROBE: &[u8] = b"meta:probe";
    for step in [
        FaultOp::Open,
        FaultOp::Write,
        FaultOp::SyncData,
        FaultOp::Rename,
    ] {
        let dir = TempDir::new().expect("dir");
        let deployment = {
            let engine = open(&dir);
            engine
                .put(Partition::Deployment, PROBE, b"mine")
                .expect("a record of this member");
            let id = engine.tree_id(Partition::Deployment);
            // An install that stopped before it replaced the tree.
            drop(
                engine
                    .begin_replacements(&[Partition::Deployment])
                    .expect("begin"),
            );
            assert_eq!(owed(&engine), [id]);

            let kept = engine.own_records(Partition::Deployment).expect("own");
            let faulty = FaultFs::new(StdFs);
            let injector = faulty.injector();
            for op in [step, FaultOp::RemoveFile] {
                injector.arm(FaultRule::new(
                    op,
                    Fault::Error(lsm_tree::io::ErrorKind::Other),
                ));
            }
            let intent = (
                RebuildTarget::Tree(id),
                encode_intent(Partition::Deployment, &kept).expect("encode"),
            );
            assert!(
                matches!(
                    write_intents(&faulty, dir.path(), &[intent], &engine.footprints),
                    Err(StorageError::Io(_))
                ),
                "{step:?} did not stop the write"
            );
            id
        };
        let engine = open(&dir);
        assert_eq!(
            engine
                .get(Partition::Deployment, PROBE)
                .expect("get")
                .as_deref(),
            Some(&b"mine"[..]),
            "stopped at {step:?}"
        );
        assert_eq!(owed(&engine), [deployment], "stopped at {step:?}");
    }
}

/// A member stopped while it writes the first intents of a group, before any
/// has its name, owes nothing at the next open: no tree was touched.
#[test]
fn a_member_stopped_before_its_intents_have_names_owes_nothing() {
    let dir = TempDir::new().expect("dir");
    {
        let engine = open(&dir);
        let faulty = FaultFs::new(StdFs);
        let injector = faulty.injector();
        for op in [FaultOp::Rename, FaultOp::RemoveFile] {
            injector.arm(FaultRule::new(
                op,
                Fault::Error(lsm_tree::io::ErrorKind::Other),
            ));
        }
        let intents: Vec<_> = ids(&engine, &[Partition::Schema, Partition::Node])
            .into_iter()
            .map(|id| (RebuildTarget::Tree(id), b"kept".to_vec()))
            .collect();
        write_intents(&faulty, dir.path(), &intents, &engine.footprints)
            .expect_err("stopped before the first name");
    }
    assert!(owed(&open(&dir)).is_empty());
}

/// Intents refused because a file of theirs cannot be made, on an endpoint
/// with a hard limit, take none of its room: what was charged for the files
/// goes back at once, not at the next open, whichever file of the group was
/// refused. The intent that stood stays whole, and the same write succeeds
/// once files can be made. The bytes of a file never made stayed charged,
/// and an endpoint short of room lost more of it with each refusal. A file
/// that cannot be removed is another matter: it may be there, and is charged.
#[test]
fn intents_never_made_take_no_room() {
    use crate::engine::config::{Durability, EndpointConfig, Media, Tier};

    let dir = TempDir::new().expect("dir");
    let footprints = Footprints::open(&[EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )
    .with_hard_limit_bytes(8 << 20)])
    .expect("footprints");
    let footprint = footprints.for_path(dir.path()).expect("a hard limit");
    let ns = crate::engine::scope::STORE_NAMESPACE;
    let id = TreeId::namespace(ns, Partition::Schema);
    let nodes = TreeId::namespace(ns, Partition::Node);
    // The schema's intent alone holds records; the nodes' stands beside it,
    // written before it when `after_nodes`.
    let ordered = |value: &[u8], after_nodes: bool| {
        let kept: Rows = vec![(b"meta:mine".to_vec(), value.to_vec())];
        let kept = encode_intent(Partition::Schema, &kept).expect("encode");
        assert!(!kept.is_empty());
        let mut group = [
            (RebuildTarget::Tree(id), kept),
            (RebuildTarget::Tree(nodes), Vec::new()),
        ];
        if after_nodes {
            group.reverse();
        }
        group
    };
    let intents = |value: &[u8]| ordered(value, false);
    let held = |value: &[u8]| {
        let kept = super::super::read_kept_rows(dir.path(), id)
            .expect("intent")
            .expect("records");
        assert_eq!(kept, [(b"meta:mine".to_vec(), value.to_vec())]);
    };
    write_intents(&StdFs, dir.path(), &intents(b"old"), &footprints).expect("the first intents");
    let (charged, room) = (footprint.charged(), footprint.growth_room());
    assert!(charged > 0, "the intents are charged");

    for made in [0, 1] {
        let fs = FaultFs::new(StdFs);
        fs.injector().arm(
            FaultRule::new(
                FaultOp::Open,
                Fault::Error(lsm_tree::io::ErrorKind::StorageFull),
            )
            .on_path(STAGED_INTENT_PREFIX)
            .skip(made),
        );
        // The file refused is the schema's: the one with records to charge.
        let group = ordered(b"new", made == 1);
        let e = write_intents(&fs, dir.path(), &group, &footprints).expect_err("a file is refused");
        assert!(e.is_out_of_room(), "{made} made: {e}");
        assert_eq!(footprint.charged(), charged, "{made} made");
        assert_eq!(footprint.growth_room(), room, "{made} made");
        held(b"old");
    }

    // The file is made and cannot be removed: its room stays taken.
    let fs = FaultFs::new(StdFs);
    for op in [FaultOp::SyncData, FaultOp::RemoveFile] {
        fs.injector().arm(FaultRule::new(
            op,
            Fault::Error(lsm_tree::io::ErrorKind::Other),
        ));
    }
    write_intents(&fs, dir.path(), &intents(b"new"), &footprints).expect_err("not synced");
    assert!(footprint.charged() > charged, "files that stay are charged");
    held(b"old");

    write_intents(&StdFs, dir.path(), &intents(b"new"), &footprints).expect("written again");
    held(b"new");
    assert_eq!(footprint.charged(), charged, "each file charged once");
}

/// Marking a tree owed again, with no records to keep yet, leaves an intent
/// that stands with the records it holds.
#[test]
fn an_intent_marked_again_keeps_the_records_it_holds() {
    let dir = TempDir::new().expect("dir");
    let engine = open(&dir);
    engine
        .put(Partition::Schema, b"meta:mine", b"kept")
        .expect("put");
    drop(
        engine
            .begin_replacements(&[Partition::Schema])
            .expect("begin"),
    );
    let id = engine.tree_id(Partition::Schema);
    super::super::write_rebuild_intent(dir.path(), RebuildTarget::Tree(id)).expect("mark again");
    let kept = super::super::read_kept_rows(dir.path(), id)
        .expect("intent")
        .expect("records");
    assert!(kept.iter().any(|(key, _)| key == b"meta:mine"));
}

/// A full disk under an intent is a refusal for room, which an install waits
/// out, and not a failure that stops the member.
#[test]
fn a_full_disk_under_an_intent_is_a_refusal_for_room() {
    let e = intent_error("sync", lsm_tree::io::ErrorKind::StorageFull.into());
    assert!(e.is_out_of_room(), "{e}");
    let e = intent_error("sync", lsm_tree::io::ErrorKind::PermissionDenied.into());
    assert!(!e.is_out_of_room(), "{e}");
}

/// Every partition of a copy that is a store lands as it is there, with no
/// repair left owed, and reads the same after a reopen. The deployment's
/// partitions install as a group of their own, as a snapshot's do.
#[test]
fn a_store_copied_tree_by_tree_reads_as_its_source() {
    let source_dir = TempDir::new().expect("dir");
    let source = open(&source_dir);
    for i in 0..300u32 {
        let key = format!("node:00:{i:08}");
        source
            .put(Partition::Node, key.as_bytes(), &i.to_be_bytes())
            .expect("put");
    }
    source
        .merge(
            Partition::Counter,
            b"counter:degree:1",
            &crate::engine::merge::encode_counter_delta(3),
        )
        .expect("merge");
    source
        .put(Partition::Blob, b"blob:1", &vec![7u8; 64 * 1024])
        .expect("blob");
    source.persist().expect("persist");
    source
        .delete(Partition::Node, b"node:00:00000007")
        .expect("delete");

    let target_dir = TempDir::new().expect("dir");
    let partitions = namespace_partitions();
    {
        let target = open(&target_dir);
        // Rows the copy does not hold go.
        target
            .put(Partition::Node, b"node:00:99999999", b"old")
            .expect("put");
        let copied = target
            .install_raft_image(
                &partitions,
                RowsCopy::of_store(&source),
                5,
                b"id-of-4",
                &[],
                None,
            )
            .expect("install");
        let expected: usize = partitions
            .iter()
            .map(|p| source.replicated_rows(*p).expect("rows").len())
            .sum();
        assert_eq!(copied, expected as u64);
        assert!(owed(&target).is_empty(), "nothing is owed");
        assert_eq!(target.any_under_repair(), None);
    }
    let target = open(&target_dir);
    for partition in partitions {
        assert_eq!(
            target.replicated_rows(partition).expect("rows"),
            source.replicated_rows(partition).expect("rows"),
            "{partition:?}"
        );
    }
}

/// The index tree is stored by this member's installations, handed out in an
/// order of its own: generations the member bound in another order than the
/// source land each under its own installation, under every tag. A tree takes
/// its new content in stored order, so rows streamed in the source's order
/// would be refused, or, bound afresh, would leave a reader without its copy.
#[test]
fn an_index_copied_from_a_store_lands_under_this_members_installations() {
    const GENERATIONS: [u64; 4] = [10, 20, 30, 40];
    let source_dir = TempDir::new().expect("dir");
    let source = open(&source_dir);
    let mut expected = BTreeMap::new();
    for tag in GENERATION_TAGS {
        for generation in GENERATIONS {
            for rest in [&b"a"[..], b"b"] {
                let key = entry(tag, generation, rest);
                source.put(Partition::Idx, &key, &key).expect("put");
                expected.insert(key.clone(), key);
            }
        }
    }

    let target_dir = TempDir::new().expect("dir");
    let target = open(&target_dir);
    // Bound in the opposite order, one of them only by the copy.
    for generation in [40, 30, 10] {
        target
            .put(
                Partition::Idx,
                &entry(GENERATION_TAGS[0], generation, b"old"),
                b"old",
            )
            .expect("put");
    }
    let before = target.installations().expect("catalog").current();
    target
        .install_raft_image(
            &[Partition::Idx],
            RowsCopy::of_store(&source),
            5,
            b"id-of-4",
            &[],
            None,
        )
        .expect("install");
    let read = |engine: &StorageEngine| -> BTreeMap<Vec<u8>, Vec<u8>> {
        engine
            .prefix_scan(Partition::Idx, &[])
            .expect("scan")
            .map(|guard| {
                let (key, value) = guard.into_owned().expect("pair");
                (key, value.to_vec())
            })
            .collect()
    };
    assert_eq!(read(&target), expected);
    let after = target.installations().expect("catalog").current();
    for generation in [10, 30, 40] {
        assert_eq!(
            after.installation(generation),
            before.installation(generation),
            "the installation of generation {generation} stays"
        );
    }
    drop(target);
    assert_eq!(read(&open(&target_dir)), expected, "after a reopen");
}

/// A generation the source knows and holds no entry of is not bound here: an
/// installation is handed out only for rows.
#[test]
fn a_generation_without_rows_takes_no_installation() {
    let source_dir = TempDir::new().expect("dir");
    let source = open(&source_dir);
    let gone = entry(GENERATION_TAGS[0], 10, b"a");
    source.put(Partition::Idx, &gone, b"a").expect("put");
    source.delete(Partition::Idx, &gone).expect("delete");
    source
        .put(Partition::Idx, &entry(GENERATION_TAGS[0], 20, b"a"), b"a")
        .expect("put");
    let target_dir = TempDir::new().expect("dir");
    let target = open(&target_dir);
    target
        .install_raft_image(
            &[Partition::Idx],
            RowsCopy::of_store(&source),
            5,
            b"id-of-4",
            &[],
            None,
        )
        .expect("install");
    let bindings = target.installations().expect("catalog").current();
    assert_eq!(bindings.installation(10), None);
    assert!(bindings.installation(20).is_some());
}

/// This member's own records stand through a replacement, over a row a copy
/// brings at their key, and between its rows in key order.
#[test]
fn a_members_own_records_stand_over_the_copys() {
    let dir = TempDir::new().expect("dir");
    let engine = open(&dir);
    engine
        .put(Partition::Schema, b"meta:mine", b"kept")
        .expect("put");
    let own_records = || engine.own_records(Partition::Schema).expect("own");
    let own = own_records();
    let stored = |value: &[u8]| crate::engine::revision::stamp(value, 5);
    let rows: Rows = vec![
        (b"schema:z".to_vec(), stored(b"first")),
        (b"meta:mine".to_vec(), stored(b"theirs")),
        (b"label:a".to_vec(), stored(b"a")),
        // The later of two rows at one key stands.
        (b"schema:z".to_vec(), stored(b"last")),
    ];
    let repair = engine
        .begin_partition_rebuild(Partition::Schema, &rows)
        .expect("replace");
    drop(repair);
    assert_eq!(own_records(), own);
    let get = |key: &[u8]| {
        engine
            .get(Partition::Schema, key)
            .expect("get")
            .map(|v| v.to_vec())
    };
    assert_eq!(get(b"meta:mine"), Some(b"kept".to_vec()));
    assert_eq!(get(b"label:a"), Some(b"a".to_vec()));
    assert_eq!(get(b"schema:z"), Some(b"last".to_vec()));
}

/// The intent holds the member's own records as the tree holds them when it
/// is replaced: one written after the group began, while an earlier tree was
/// replaced, is in it, so a crash after the replacement still has it.
#[test]
fn an_intent_holds_a_record_written_after_the_group_began() {
    let dir = TempDir::new().expect("dir");
    let engine = open(&dir);
    let mut group = engine
        .begin_replacements(&[Partition::Idx, Partition::Schema])
        .expect("begin");
    engine
        .put(Partition::Schema, b"meta:late", b"late")
        .expect("put");
    let rows = Rows::new();
    engine
        .replace_tree(
            Partition::Schema,
            RowsCopy::of_rows(&rows),
            &mut group[1],
            &RecordRoom::WITHIN_LIMIT,
        )
        .expect("replace");
    let kept = super::super::read_kept_rows(dir.path(), engine.tree_id(Partition::Schema))
        .expect("intent")
        .expect("records");
    assert!(
        kept.iter().any(|(key, _)| key == b"meta:late"),
        "the late record is in the intent"
    );
    assert!(
        engine
            .get(Partition::Schema, b"meta:late")
            .expect("get")
            .is_some(),
        "and in the tree"
    );
}

/// Damage the data of every table the tree `id` holds in the closed store at
/// `dir`, returning each file with the bytes it had. A tree keeps empty files
/// under the names of tables to come: a file without a byte is none yet, and
/// any other has to read as a table.
fn damage_tables(dir: &TempDir, id: TreeId) -> Vec<(PathBuf, Vec<u8>)> {
    let tables = dir.path().join(id.dir()).join("tables");
    let mut whole = Vec::new();
    for entry in std::fs::read_dir(&tables).expect("read the tables") {
        let path = entry.expect("entry").path();
        let bytes = std::fs::read(&path).expect("read a table");
        if bytes.is_empty() {
            continue;
        }
        let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
            .expect("read the table layout");
        let data = archive.toc().section(b"data").expect("data section");
        assert!(data.len() > 0, "the table holds a data block");
        let at = usize::try_from(data.pos()).expect("data position");
        let mut damaged = bytes.clone();
        damaged[at] ^= 0xFF;
        std::fs::write(&path, &damaged).expect("damage the table");
        whole.push((path, bytes));
    }
    assert!(!whole.is_empty(), "the tree has a table");
    whole
}

/// An install that fails inside the replacement of its second tree, whose
/// rows in the copy do not read back, owes a rebuild to the first two trees
/// and to none after them: the third holds what it held and is not owed, one
/// owed before the install stays owed, and the same holds after a restart.
/// The install is then repeated from a whole copy and leaves nothing owed.
#[test]
fn a_failed_install_owes_no_tree_it_did_not_come_to() {
    const GROUP: [Partition; 4] = [
        Partition::Node,
        Partition::Adj,
        Partition::EdgeProp,
        Partition::BlobRef,
    ];
    let source_dir = TempDir::new().expect("dir");
    let adj = {
        let source = open(&source_dir);
        for partition in GROUP {
            source
                .put(partition, b"row:theirs", b"theirs")
                .expect("put");
        }
        source.persist().expect("persist");
        source.tree_id(Partition::Adj)
    };
    let whole = damage_tables(&source_dir, adj);

    let install = |target: &StorageEngine, source: &StorageEngine| {
        target.install_raft_image(&GROUP, RowsCopy::of_store(source), 5, b"id-of-4", &[], None)
    };
    let get = |engine: &StorageEngine, partition, key: &[u8]| {
        engine
            .get(partition, key)
            .expect("get")
            .map(|value| value.to_vec())
    };
    let target_dir = TempDir::new().expect("dir");
    let still_owed;
    {
        let target = open(&target_dir);
        target
            .put(Partition::EdgeProp, b"row:mine", b"mine")
            .expect("put");
        // Owed since before the install.
        drop(
            target
                .begin_partition_rebuild(Partition::BlobRef, &Rows::new())
                .expect("an unfinished rebuild"),
        );
        let source = open(&source_dir);
        install(&target, &source).expect_err("the second tree's rows do not read back");

        let mut expected = ids(
            &target,
            &[Partition::Node, Partition::Adj, Partition::BlobRef],
        );
        expected.sort();
        still_owed = expected;
        let mut left = owed(&target);
        left.sort();
        assert_eq!(left, still_owed);
        assert!(!target.is_under_repair(target.tree_id(Partition::EdgeProp)));
        assert_eq!(
            get(&target, Partition::EdgeProp, b"row:mine"),
            Some(b"mine".to_vec())
        );
    }

    let target = open(&target_dir);
    let mut left = owed(&target);
    left.sort();
    assert_eq!(left, still_owed, "after a restart");
    assert_eq!(
        get(&target, Partition::EdgeProp, b"row:mine"),
        Some(b"mine".to_vec()),
        "after a restart"
    );
    assert_eq!(get(&target, Partition::EdgeProp, b"row:theirs"), None);

    for (path, bytes) in whole {
        std::fs::write(path, bytes).expect("mend the table");
    }
    let source = open(&source_dir);
    let rows = install(&target, &source).expect("the install repeated");
    assert_eq!(rows, GROUP.len() as u64);
    assert!(owed(&target).is_empty());
    assert_eq!(target.any_under_repair(), None);
    for partition in GROUP {
        assert_eq!(
            target.replicated_rows(partition).expect("rows"),
            source.replicated_rows(partition).expect("rows"),
            "{partition:?}"
        );
    }
}

/// An install one of whose trees is under another repair is refused before
/// anything changes: no tree is owed or held by it.
#[test]
fn an_install_over_a_running_repair_changes_nothing() {
    let source_dir = TempDir::new().expect("dir");
    let source = open(&source_dir);
    let target_dir = TempDir::new().expect("dir");
    let target = open(&target_dir);
    target
        .put(Partition::EdgeProp, b"row:mine", b"mine")
        .expect("put");
    let _running = target
        .enter_repair(target.tree_id(Partition::Adj))
        .expect("a repair");
    let failed = target.install_raft_image(
        &[Partition::Node, Partition::Adj, Partition::EdgeProp],
        RowsCopy::of_store(&source),
        5,
        b"id-of-4",
        &[],
        None,
    );
    assert!(
        matches!(failed, Err(StorageError::InvalidConfig(_))),
        "{failed:?}"
    );
    assert!(owed(&target).is_empty(), "no tree was replaced");
    assert!(!target.is_under_repair(target.tree_id(Partition::Node)));
    assert!(!target.is_under_repair(target.tree_id(Partition::EdgeProp)));
    assert_eq!(
        target
            .get(Partition::EdgeProp, b"row:mine")
            .expect("get")
            .as_deref(),
        Some(&b"mine"[..])
    );
}

/// A tree owed a rebuild before an install stays owed when the install fails
/// before it comes to that tree.
#[test]
fn a_withdrawn_replacement_keeps_an_earlier_debt() {
    let dir = TempDir::new().expect("dir");
    let engine = open(&dir);
    let rows = Rows::new();
    drop(
        engine
            .begin_partition_rebuild(Partition::Node, &rows)
            .expect("an unfinished rebuild"),
    );
    let node = engine.tree_id(Partition::Node);
    assert_eq!(owed(&engine), [node]);
    let group = engine
        .begin_replacements(&[Partition::Node, Partition::Adj])
        .expect("begin");
    engine.withdraw_replacements(group);
    assert_eq!(owed(&engine), [node]);
    assert!(engine.is_under_repair(node));
    assert!(!engine.is_under_repair(engine.tree_id(Partition::Adj)));
}

/// Bytes no codec shrinks.
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(len);
    out
}

/// A partition taken whole from a peer takes only the room admitted writes
/// leave: without it the tree stands as it was and stays owed, the write
/// lands in its room, and the copy is installed once there is more.
/// Bug prevented: the copy took the room, and the log met its limit with a
/// write it had already been promised for.
#[test]
fn a_whole_copy_leaves_admitted_writes_their_room() {
    use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
    use crate::engine::footprint::Admit;

    const PROMISED: u64 = 8 << 20;
    let dir = TempDir::new().expect("dir");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )
        .with_hard_limit_bytes(64 << 20),
    ]);
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .put(Partition::Node, b"row:old", b"old")
        .expect("put");
    engine.persist().expect("persist");
    let node = engine.tree_id(Partition::Node);
    let new = noise(4 << 20);
    // A copy holds the rows as the peer stores them.
    let copy = crate::engine::core::raft_coverage::PartitionCopy {
        rows: vec![(
            b"row:new".to_vec(),
            crate::engine::revision::stamp(&new, crate::engine::revision::UNKNOWN),
        )],
        position: None,
    };
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));

    let promised = engine
        .footprints()
        .admit(PROMISED, Admit::Client)
        .expect("room");
    // Less beside the promise than the rows take, more with it.
    footprint.set_limit(footprint.committed() + (2 << 20), 0);
    let refused = engine
        .install_partition(Partition::Node, &copy, true)
        .expect_err("the rows fit only in the promised room");
    assert!(refused.is_out_of_room(), "{refused}");
    let held = |key: &[u8]| engine.get(Partition::Node, key).expect("get");
    assert_eq!(held(b"row:old").as_deref(), Some(&b"old"[..]));
    assert_eq!(held(b"row:new"), None);
    assert_eq!(owed(&engine), [node], "the rebuild is still owed");

    // The write lands in the room it was promised.
    drop(promised);
    let landed = dir.path().join("landed");
    let charge = engine.footprints().file(&landed).expect("a charge");
    charge.grow_to(PROMISED).expect("the promised room");

    footprint.set_limit(64 << 20, 0);
    engine
        .install_partition(Partition::Node, &copy, true)
        .expect("room for the rows");
    assert_eq!(held(b"row:old"), None);
    assert!(held(b"row:new").as_deref() == Some(&new[..]), "the copy");
    assert!(owed(&engine).is_empty());
}

/// The consensus partition is never taken from a copy, whichever place it
/// has in the group, and the refusal changes nothing.
#[test]
fn the_consensus_partition_is_refused_before_anything_changes() {
    let dir = TempDir::new().expect("dir");
    let engine = open(&dir);
    assert!(matches!(
        engine.begin_replacements(&[Partition::Node, Partition::Raft]),
        Err(StorageError::InvalidConfig(_))
    ));
    assert!(owed(&engine).is_empty());
    assert_eq!(engine.any_under_repair(), None);
}
