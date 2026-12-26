use std::path::Path;

use coordinode_storage::format::MARKER_FILE;

use crate::BACKUP_DIR;
use crate::test_support::{journal_record, named_frame, write_segment};

/// Every directory with an engine format marker is a store to migrate,
/// wherever the server keeps it: the data directory, its checkpoints, and
/// the capture a Raft snapshot is served from. A directory without the
/// marker and the run's own backup are not stores.
#[test]
fn every_marked_store_under_the_data_directory_is_found() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path();
    let mark = |p: &Path| {
        std::fs::create_dir_all(p).expect("dir");
        std::fs::write(p.join(MARKER_FILE), b"x").expect("marker");
    };
    mark(data);
    mark(&data.join("checkpoints/ckpt-1"));
    mark(&data.join("raft-snapshot/0001-0010.capt"));
    mark(&data.join(BACKUP_DIR).join("run1"));
    std::fs::create_dir_all(data.join("snapshot-capture")).expect("dir");
    std::fs::create_dir_all(data.join("node/tables")).expect("dir");

    let mut found = crate::stores(data).expect("stores");
    found.sort();
    let mut expected = vec![
        data.to_path_buf(),
        data.join("checkpoints/ckpt-1"),
        data.join("raft-snapshot/0001-0010.capt"),
    ];
    expected.sort();
    assert_eq!(found, expected);
}

/// Every file and directory under `dir`, relative path and bytes (none for a
/// directory), sorted: an empty backup directory a run made shows too.
fn snapshot_tree(dir: &Path) -> Vec<(std::path::PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(std::path::PathBuf, Option<Vec<u8>>)>) {
        for entry in std::fs::read_dir(dir).expect("list") {
            let path = entry.expect("entry").path();
            let relative = path.strip_prefix(root).expect("inside").to_path_buf();
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(&path).expect("read"))));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// A store at `data` holding one ordinary node and, when `version_beside`,
/// a temporal version beside it as releases before 0.14 kept it; its marker
/// as the releases before the layout line wrote it.
fn write_store(data: &Path, version_beside: bool) {
    use coordinode_core::graph::node::{NodeId, encode_node_key, encode_temporal_node_key};
    use coordinode_storage::engine::partition::Partition;
    {
        let engine = coordinode_storage::engine::core::StorageEngine::open(
            &coordinode_storage::engine::config::StorageConfig::single_directory(data),
        )
        .expect("open");
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                b"n",
            )
            .expect("an ordinary node");
        if version_beside {
            engine
                .put(
                    Partition::Node,
                    &encode_temporal_node_key(1, NodeId::from_raw(7), 10),
                    b"v",
                )
                .expect("a version beside node records");
        }
        engine.persist().expect("persist");
    }
    coordinode_storage::format::write_marker(
        data,
        coordinode_core::version::engine_format_version(),
        coordinode_storage::format::MarkerLayout::Unverified,
        &coordinode_storage::engine::footprint::Footprints::default(),
    )
    .expect("marker");
}

/// A store holding the temporal layout before 0.14 is refused by the
/// report and by a run, each naming it, and a run refused this way makes no
/// backup: every file and directory keeps its name and bytes. Bug
/// prevented: a run that refuses the directory only after it made its
/// backup, or reports success over a store the server refuses to open.
#[test]
fn a_store_in_the_earlier_temporal_layout_is_refused_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_store(&data, true);
    let before = snapshot_tree(&data);

    let found = crate::survey(&data).expect("report");
    let refused: Vec<_> = crate::refusals(&found).collect();
    assert_eq!(refused.len(), 1, "{:?}", findings(&found));
    assert!(
        refused[0].detail.contains("beside node records"),
        "{}",
        refused[0].detail
    );
    assert_eq!(
        before,
        snapshot_tree(&data),
        "the report changed the directory"
    );

    let found = crate::apply(&data, "run").expect("a run");
    assert_eq!(crate::refusals(&found).count(), 1, "{:?}", findings(&found));
    assert_eq!(
        before,
        snapshot_tree(&data),
        "the refused run changed the directory"
    );
}

/// A store in this build's layout whose marker does not record it is found
/// to need nothing: the report and a run change nothing, make no backup and
/// leave the marker as it was, so the server's own open is what records it.
/// Bug prevented: a run with nothing to rewrite copying the store into a
/// backup, or a report writing the marker it was asked about.
#[test]
fn a_store_in_this_layout_needs_nothing_and_is_left_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    write_store(&data, false);
    let before = snapshot_tree(&data);

    let found = crate::survey(&data).expect("report");
    assert!(findings(&found).is_empty(), "{:?}", findings(&found));
    let found = crate::apply(&data, "run").expect("a run");
    assert!(findings(&found).is_empty(), "{:?}", findings(&found));
    assert_eq!(before, snapshot_tree(&data), "the directory changed");
}

/// Every finding of a report or a run, each named with its migration.
fn findings<'f>(
    found: &'f [(&'static crate::Migration, Vec<crate::Finding>)],
) -> Vec<(&'static str, &'f crate::Finding)> {
    found
        .iter()
        .flat_map(|(migration, findings)| findings.iter().map(|f| (migration.name, f)))
        .collect()
}

/// A store the server's open would refuse before it writes is refused by
/// the report and by a run for the open's reason, and both change nothing
/// and make no backup: a marker without the revisions line, a tree at the
/// top level beside a marker that records the layout, an unfinished
/// restore's primary claim. Bug prevented: the tool reporting a store fit
/// that the server then refuses, because it checked less than the open.
#[test]
fn a_store_the_open_refuses_is_refused_by_the_tool_untouched() {
    // Each case writes the directory at the path it is given.
    type Make = fn(&Path);
    let cases: [(&str, Make); 3] = [
        ("revisions", |data| {
            write_store(data, false);
            std::fs::write(
                data.join(MARKER_FILE),
                format!("{}\n", coordinode_core::version::engine_format_version()),
            )
            .expect("marker");
        }),
        ("flat tree", |data| {
            write_store(data, false);
            coordinode_storage::format::write_marker(
                data,
                coordinode_core::version::engine_format_version(),
                coordinode_storage::format::MarkerLayout::TimelineAndImplications,
                &coordinode_storage::engine::footprint::Footprints::default(),
            )
            .expect("marker");
            std::fs::create_dir_all(data.join("schema")).expect("a tree at the top level");
        }),
        ("unfinished restore", |data| {
            // A restore claims an empty directory, which then holds its claim
            // and the format marker; dropped without its finish, the claim
            // stays as a crash leaves it.
            std::fs::create_dir_all(data).expect("mkdir");
            let config = coordinode_storage::engine::config::StorageConfig::single_directory(data);
            drop(coordinode_storage::format::begin_restore(&config, 7).expect("claim"));
        }),
    ];
    for (name, make) in cases {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = dir.path().join("data");
        make(&data);
        let before = snapshot_tree(&data);
        let found = crate::survey(&data).expect("report");
        assert_eq!(
            crate::refusals(&found).count(),
            1,
            "{name}: {:?}",
            findings(&found)
        );
        let found = crate::apply(&data, "run").expect("a run");
        assert_eq!(
            crate::refusals(&found).count(),
            1,
            "{name}: {:?}",
            findings(&found)
        );
        assert_eq!(
            before,
            snapshot_tree(&data),
            "{name}: the directory changed"
        );
    }
}

/// Whether a report or a run refused the directory: by name as an error
/// (a store without a marker), or as a refusal it reports and stops at.
fn refused(outcome: anyhow::Result<Vec<(&'static crate::Migration, Vec<crate::Finding>)>>) -> bool {
    outcome.map_or(true, |found| crate::refusals(&found).next().is_some())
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
        assert!(refused(crate::survey(&data)), "{name}: the report refuses");
        assert!(refused(crate::apply(&data, "run")), "{name}: a run refuses");
        assert_eq!(
            before,
            snapshot_tree(&data),
            "{name}: the directory changed"
        );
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

/// A file kept again under the same run (a run redone after it stopped
/// between keeping a file and replacing it) leaves both the file and its
/// backup as they were: the backup already names the file's own bytes, and
/// a copy onto that name would truncate the file through the shared link.
#[test]
fn keeping_a_file_twice_leaves_the_file_and_its_backup_intact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path();
    let path = data.join("oplog/0/oplog-00000000000000000001.bin");
    write_segment(&path, &[journal_record(1, named_frame(1, 101))], true);
    let before = std::fs::read(&path).expect("read");
    let backup = crate::Backup::create(data, "run1").expect("the run's backup");
    let kept = backup.keep(&path).expect("keep");
    backup.keep(&path).expect("keep again");
    assert_eq!(
        std::fs::read(&path).expect("read"),
        before,
        "the file changed"
    );
    assert_eq!(
        std::fs::read(&kept).expect("read"),
        before,
        "the backup changed"
    );
}
