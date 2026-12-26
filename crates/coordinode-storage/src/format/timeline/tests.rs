use std::path::{Path, PathBuf};

use coordinode_core::graph::node::{
    NodeId, encode_node_history_prefix, encode_node_key, encode_temporal_node_key,
};
use coordinode_core::graph::node_history::{DirectoryValue, PreTimelineRow};

use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, SyncMethod, Tier};
use crate::engine::core::{Deployment, StorageEngine};
use crate::engine::footprint::Footprints;
use crate::engine::partition::Partition;
use crate::error::StorageError;
use crate::format::{MarkerLayout, marker_layout, write_marker};
use crate::oplog::{OplogEntry, OplogOp, SegmentWriter};

fn config(dir: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// Every file and directory under `dir`, relative path and bytes (none for a
/// directory), sorted: an empty directory a refused open made shows too.
fn snapshot_tree(dir: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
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

/// The marker as a release that predates the layout line leaves it: format
/// and revisions, nothing said of the temporal layout.
fn forget_layout(dir: &Path) {
    write_marker(
        dir,
        coordinode_core::version::engine_format_version(),
        MarkerLayout::Unverified,
        &Footprints::default(),
    )
    .expect("marker");
}

/// Write rows into the store at `dir`, in its one namespace, then close it.
fn write_rows(dir: &Path, write: impl FnOnce(&StorageEngine)) {
    let engine = StorageEngine::open(&config(dir)).expect("open");
    write(&engine);
    engine.persist().expect("persist");
}

fn assertion_key(node: NodeId, valid_from: i64, commit: u64) -> Vec<u8> {
    let mut key = encode_node_history_prefix(1, node, valid_from);
    key.extend_from_slice(&commit.to_be_bytes());
    key
}

/// A full-record assertion of the earlier layout: a state tag, no flags,
/// then a record.
fn old_assertion() -> Vec<u8> {
    vec![1, 0, 0x80]
}

/// Opening `dir` is refused for `row`, and leaves every file, directory
/// name and byte as it was.
fn assert_refused_unchanged(dir: &Path, row: PreTimelineRow) {
    let before = snapshot_tree(dir);
    match Deployment::open(&config(dir)) {
        Err(StorageError::PreTimelineLayout { row: found, .. }) => assert_eq!(found, row),
        Err(other) => panic!("refused for another reason: {other}"),
        Ok(_) => panic!("a store holding {row} opened"),
    }
    assert_eq!(
        before,
        snapshot_tree(dir),
        "the refused open changed the directory"
    );
}

/// A version of a temporal node beside node records, in a store whose marker
/// does not record its layout, is refused on a direct open before anything
/// changes. Bug prevented: a store of the earlier layout opened by a build
/// that serves its versions as no reader does, whatever tool was or was not
/// run on it first.
#[test]
fn a_version_beside_node_records_is_refused_on_open_unchanged() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rows(dir.path(), |engine| {
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                b"n",
            )
            .expect("an ordinary node");
        engine
            .put(
                Partition::Node,
                &encode_temporal_node_key(1, NodeId::from_raw(7), 10),
                b"v",
            )
            .expect("a version beside it");
    });
    forget_layout(dir.path());
    assert_refused_unchanged(dir.path(), PreTimelineRow::VersionBesideNodes);
}

/// A history whose first assertion is this build's directory entry and a
/// later one a full record of the earlier layout is refused: the whole
/// prefix is read, not its first key. Bug prevented: a store an interrupted
/// conversion left half moved taken for a converted one.
#[test]
fn a_history_mixing_directory_entries_and_full_records_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let node = NodeId::from_raw(7);
    write_rows(dir.path(), |engine| {
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 100),
                &DirectoryValue::Time.encode(),
            )
            .expect("a directory entry");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 200),
                &old_assertion(),
            )
            .expect("a full record");
    });
    forget_layout(dir.path());
    assert_refused_unchanged(dir.path(), PreTimelineRow::AssertionOutsideDirectory);
}

/// A row of the earlier layout in a namespace other than the one a store
/// opens bound to is found: every namespace the open would open is read.
#[test]
fn a_row_in_another_namespace_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let deployment = Deployment::open(&config(dir.path())).expect("open");
        let second = deployment.create_namespace("second").expect("namespace");
        let engine = deployment.engine(second).expect("engine");
        engine
            .put(
                Partition::Node,
                &encode_temporal_node_key(1, NodeId::from_raw(7), 10),
                b"v",
            )
            .expect("a version beside node records");
        engine.persist().expect("persist");
    }
    forget_layout(dir.path());
    assert_refused_unchanged(dir.path(), PreTimelineRow::VersionBesideNodes);
}

/// A store in this build's layout whose marker does not say so (as the
/// releases before the layout line wrote it) opens, its marker now records
/// the layout, and a version a tombstone hides is not taken for a live row.
#[test]
fn a_store_in_this_layout_without_the_line_opens_and_is_recorded() {
    let dir = tempfile::tempdir().expect("tempdir");
    let node = NodeId::from_raw(7);
    let hidden = encode_temporal_node_key(1, node, 10);
    write_rows(dir.path(), |engine| {
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                b"n",
            )
            .expect("an ordinary node");
        engine
            .put(Partition::NodeHistory, &hidden, b"v")
            .expect("a version in its timeline");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 100),
                &DirectoryValue::Time.encode(),
            )
            .expect("a directory entry");
        engine
            .put(Partition::Node, &hidden, b"v")
            .expect("a version beside node records");
        engine
            .delete(Partition::Node, &hidden)
            .expect("hidden by a tombstone");
    });
    forget_layout(dir.path());
    assert_eq!(
        marker_layout(dir.path()).expect("marker"),
        Some(MarkerLayout::Unverified)
    );
    drop(Deployment::open(&config(dir.path())).expect("opens"));
    assert_eq!(
        marker_layout(dir.path()).expect("marker"),
        Some(MarkerLayout::TimelineAndImplications)
    );
    drop(Deployment::open(&config(dir.path())).expect("opens again"));
}

/// A directory this build makes records its layout from the start.
#[test]
fn a_new_store_records_its_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    drop(Deployment::open(&config(dir.path())).expect("open"));
    assert_eq!(
        marker_layout(dir.path()).expect("marker"),
        Some(MarkerLayout::TimelineAndImplications)
    );
}

/// A log record writing `key` into the node partition.
fn node_insert(index: u64, key: Vec<u8>) -> OplogEntry {
    OplogEntry {
        ts: 1000 + index,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: crate::placement::partition_wire_tag(Partition::Node),
            key,
            value: b"v".to_vec(),
        }],
        is_migration: false,
        pre_images: None,
    }
}

/// The path of the segment of shard 0's log at `dir` starting at `first`.
fn segment_at(dir: &Path, first: u64) -> PathBuf {
    dir.join("oplog")
        .join("0")
        .join(format!("oplog-{first:020}.bin"))
}

fn write_segment(path: &Path, records: &[OplogEntry], sealed: bool) {
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    let first = records.first().map_or(1, |r| r.index);
    let mut writer = SegmentWriter::create(path, 0, first, SyncMethod::Full).expect("create");
    for r in records {
        writer.append(r).expect("append");
    }
    if sealed {
        writer.seal().expect("seal");
    } else {
        writer.flush_and_sync().expect("sync");
    }
}

/// Trees in this build's layout and a retained log holding a row of the
/// earlier one: refused, the log read covered or not. Bug prevented: a log a
/// stream hands from its start, or a member applies on catching up, carrying
/// the earlier layout past an open that read only the trees.
#[test]
fn a_row_only_the_retained_log_holds_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rows(dir.path(), |engine| {
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                b"n",
            )
            .expect("an ordinary node");
    });
    write_segment(
        &segment_at(dir.path(), 1),
        &[
            node_insert(1, encode_node_key(1, NodeId::from_raw(3))),
            node_insert(2, encode_temporal_node_key(1, NodeId::from_raw(7), 10)),
        ],
        true,
    );
    forget_layout(dir.path());
    assert_refused_unchanged(dir.path(), PreTimelineRow::VersionBesideNodes);
}

/// A sealed segment whose footer is whole and whose second record is
/// damaged is not taken for one read: the open fails and the marker does
/// not record the layout. Bug prevented: a reader that stops at the first
/// bad frame reporting the store read whole.
#[test]
fn a_damaged_record_in_a_sealed_segment_records_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rows(dir.path(), |_| {});
    let path = segment_at(dir.path(), 1);
    write_segment(
        &path,
        &[
            node_insert(1, encode_node_key(1, NodeId::from_raw(3))),
            node_insert(2, encode_node_key(1, NodeId::from_raw(4))),
            node_insert(3, encode_node_key(1, NodeId::from_raw(5))),
        ],
        true,
    );
    // A byte in the middle of the records, well past the first one and
    // before the footer.
    let mut bytes = std::fs::read(&path).expect("read");
    let at = bytes.len() / 2;
    bytes[at] ^= 0xFF;
    std::fs::write(&path, &bytes).expect("damage");
    forget_layout(dir.path());
    assert!(
        Deployment::open(&config(dir.path())).is_err(),
        "a store with a damaged log record opened"
    );
    assert_eq!(
        marker_layout(dir.path()).expect("marker"),
        Some(MarkerLayout::Unverified)
    );
}

/// A last segment cut short before its header was whole (a crash while it
/// was created) holds no entry, as the log's recovery finds: the store
/// opens. Bug prevented: the check refusing a store the log's own open
/// accepts.
#[test]
fn a_last_segment_without_a_whole_header_is_no_entry() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rows(dir.path(), |_| {});
    write_segment(
        &segment_at(dir.path(), 1),
        &[node_insert(1, encode_node_key(1, NodeId::from_raw(3)))],
        true,
    );
    std::fs::write(segment_at(dir.path(), 2), [0u8; 3]).expect("a cut header");
    forget_layout(dir.path());
    drop(Deployment::open(&config(dir.path())).expect("opens"));
    assert_eq!(
        marker_layout(dir.path()).expect("marker"),
        Some(MarkerLayout::TimelineAndImplications)
    );
}
