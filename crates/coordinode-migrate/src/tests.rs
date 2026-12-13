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
