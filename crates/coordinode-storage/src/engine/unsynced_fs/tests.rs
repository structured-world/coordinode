use std::io::{Read as _, Write as _};

use lsm_tree::fs::{CountingFs, StdFs, WriteOrigin};

use super::*;

/// Every way a tree has to sync ends here: none reaches the file system
/// below, and what was written reads back all the same. The same calls on
/// the file system below are counted, so the zero is not of a counter that
/// sees none of them.
#[test]
fn no_sync_reaches_the_file_system_below() {
    let dir = tempfile::tempdir().expect("tempdir");
    let below = Arc::new(CountingFs::new(Arc::new(StdFs)));
    let every_sync = |fs: &dyn Fs, name: &str| {
        let path = dir.path().join(name);
        let options = FsOpenOptions::new().write(true).create_new(true);
        let mut file = fs.open(&path, &options).expect("create");
        file.write_all(b"kept").expect("write");
        file.sync_all().expect("sync");
        file.sync_data().expect("sync");
        file.sync_all_with(SyncMode::Full).expect("sync");
        file.sync_data_with(SyncMode::Normal).expect("sync");
        fs.sync_directory(dir.path()).expect("sync");
        fs.sync_directory_with(dir.path(), SyncMode::Normal)
            .expect("sync");
        fs.sync_device(dir.path()).expect("sync");
        assert!(fs.sync_device_noting(dir.path()).is_ok());
        let targets = [
            SyncTarget::FileData {
                path: &path,
                origin: WriteOrigin::FlushTable,
                mode: SyncMode::Normal,
            },
            SyncTarget::Folder {
                path: dir.path(),
                mode: SyncMode::Normal,
            },
        ];
        assert!(fs.sync_many(&targets).is_ok());
        let mut read = Vec::new();
        fs.open(&path, &FsOpenOptions::new().read(true))
            .expect("open")
            .read_to_end(&mut read)
            .expect("read");
        assert_eq!(read, b"kept");
    };

    every_sync(&UnsyncedFs::new(Arc::clone(&below) as Arc<dyn Fs>), "a");
    let unsynced = below.stats().snapshot();
    assert_eq!(unsynced.syncs(), 0);
    assert_eq!(unsynced.files().bytes, 4, "the write itself went through");

    every_sync(below.as_ref(), "b");
    let synced = below.stats().snapshot();
    assert_eq!(synced.syncs(), 10, "one for each call and each target");
}
