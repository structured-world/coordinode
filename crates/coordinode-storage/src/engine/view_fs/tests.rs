use std::io::{Read as _, Write as _};

use super::*;

/// Every file under `dir` with its bytes, and every directory.
fn listing(dir: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    let mut out = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("list") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                out.push((path.clone(), None));
                dirs.push(path);
            } else {
                out.push((path.clone(), Some(std::fs::read(&path).expect("read"))));
            }
        }
    }
    out.sort();
    out
}

fn names(fs: &ViewFs, dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs
        .read_dir(dir)
        .expect("read_dir")
        .into_iter()
        .map(|entry| entry.file_name)
        .collect();
    names.sort();
    names
}

fn read(fs: &ViewFs, path: &Path) -> Vec<u8> {
    let mut bytes = Vec::new();
    fs.open(path, &FsOpenOptions::new().read(true))
        .expect("open")
        .read_to_end(&mut bytes)
        .expect("read");
    bytes
}

/// Whatever is written, made, renamed or removed through the view, the
/// host keeps its files, their names and their bytes; the view shows the
/// changes.
#[test]
fn the_host_keeps_what_it_held_whatever_the_view_changes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    std::fs::create_dir(root.join("tables")).expect("dir");
    std::fs::write(root.join("manifest"), b"one").expect("write");
    std::fs::write(root.join("lock"), b"").expect("write");
    std::fs::write(root.join("tables/1"), b"table one").expect("write");
    std::fs::write(root.join("tables/2"), b"table two").expect("write");
    let before = listing(root);

    let fs = ViewFs::new();
    // Appending to a file of the host writes a copy.
    fs.open(&root.join("manifest"), &FsOpenOptions::new().append(true))
        .expect("open")
        .write_all(b" two")
        .expect("write");
    assert_eq!(read(&fs, &root.join("manifest")), b"one two");
    // A new file, in a directory of the host and in a new one.
    fs.open(
        &root.join("tables/3"),
        &FsOpenOptions::new().write(true).create_new(true),
    )
    .expect("create")
    .write_all(b"table three")
    .expect("write");
    fs.create_dir_all(&root.join("blobs")).expect("mkdir");
    fs.open(
        &root.join("blobs/1"),
        &FsOpenOptions::new().write(true).create(true),
    )
    .expect("create");
    // A file of the host renamed is read under its new name, where it lies.
    fs.rename(&root.join("tables/1"), &root.join("tables/9"))
        .expect("rename");
    assert_eq!(read(&fs, &root.join("tables/9")), b"table one");
    assert!(!fs.exists(&root.join("tables/1")).expect("exists"));
    // A file of the host removed is gone from the view.
    fs.remove_file(&root.join("tables/2")).expect("remove");
    assert!(
        fs.open(&root.join("tables/2"), &FsOpenOptions::new().read(true))
            .is_err()
    );
    assert!(fs.remove_file(&root.join("tables/2")).is_err());
    // A name of the host cannot be created anew.
    assert!(
        fs.open(
            &root.join("lock"),
            &FsOpenOptions::new().write(true).create_new(true)
        )
        .is_err()
    );

    assert_eq!(names(&fs, &root.join("tables")), ["3", "9"]);
    assert_eq!(names(&fs, root), ["blobs", "lock", "manifest", "tables"]);
    fs.remove_dir_all(&root.join("tables")).expect("remove");
    assert_eq!(names(&fs, root), ["blobs", "lock", "manifest"]);
    assert!(!fs.exists(&root.join("tables/3")).expect("exists"));
    // The directory made again holds nothing the host has under the name.
    fs.create_dir_all(&root.join("tables")).expect("mkdir");
    assert_eq!(names(&fs, &root.join("tables")), [] as [&str; 0]);

    drop(fs);
    assert_eq!(listing(root), before);
}
