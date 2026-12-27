use super::*;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};
use coordinode_storage::engine::footprint::allocation_ahead;
use tantivy::HasLen;

use crate::tantivy::TextIndex;

const UNIT: usize = 4096;

/// The account of an endpoint at `root` held to `limit` bytes.
fn limited(root: &Path, limit: u64) -> Footprints {
    let endpoint = EndpointConfig::new("ep", root, Media::Ssd, Durability::Durable, Tier::Warm)
        .with_hard_limit_bytes(limit)
        .with_recovery_reserve_bytes(0);
    Footprints::open(&[endpoint]).unwrap()
}

fn charged(footprints: &Footprints) -> u64 {
    footprints.iter().map(|f| f.charged()).sum()
}

/// A write that failed leaves its staged file behind, and a longer one is
/// then refused for room: the staged file is still on disk and still
/// charged. The next write that fits replaces it, and only what that write
/// left is charged. Bug prevented: the staged file was given back before the
/// refusal, and other files took the room it still held.
#[test]
fn a_staged_file_left_by_a_failed_write_stays_charged_until_replaced() {
    let dir = tempfile::tempdir().unwrap();
    // Room for the 24 units written last with as much ahead of them, not for
    // the 16 left before them as well.
    let limit = 60 * UNIT;
    let footprints = limited(dir.path(), limit as u64);
    let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
    let (target, staged) = (dir.path().join("meta"), dir.path().join("meta.staged"));
    assert_eq!(allocation_ahead(24 * UNIT as u64), 24 * UNIT as u64);

    // A directory in the target's place fails the rename.
    std::fs::create_dir(&target).unwrap();
    scratch
        .atomic_write(Path::new("meta"), &vec![1u8; 16 * UNIT])
        .unwrap_err();
    assert!(staged.exists());
    let left = charged(&footprints);
    assert!(left >= 16 * UNIT as u64, "{left}");

    // Past the limit whatever is charged: no room for it even with the staged
    // file given back.
    let refused = scratch
        .atomic_write(Path::new("meta"), &vec![2u8; limit + UNIT])
        .unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::StorageFull);
    assert_eq!(std::fs::read(&staged).unwrap(), vec![1u8; 16 * UNIT]);
    assert_eq!(charged(&footprints), left);

    std::fs::remove_dir(&target).unwrap();
    let data = vec![3u8; 24 * UNIT];
    scratch.atomic_write(Path::new("meta"), &data).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), data);
    assert!(!staged.exists());
    let replaced = charged(&footprints);
    assert!(replaced >= 24 * UNIT as u64, "{replaced}");
    assert!(replaced < left + 24 * UNIT as u64, "{replaced}");
}

/// A file of `units` filled with `byte`, written as an index writes one.
fn write_file(scratch: &ScratchDirectory, name: &str, byte: u8, units: usize) {
    let mut writer = scratch.open_write(Path::new(name)).unwrap();
    writer.write_all(&vec![byte; units * UNIT]).unwrap();
    writer.terminate().unwrap();
}

/// A slice from the middle of the file `name`, the handles it was read
/// through dropped.
fn slice_of(scratch: &ScratchDirectory, name: &str) -> OwnedBytes {
    let file = scratch.open_read(Path::new(name)).unwrap();
    let bytes = file.read_bytes().unwrap();
    bytes.slice(UNIT..3 * UNIT)
}

/// A file removed while a slice of it is held keeps its blocks, and its
/// charge: another file that does not fit beside them is refused, and fits
/// once the last slice goes. Bug prevented: the removal gave the bytes back
/// at once, and growth passed the limit by whatever searches still mapped.
#[test]
fn a_removed_file_stays_charged_while_a_slice_of_it_is_held() {
    let dir = tempfile::tempdir().unwrap();
    // Room for the 24 units written last with as much ahead of them, not for
    // the 16 removed before them as well.
    let footprints = limited(dir.path(), 60 * UNIT as u64);
    let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
    write_file(&scratch, "segment", 1, 16);
    let written = charged(&footprints);
    assert!(written >= 16 * UNIT as u64, "{written}");
    let slice = slice_of(&scratch, "segment");
    let last = slice.clone();

    scratch.delete(Path::new("segment")).unwrap();
    assert!(!dir.path().join("segment").exists());
    drop(slice);
    assert_eq!(last.as_slice(), vec![1u8; 2 * UNIT]);
    let next = vec![2u8; 24 * UNIT];
    let refused = scratch.atomic_write(Path::new("next"), &next).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::StorageFull);
    assert_eq!(charged(&footprints), written);

    drop(last);
    assert_eq!(charged(&footprints), 0);
    scratch.atomic_write(Path::new("next"), &next).unwrap();
    assert_eq!(std::fs::read(dir.path().join("next")).unwrap(), next);
}

/// A name whose file was removed while a slice of it is held opens nothing,
/// and charges nothing more, until a file is made under it; without a limit
/// too, where nothing is charged. Bug prevented: the name went on opening the
/// removed file for as long as any search held a piece of it.
#[test]
fn a_removed_name_opens_nothing_while_a_slice_of_its_file_is_held() {
    let dir = tempfile::tempdir().unwrap();
    for footprints in [limited(dir.path(), 1 << 20), Footprints::default()] {
        let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
        write_file(&scratch, "segment", 1, 16);
        let written = charged(&footprints);
        let slice = slice_of(&scratch, "segment");
        scratch.delete(Path::new("segment")).unwrap();

        let opened = scratch.open_read(Path::new("segment"));
        assert!(
            matches!(opened, Err(OpenReadError::FileDoesNotExist(_))),
            "{opened:?}"
        );
        assert_eq!(charged(&footprints), written);
        assert_eq!(slice.as_slice(), vec![1u8; 2 * UNIT]);
        drop(slice);
        assert_eq!(charged(&footprints), 0);
    }
}

/// A file made under the name of a removed one whose slice is still held is
/// read as itself, and each keeps its own charge: letting the slice of the
/// removed file go gives back that file's bytes alone. Bug prevented: the
/// name opened again returned the removed file, charged as the new one.
#[test]
fn a_name_made_anew_reads_and_charges_its_own_file() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = limited(dir.path(), 1 << 20);
    let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
    write_file(&scratch, "segment", 1, 16);
    let old = charged(&footprints);
    let slice = slice_of(&scratch, "segment");
    scratch.delete(Path::new("segment")).unwrap();

    write_file(&scratch, "segment", 2, 4);
    let new = allocated_at(&dir.path().join("segment")).unwrap();
    assert_eq!(charged(&footprints), old + new);
    let renewed = slice_of(&scratch, "segment");
    assert_eq!(renewed.as_slice(), vec![2u8; 2 * UNIT]);
    let length = scratch.open_read(Path::new("segment")).unwrap().len();
    assert_eq!(length, 4 * UNIT);
    assert_eq!(slice.as_slice(), vec![1u8; 2 * UNIT]);
    assert_eq!(charged(&footprints), old + new);

    drop(slice);
    assert_eq!(charged(&footprints), new);
    assert_eq!(renewed.as_slice(), vec![2u8; 2 * UNIT]);
    scratch.delete(Path::new("segment")).unwrap();
    assert_eq!(charged(&footprints), new);
    drop(renewed);
    assert_eq!(charged(&footprints), 0);
}

/// A file written atomically reads as its last content, and only that content
/// is charged.
#[test]
fn an_atomically_replaced_file_reads_and_charges_its_last_content() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = limited(dir.path(), 1 << 20);
    let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
    for (byte, units) in [(1u8, 16), (2, 4), (3, 8)] {
        let data = vec![byte; units * UNIT];
        scratch.atomic_write(Path::new("meta"), &data).unwrap();
        assert_eq!(scratch.atomic_read(Path::new("meta")).unwrap(), data);
        let held = allocated_at(&dir.path().join("meta")).unwrap();
        assert_eq!(charged(&footprints), held);
    }
}

/// A removal Windows refuses, for a handle that shares no deletion, leaves
/// the file and its charge with its name, whatever mapping of it goes
/// meanwhile; the removal that succeeds later gives the bytes back.
#[cfg(windows)]
#[test]
fn a_mapped_file_that_cannot_be_removed_stays_charged() {
    use std::os::windows::fs::OpenOptionsExt;
    // FILE_SHARE_READ | FILE_SHARE_WRITE, without FILE_SHARE_DELETE.
    const NO_DELETE: u32 = 0x1 | 0x2;
    let dir = tempfile::tempdir().unwrap();
    let footprints = limited(dir.path(), 1 << 20);
    let scratch = ScratchDirectory::open(dir.path(), footprints.clone()).unwrap();
    write_file(&scratch, "segment", 1, 16);
    let written = charged(&footprints);
    let slice = slice_of(&scratch, "segment");
    let held = OpenOptions::new()
        .read(true)
        .share_mode(NO_DELETE)
        .open(dir.path().join("segment"))
        .unwrap();

    scratch.delete(Path::new("segment")).unwrap_err();
    assert!(dir.path().join("segment").exists());
    assert_eq!(charged(&footprints), written);

    drop(slice);
    assert_eq!(charged(&footprints), written);
    drop(held);
    scratch.delete(Path::new("segment")).unwrap();
    assert_eq!(charged(&footprints), 0);
}

/// An index made anew over a directory that cannot be cleared fails with
/// what is left still charged; once it can be, the index is made and only its
/// own files are charged. Bug prevented: the failure gave back every file
/// under the directory, those still on disk too. A file in the directory's
/// place refuses the removal on every platform.
#[test]
fn a_directory_that_cannot_be_cleared_stays_charged() {
    let dir = tempfile::tempdir().unwrap();
    let index_dir = dir.path().join("index");
    std::fs::write(&index_dir, vec![1u8; 256 * UNIT]).unwrap();
    let footprints = limited(dir.path(), 64 << 20);
    let left = charged(&footprints);
    assert!(left >= 256 * UNIT as u64, "{left}");

    let create =
        || TextIndex::create_scratch(&index_dir, 15_000_000, Some("none"), footprints.clone());
    assert!(create().is_err());
    assert!(index_dir.is_file());
    assert_eq!(charged(&footprints), left);

    std::fs::remove_file(&index_dir).unwrap();
    std::fs::create_dir(&index_dir).unwrap();
    let index = create().unwrap();
    let held = charged(&footprints);
    assert!(
        held > 0 && held < left,
        "{held} of the files it was made of"
    );
    drop(index);
}
