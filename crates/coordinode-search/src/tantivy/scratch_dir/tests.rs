use super::*;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};
use coordinode_storage::engine::footprint::allocation_ahead;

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
