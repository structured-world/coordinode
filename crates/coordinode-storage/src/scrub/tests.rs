use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use std::path::PathBuf;
use tempfile::TempDir;

fn test_engine() -> (StorageEngine, TempDir) {
    let dir = TempDir::new().expect("failed to create temp dir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("failed to open engine");
    (engine, dir)
}

/// Recursively collect every regular file under `root`.
fn collect_files(root: &std::path::Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(root).expect("read_dir");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// The largest regular file under `root` — after flushing a few hundred values,
/// that is the SST holding the data (far bigger than manifest / version files).
fn largest_file(root: &std::path::Path) -> PathBuf {
    let mut files = Vec::new();
    collect_files(root, &mut files);
    files
        .into_iter()
        .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .expect("at least one file on disk after persist")
}

#[test]
fn scrub_config_defaults() {
    let config = ScrubConfig::default();
    // A pass reads every block, so a scrub runs only where it is enabled.
    assert!(!config.enabled);
    assert_eq!(config.interval, Duration::from_secs(7 * 24 * 3600));
    assert_eq!(config.throttle, None);
    assert_eq!(config.parallelism, 1);
}

#[test]
fn scrub_empty_engine() {
    use lsm_tree::AbstractTree as _;
    let (engine, _dir) = test_engine();
    let report = scrub_all(&engine, &ScrubConfig::default()).expect("scrub failed");
    // No data written: the only tables on disk are the catalog's, made
    // durable when the store created its namespace. Each is verified and
    // none is corrupt.
    let tables: usize = engine
        .coordinator()
        .trees()
        .iter()
        .map(|(_, tree)| tree.table_count())
        .sum();
    assert_eq!(report.sst_files_checked as usize, tables);
    assert!(!report.has_errors());
    assert_eq!(report.tree_counts.len(), engine.coordinator().trees().len());
}

#[test]
fn scrub_clean_data_reports_no_errors() {
    let (engine, _dir) = test_engine();

    for i in 0..200u32 {
        engine
            .put(Partition::Node, &i.to_be_bytes(), b"node_data")
            .expect("put node");
    }
    for i in 0..120u32 {
        engine
            .put(Partition::Adj, &i.to_be_bytes(), b"adj_data")
            .expect("put adj");
    }
    engine.persist().expect("persist");

    let report = scrub_all(&engine, &ScrubConfig::default()).expect("scrub failed");
    assert!(!report.has_errors(), "clean data must scrub clean");
    // Flushed data produced at least one SST with at least one block.
    assert!(report.sst_files_checked > 0, "expected flushed SSTs");
    assert!(report.blocks_checked > 0, "expected verified blocks");
    assert_eq!(report.tree_counts.len(), engine.coordinator().trees().len());
    assert!(report.duration.as_nanos() > 0);
}

#[test]
fn scrub_single_partition_clean() {
    let (engine, _dir) = test_engine();

    for i in 0..64u32 {
        engine
            .put(
                Partition::Schema,
                format!("label:{i}").as_bytes(),
                b"schema",
            )
            .expect("put");
    }
    engine.persist().expect("persist");

    let (blocks, ssts, errors) =
        scrub_partition(&engine, Partition::Schema, &ScrubConfig::default())
            .expect("scrub partition");
    assert!(blocks > 0);
    assert!(ssts > 0);
    assert!(errors.is_empty());
}

#[test]
fn scrub_with_throttle_runs_clean() {
    let (engine, _dir) = test_engine();
    for i in 0..100u32 {
        engine
            .put(Partition::Node, &i.to_be_bytes(), b"v")
            .expect("put");
    }
    engine.persist().expect("persist");

    let config = ScrubConfig {
        throttle: Some(Duration::from_millis(1)),
        parallelism: 2,
        ..ScrubConfig::default()
    };
    let report = scrub_all(&engine, &config).expect("throttled scrub");
    assert!(!report.has_errors());
    assert!(report.sst_files_checked > 0);
}

/// The whole point of the rewrite: an on-disk corruption is REPORTED (collected
/// into the report), and the scan still returns `Ok` — it does not abort on the
/// first bad block (the previous implementation propagated the first error via
/// `?`, masking everything after it).
#[test]
fn scrub_reports_disk_corruption_without_aborting() {
    let (engine, dir) = test_engine();

    for i in 0..300u32 {
        engine
            .put(Partition::Node, &i.to_be_bytes(), b"payload-bytes-padding")
            .expect("put");
    }
    engine.persist().expect("persist");

    // Flip bytes across the largest table of the Node partition, simulating
    // silent bit rot. Several offsets, so one lands in a data block whatever
    // the table's layout puts around it.
    let victim = largest_file(
        &dir.path()
            .join(engine.tree_id(Partition::Node).dir())
            .join("tables"),
    );
    let mut bytes = std::fs::read(&victim).expect("read sst");
    let n = bytes.len();
    for at in [n / 8, n / 4, n / 2] {
        bytes[at] ^= 0xFF;
    }
    std::fs::write(&victim, &bytes).expect("write corrupted sst");

    // Scan completes (Ok) and surfaces the corruption rather than bailing.
    let report = scrub_all(&engine, &ScrubConfig::default()).expect("scrub must not abort");
    assert!(
        report.has_errors(),
        "corrupted block must be reported, got a clean report"
    );
    for error in &report.errors {
        assert_eq!(
            error.tree,
            engine.tree_id(Partition::Node),
            "the corrupt block is in the Node partition"
        );
        assert_eq!(
            error.file.as_deref(),
            Some(victim.as_path()),
            "only the damaged table is named: {error:?}"
        );
    }
}

/// A partition keeping large values in blob files has them checked too: bit
/// rot in a blob file is reported like one in a table, so the repair that
/// follows a scrub finds the partition damaged.
#[test]
fn scrub_reports_a_corrupt_blob_file() {
    let (engine, dir) = test_engine();
    let value = vec![0xA5u8; 16 * 1024];
    for i in 0..32u32 {
        engine
            .put(Partition::Blob, &i.to_be_bytes(), &value)
            .expect("put");
    }
    engine.persist().expect("persist");

    // The values went to the partition's blob files, not its tables.
    let victim = largest_file(
        &dir.path()
            .join(engine.tree_id(Partition::Blob).dir())
            .join("blobs"),
    );
    let mut bytes = std::fs::read(&victim).expect("read blob file");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&victim, &bytes).expect("write corrupted blob file");

    let (_, _, errors) = scrub_partition(&engine, Partition::Blob, &ScrubConfig::default())
        .expect("scrub must not abort");
    assert!(
        !errors.is_empty(),
        "a corrupt blob file at {} scrubbed clean",
        victim.display()
    );
    for error in &errors {
        assert_eq!(
            error.file.as_deref(),
            Some(victim.as_path()),
            "only the damaged blob file is named: {error:?}"
        );
        assert!(error.corrupt, "{error:?}");
    }
}

/// A table the system refuses to read is reported, but not as corrupt: the
/// bytes were never seen, and the same check finds them whole once the refusal
/// is gone. The same table with a rotten byte, and gone altogether, is corrupt.
#[test]
fn scrub_tells_an_unreadable_table_from_a_corrupt_one() {
    use lsm_tree::fs::{Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};
    let dir = TempDir::new().expect("tempdir");
    let faults = std::sync::Arc::new(FaultInjector::new());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
    .with_fs(std::sync::Arc::new(FaultFs::with_injector(
        StdFs,
        std::sync::Arc::clone(&faults),
    )));
    let engine = StorageEngine::open(&config).expect("open");
    for i in 0..300u32 {
        engine
            .put(Partition::Node, &i.to_be_bytes(), b"payload-bytes-padding")
            .expect("put");
    }
    engine.persist().expect("persist");
    let tables = dir
        .path()
        .join(engine.tree_id(Partition::Node).dir())
        .join("tables");
    let corrupt = || -> Vec<bool> {
        let (_, _, errors) = scrub_partition(&engine, Partition::Node, &ScrubConfig::default())
            .expect("scrub must not abort");
        errors.iter().map(|error| error.corrupt).collect()
    };
    let (damaged, unread) = (
        |found: &[bool]| found.contains(&true),
        |found: &[bool]| !found.is_empty() && !found.contains(&true),
    );

    for op in [FaultOp::Open, FaultOp::Read, FaultOp::ReadAt] {
        let refused = Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied);
        faults.arm(FaultRule::new(op, refused).on_path(tables.display().to_string()));
    }
    let found = corrupt();
    assert!(unread(&found), "refused to be read: {found:?}");
    faults.clear();
    assert!(corrupt().is_empty(), "read again, it is whole");

    let victim = largest_file(&tables);
    let mut bytes = std::fs::read(&victim).expect("read sst");
    let n = bytes.len();
    for at in [n / 8, n / 4, n / 2] {
        bytes[at] ^= 0xFF;
    }
    std::fs::write(&victim, &bytes).expect("write corrupted sst");
    let found = corrupt();
    assert!(damaged(&found), "rotten: {found:?}");

    std::fs::remove_file(&victim).expect("remove");
    let found = corrupt();
    assert!(damaged(&found), "gone: {found:?}");
}

#[test]
fn scrub_report_error_flag() {
    let with = ScrubReport {
        blocks_checked: 100,
        sst_files_checked: 4,
        tree_counts: vec![],
        errors: vec![VerifyError {
            tree: crate::engine::scope::TreeId::system(Partition::Deployment),
            file: None,
            corrupt: true,
            message: "checksum mismatch".to_string(),
        }],
        duration: Duration::from_millis(50),
    };
    assert!(with.has_errors());

    let without = ScrubReport {
        errors: vec![],
        ..with.clone()
    };
    assert!(!without.has_errors());
}
