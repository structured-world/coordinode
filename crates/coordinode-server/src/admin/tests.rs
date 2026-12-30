use super::decompressing_reader;
use std::io::{Read, Write};
use std::sync::Arc;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

#[test]
fn gzip_input_is_transparently_decompressed() {
    let plain = b"hello\nworld\n";
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(plain).unwrap();
    let gz = enc.finish().unwrap();
    let mut r = decompressing_reader(std::io::Cursor::new(gz)).unwrap();
    let mut out = Vec::new();
    r.read_to_end(&mut out).unwrap();
    assert_eq!(out, plain);
}

/// The report of an offline Raft reset gives a position to the voters the
/// member applied alone: one that only an unfinished snapshot names is said
/// to be of that snapshot. Bug prevented: all of them were printed as applied
/// from the entry of the first.
#[test]
fn a_voter_of_an_unfinished_snapshot_is_not_reported_as_applied() {
    use coordinode_raft::storage::{CommittedLeaderId, LogId, offline_reset::Survey};
    let applied = LogId::new(
        CommittedLeaderId {
            term: 1,
            node_id: 1,
        },
        7,
    );
    let mut survey = Survey {
        member: None,
        voters: vec![1, 2],
        membership_at: Some(applied),
        known_voters: vec![1, 2, 3],
        vote: None,
        committed: None,
        purged: None,
        catch_up: None,
        applied: None,
        segments: Vec::new(),
        record_history: Vec::new(),
    };
    let standing = format!("[1, 2] (applied from {:?})", Some(applied));
    assert_eq!(
        super::describe_voters(&survey),
        format!("{standing}; [3] named by a snapshot whose install did not finish")
    );
    survey.known_voters = vec![1, 2];
    assert_eq!(super::describe_voters(&survey), standing);
}

/// The backup an offline Raft reset takes first copies a member's data
/// directory whole: every file at every depth with its bytes, synced on
/// every platform (a read-only handle cannot be flushed on Windows, and a
/// directory cannot be opened there at all).
#[test]
fn a_reset_backup_copies_a_data_directory_whole() {
    let root = tempfile::tempdir().unwrap();
    let from = root.path().join("data");
    std::fs::create_dir_all(from.join("oplog/0")).unwrap();
    std::fs::write(from.join("top.bin"), b"top").unwrap();
    std::fs::write(from.join("oplog/0/segment.bin"), b"segment bytes").unwrap();
    std::fs::create_dir_all(from.join("empty")).unwrap();
    let to = root.path().join("backup/endpoint");

    super::copy_tree(&from, &to).expect("the copy succeeds and is synced");

    assert_eq!(std::fs::read(to.join("top.bin")).unwrap(), b"top");
    assert_eq!(
        std::fs::read(to.join("oplog/0/segment.bin")).unwrap(),
        b"segment bytes"
    );
    assert!(to.join("empty").is_dir());
}

/// A backup path that reaches into an endpoint through another spelling of
/// it (a symbolic link on its way; on Windows the `\\?\` form canonical
/// paths take) still lies inside that endpoint: the backup is refused before
/// anything is created, instead of copying the endpoint into itself until the
/// disk fills.
#[cfg(unix)]
#[test]
fn a_reset_backup_inside_an_endpoint_through_a_link_is_refused_before_it_starts() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    std::fs::create_dir_all(data.join("oplog/0")).unwrap();
    std::fs::write(data.join("oplog/0/segment.bin"), b"segment").unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&data, &link).unwrap();
    let backup = link.join("backup");

    let refused = super::copy_endpoints(&single_endpoint(&data), &backup);

    assert!(refused.is_err(), "a backup inside its endpoint is refused");
    assert!(
        !data.join("backup").exists(),
        "nothing is created before the refusal"
    );
}

/// A backup path written plainly inside an endpoint is refused before
/// anything is created, on every platform: on Windows the endpoint's
/// canonical path takes the `\\?\` form a plain absolute path lacks, and on
/// macOS the temporary directory itself sits behind a link.
#[test]
fn a_reset_backup_inside_an_endpoint_is_refused_before_it_starts() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    std::fs::create_dir_all(data.join("oplog/0")).unwrap();
    std::fs::write(data.join("oplog/0/segment.bin"), b"segment").unwrap();
    let backup = data.join("nested").join("backup");

    let refused = super::copy_endpoints(&single_endpoint(&data), &backup);

    assert!(refused.is_err(), "a backup inside its endpoint is refused");
    assert!(
        !data.join("nested").exists(),
        "nothing is created before the refusal"
    );
}

/// A read-only file is backed up like any other, read-only still, its copy
/// synced through the handle that wrote it.
#[test]
fn a_reset_backup_copies_a_read_only_file() {
    let root = tempfile::tempdir().unwrap();
    let from = root.path().join("data");
    std::fs::create_dir_all(&from).unwrap();
    let file = from.join("sealed.bin");
    std::fs::write(&file, b"sealed").unwrap();
    let mut permissions = std::fs::metadata(&file).unwrap().permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&file, permissions).unwrap();
    let to = root.path().join("backup");

    super::copy_tree(&from, &to).expect("a read-only file is copied");

    let copied = to.join("sealed.bin");
    assert_eq!(std::fs::read(&copied).unwrap(), b"sealed");
    assert!(std::fs::metadata(&copied).unwrap().permissions().readonly());
    // The temporary directory's removal needs its files writable on Windows.
    for path in [&file, &copied] {
        let mut writable = std::fs::metadata(path).unwrap().permissions();
        #[expect(
            clippy::permissions_set_readonly_false,
            reason = "a test's own files, made removable"
        )]
        writable.set_readonly(false);
        std::fs::set_permissions(path, writable).unwrap();
    }
}

/// A copy of a file only its owner may read (0600) exists with that mode
/// from the moment it is created: the bytes it holds when the copy fails
/// part-way are no more readable to other local users than the source's.
#[cfg(unix)]
#[test]
fn a_reset_backups_partial_copy_is_no_more_readable_than_its_source() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let copy = root.path().join("partial.bin");

    let created = super::create_copy(&copy, &std::fs::Permissions::from_mode(0o600)).unwrap();

    // Created, nothing written yet: what a copy that fails at once leaves.
    drop(created);
    assert_eq!(
        std::fs::metadata(&copy).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

/// A data directory only its owner may enter (0700) is backed up into a
/// directory with the same mode: the backup's files are not reachable by
/// other local users through it.
#[cfg(unix)]
#[test]
fn a_reset_backup_keeps_a_private_directorys_mode() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let from = root.path().join("data");
    std::fs::create_dir_all(from.join("oplog")).unwrap();
    std::fs::write(from.join("oplog/segment.bin"), b"segment").unwrap();
    for dir in [&from, &from.join("oplog")] {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let to = root.path().join("backup");

    super::copy_tree(&from, &to).expect("a private directory is copied");

    for dir in [&to, &to.join("oplog")] {
        assert_eq!(
            std::fs::metadata(dir).unwrap().permissions().mode() & 0o777,
            0o700,
            "{}",
            dir.display()
        );
    }
}

/// A read-only directory (0555) with files in it is backed up whole: its
/// copy is filled first and takes the read-only mode only afterwards.
#[cfg(unix)]
#[test]
fn a_reset_backup_copies_a_read_only_directory_with_files() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let from = root.path().join("data");
    let sealed = from.join("sealed");
    std::fs::create_dir_all(&sealed).unwrap();
    std::fs::write(sealed.join("segment.bin"), b"segment").unwrap();
    std::fs::set_permissions(&sealed, std::fs::Permissions::from_mode(0o555)).unwrap();
    let to = root.path().join("backup");

    let copied = super::copy_tree(&from, &to);

    let copy = to.join("sealed");
    let result = copied
        .map_err(|e| e.to_string())
        .and_then(|()| std::fs::read(copy.join("segment.bin")).map_err(|e| e.to_string()));
    let mode = std::fs::metadata(&copy).map(|m| m.permissions().mode() & 0o777);
    // The temporary directory's removal needs both writable again.
    for dir in [&sealed, &copy] {
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755));
    }
    assert_eq!(result.as_deref(), Ok(&b"segment"[..]));
    assert_eq!(mode.ok(), Some(0o555));
}

/// A file every user may read but none may write (0444) is backed up like
/// any other, its mode kept, the copy still synced.
#[cfg(unix)]
#[test]
fn a_reset_backup_copies_a_read_only_file_and_keeps_its_mode() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let from = root.path().join("data");
    std::fs::create_dir_all(&from).unwrap();
    let file = from.join("sealed.bin");
    std::fs::write(&file, b"sealed").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o444)).unwrap();
    let to = root.path().join("backup");

    super::copy_tree(&from, &to).expect("a read-only file is copied");

    let copied = to.join("sealed.bin");
    assert_eq!(std::fs::read(&copied).unwrap(), b"sealed");
    assert_eq!(
        std::fs::metadata(&copied).unwrap().permissions().mode() & 0o777,
        0o444
    );
}

#[test]
fn uncompressed_input_passes_through() {
    let plain = b"{\"type\":\"node\"}\n";
    let mut r = decompressing_reader(std::io::Cursor::new(plain.to_vec())).unwrap();
    let mut out = Vec::new();
    r.read_to_end(&mut out).unwrap();
    assert_eq!(out, plain);
}

#[test]
fn zstd_magic_is_rejected_with_guidance() {
    let zstd = vec![0x28u8, 0xb5, 0x2f, 0xfd, 0, 0, 0, 0];
    match decompressing_reader(std::io::Cursor::new(zstd)) {
        Err(e) => assert!(e.to_string().contains("zstd"), "got: {e}"),
        Ok(_) => panic!("expected zstd rejection"),
    }
}

// ── Backup and restore of one namespace ──

/// A logical backup naming a namespace exports that namespace alone, and a
/// restore naming one writes it, created in a store that holds none: two
/// namespaces' rows never cross. A store of several namespaces is not backed
/// up without naming one, and a raft-snapshot backup or restore, which holds
/// the whole deployment, takes no namespace.
#[test]
fn a_logical_backup_and_restore_carry_one_namespace() {
    use coordinode_embed::backup::BackupFormat;
    let source = tempfile::tempdir().expect("source");
    {
        let database = coordinode_embed::Database::open(source.path()).expect("open");
        database.create_namespace("a").expect("create a");
        database.create_namespace("b").expect("create b");
        for (name, value) in [("a", 1), ("b", 2)] {
            database
                .session(name)
                .expect("session")
                .execute_cypher(&format!("CREATE (:Owned {{v: {value}}})"))
                .expect("write");
        }
    }
    let data_dir = source.path().display().to_string();
    let out = tempfile::tempdir().expect("out");
    let file = out.path().join("a.json").display().to_string();
    super::run_backup(
        data_dir.clone(),
        None,
        file.clone(),
        BackupFormat::Json,
        Some("a".into()),
    )
    .expect("backup of a");
    assert!(
        super::run_backup(
            data_dir.clone(),
            None,
            out.path().join("all.json").display().to_string(),
            BackupFormat::Json,
            None,
        )
        .is_err(),
        "a store of several namespaces is backed up one namespace at a time"
    );
    assert!(
        super::run_backup(
            data_dir,
            None,
            out.path().join("a.snap").display().to_string(),
            BackupFormat::RaftSnapshot,
            Some("a".into()),
        )
        .is_err()
    );

    let target = tempfile::tempdir().expect("target");
    super::run_restore(
        target.path().display().to_string(),
        None,
        file.clone(),
        BackupFormat::Json,
        Some("c".into()),
        Vec::new(),
        false,
    )
    .expect("restore into c");
    assert!(
        super::run_restore(
            target.path().display().to_string(),
            None,
            file,
            BackupFormat::RaftSnapshot,
            Some("c".into()),
            Vec::new(),
            false,
        )
        .is_err()
    );
    let mut restored =
        coordinode_embed::Database::open_namespace(single_endpoint(target.path()), "c", false)
            .expect("open c");
    let rows = restored
        .execute_cypher("MATCH (n:Owned) RETURN n.v AS v")
        .expect("read");
    assert_eq!(rows.len(), 1, "a's row alone");
    assert_eq!(
        rows[0].get("v"),
        Some(&coordinode_core::graph::types::Value::Int(1))
    );
}

/// A store with a tree known to have lost rows is not backed up: the command
/// rebuilds nothing, so it is refused each time, before it makes the output
/// file. The same store backs up while nothing is owed. Bug prevented: the
/// backup of what was left of the tree passed for a whole one.
#[test]
fn a_store_owed_a_rebuild_is_not_backed_up() {
    use coordinode_embed::backup::BackupFormat;
    let source = tempfile::tempdir().expect("source");
    {
        let mut database = coordinode_embed::Database::open(source.path()).expect("open");
        database
            .execute_cypher("CREATE (:Owned {v: 1})")
            .expect("write");
    }
    let data_dir = source.path().display().to_string();
    let out = tempfile::tempdir().expect("out");
    let back_up = |name: &str| {
        let file = out.path().join(name);
        let output = file.display().to_string();
        let done = super::run_backup(data_dir.clone(), None, output, BackupFormat::Json, None);
        (done.map_err(|e| e.to_string()), file)
    };
    let (whole, file) = back_up("whole.json");
    whole.expect("nothing is owed yet");
    assert!(file.exists());

    {
        let database = coordinode_embed::Database::open(source.path()).expect("open again");
        let engine = database.engine();
        engine
            .deployment()
            .owe_rebuild(engine.tree_id(Partition::Node))
            .expect("record the damage");
    }
    let owed = coordinode_storage::error::StorageError::RebuildOwed {
        path: data_dir.clone(),
    };
    for attempt in ["first.json", "second.json"] {
        let (refused, file) = back_up(attempt);
        let refused = refused.expect_err("backed up without the rows it lost");
        assert!(refused.contains(&owed.to_string()), "{attempt}: {refused}");
        assert!(!file.exists(), "{attempt}: an output file was made");
    }
}

// ── Maintenance commands open the directory the way the server does ──

/// Wall-clock microseconds plus a wide margin: opening an engine allocates
/// timestamps and re-anchors the oracle to the wall clock, so a test that
/// drives the clock itself has to start in the future.
fn future_base() -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_micros();
    u64::try_from(now).expect("fits") + 1_000_000_000_000
}

fn single_endpoint(path: &std::path::Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        path,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn put_at(engine: &StorageEngine, key: &[u8], value: &[u8], commit_ts: u64) {
    engine
        .apply_proposal_at(
            &coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: value.to_vec(),
            }]),
            commit_ts,
        )
        .expect("apply");
}

/// `coordinode compact` must leave the history the window was holding.
///
/// The maintenance commands work on the directory a server writes, so they
/// have to open it the way the server does: with an oracle, because that is
/// what tells the engine its seqnos are a clock and makes the retention
/// window mean anything. Opened with a plain counter the window is inert,
/// the watermark jumps to the newest seqno, and the first compaction folds
/// every version underneath it: an operator command that silently ends time
/// travel over the whole window.
#[tokio::test]
async fn compact_keeps_the_time_travel_window() {
    const KEY: &[u8] = b"node:00:00000001";
    let base = future_base();
    let dir = tempfile::tempdir().expect("tempdir");
    let config = single_endpoint(dir.path());
    // Between the two writes and well inside the window: it resolves to v1.
    let inside = base + 2_500;

    {
        let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(base)));
        let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
        engine.set_retention_window(std::time::Duration::from_secs(3_600));

        // Each version seals into its own table, so the compaction below has
        // something to merge: a lone table is never rewritten.
        put_at(&engine, KEY, b"v1", base + 1_000);
        engine.persist().expect("seal v1");
        put_at(&engine, KEY, b"v2", base + 3_000);
        engine.persist().expect("seal v2");

        assert_eq!(
            engine
                .snapshot_get(&inside, Partition::Node, KEY)
                .expect("read")
                .map(|v| v.to_vec()),
            Some(b"v1".to_vec()),
            "the window covers the older version before the maintenance run"
        );
        engine.persist().expect("persist");
    }

    crate::run_with(
        crate::ServerBuilder::new(),
        crate::cli::Command::Compact {
            data_dir: dir.path().display().to_string(),
            config_path: None,
        },
    )
    .await
    .expect("compact");

    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
        base + 4_000,
    )));
    let engine = StorageEngine::open_with_oracle(&config, oracle).expect("reopen");
    engine.set_retention_window(std::time::Duration::from_secs(3_600));

    assert_eq!(
        engine
            .snapshot_get(&inside, Partition::Node, KEY)
            .expect("read inside the window after the maintenance run")
            .map(|v| v.to_vec()),
        Some(b"v1".to_vec()),
        "a compaction run by the maintenance command folded history the window holds"
    );
    assert_eq!(
        engine
            .snapshot_get(&(base + 3_500), Partition::Node, KEY)
            .expect("read")
            .map(|v| v.to_vec()),
        Some(b"v2".to_vec()),
        "the live version survives the maintenance run"
    );
}
