use super::*;
use crate::oplog::entry::OplogOp;
use crate::oplog::segment::FOOTER_SIZE;

fn make_entry(index: u64, ts: u64) -> OplogEntry {
    OplogEntry {
        ts,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 1,
            key: format!("k{index}").into_bytes(),
            value: b"v".to_vec(),
        }],
        is_migration: false,
        pre_images: None,
    }
}

/// The on-disk segment filename is a backup / recovery contract:
/// once shipped, external tooling depends on it. Pin the exact
/// shape so an accidental change to `segment_path` /
/// `parse_first_index` fails loudly here.
#[test]
fn segment_filename_is_canonical_contract() {
    let dir = Path::new("/oplog");
    let name = |idx| {
        segment_path(dir, idx)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned)
            .expect("utf8 filename")
    };
    // `oplog-<first_index:020>.bin` — 20-digit zero-padded first_index.
    assert_eq!(name(1), "oplog-00000000000000000001.bin");
    assert_eq!(name(u64::MAX), "oplog-18446744073709551615.bin");

    // first_index round-trips out of the name.
    for idx in [0u64, 1, 42, 1_000_000, u64::MAX] {
        assert_eq!(
            parse_first_index(&segment_path(dir, idx)),
            Some(idx),
            "round-trip failed for {idx}",
        );
    }

    // 20-digit zero-pad makes lexicographic filename order == index
    // order (what recovery relies on to locate a segment by index).
    assert!(
        name(2) > name(1) && name(1_000_000) > name(999_999),
        "lexicographic filename order must match first_index order",
    );
}

/// A cut in the middle of a sealed segment keeps exactly the entries below
/// it, across a reopen, removes the segments above it, and takes appends at
/// the cut index afterwards.
#[test]
fn truncate_from_cuts_in_place_and_survives_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 3, 3600).expect("open");
        for i in 1..=10u64 {
            mgr.append(&make_entry(i, i * 10)).expect("append");
        }
        mgr.flush().expect("flush");
        mgr.truncate_from(5).expect("truncate");
        let kept: Vec<u64> = mgr
            .read_range(0, 100)
            .expect("read")
            .iter()
            .map(|e| e.index)
            .collect();
        assert_eq!(kept, vec![1, 2, 3, 4]);
    }
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 3, 3600).expect("reopen");
    let kept: Vec<u64> = mgr
        .read_range(0, 100)
        .expect("read")
        .iter()
        .map(|e| e.index)
        .collect();
    assert_eq!(kept, vec![1, 2, 3, 4]);
    mgr.append(&make_entry(5, 999)).expect("append at the cut");
    mgr.flush().expect("flush");
    let after = mgr.read_range(5, 6).expect("read");
    assert_eq!(after.iter().map(|e| e.ts).collect::<Vec<_>>(), vec![999]);
}

/// Indices left in the log at `dir` after a reopen.
fn reopened_indices(dir: &Path) -> Vec<u64> {
    let mut mgr = OplogManager::open(dir, 0, 64 * 1024 * 1024, 3, 3600).expect("reopen");
    mgr.read_range(0, 100)
        .expect("read")
        .iter()
        .map(|e| e.index)
        .collect()
}

/// A log of entries 1..=10 in segments of three: [1-3] [4-6] [7-9] [10].
fn three_per_segment(dir: &Path) {
    let mut mgr = OplogManager::open(dir, 0, 64 * 1024 * 1024, 3, 3600).expect("open");
    for i in 1..=10u64 {
        mgr.append(&make_entry(i, i * 10)).expect("append");
    }
    mgr.flush().expect("flush");
}

/// A crash after the cut removed the newer segments but before it shortened
/// the one the cut falls in leaves an unbroken prefix with part of the
/// removed suffix after it, never a gap; cutting again finishes the job.
#[test]
fn a_crash_before_the_boundary_cut_leaves_a_prefix_the_next_cut_finishes() {
    let dir = tempfile::tempdir().expect("tempdir");
    three_per_segment(dir.path());
    // The removals truncate_from(5) makes first, newest first.
    std::fs::remove_file(segment_path(dir.path(), 10)).expect("remove [10]");
    std::fs::remove_file(segment_path(dir.path(), 7)).expect("remove [7-9]");
    assert_eq!(reopened_indices(dir.path()), vec![1, 2, 3, 4, 5, 6]);

    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 3, 3600).expect("open");
    mgr.truncate_from(5).expect("cut again");
    drop(mgr);
    assert_eq!(reopened_indices(dir.path()), vec![1, 2, 3, 4]);
}

/// A crash while the boundary segment is re-sealed, after it was shortened
/// but before its footer is whole, leaves a segment the open recovers as one
/// cut off mid-write: the entries below the cut stay, nothing above returns.
#[test]
fn a_crash_while_resealing_the_boundary_keeps_the_entries_below_the_cut() {
    for footer_written in [0, FOOTER_SIZE / 2] {
        let dir = tempfile::tempdir().expect("tempdir");
        three_per_segment(dir.path());
        let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 3, 3600).expect("open");
        mgr.truncate_from(5).expect("truncate");
        drop(mgr);
        let boundary = segment_path(dir.path(), 4);
        let sealed_len = std::fs::metadata(&boundary).expect("stat").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&boundary)
            .and_then(|f| f.set_len(sealed_len - FOOTER_SIZE + footer_written))
            .expect("tear the footer");
        assert_eq!(
            reopened_indices(dir.path()),
            vec![1, 2, 3, 4],
            "footer bytes written before the crash: {footer_written}"
        );
    }
}

fn test_manager(dir: &Path) -> OplogManager {
    OplogManager::open(
        dir,
        0,                // shard_id
        64 * 1024 * 1024, // max_bytes
        50_000,           // max_entries
        7 * 24 * 3600,    // retention_secs
    )
    .expect("open manager")
}

#[test]
fn append_and_read_range() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..10u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    let entries = mgr.read_range(0, 10).expect("read_range");
    assert_eq!(entries.len(), 10);
    for (i, e) in entries.iter().enumerate() {
        assert_eq!(e.index, i as u64, "index mismatch at position {i}");
    }
}

#[test]
fn read_range_partial_window() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..20u64 {
        mgr.append(&make_entry(i, 2000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    let entries = mgr.read_range(5, 15).expect("read_range");
    assert_eq!(entries.len(), 10);
    assert_eq!(entries[0].index, 5);
    assert_eq!(entries[9].index, 14);
}

/// The active segment is readable without sealing it, flushed or not.
#[test]
fn read_range_reads_the_active_writer() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..5u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
    }
    let entries = mgr.read_range(0, 5).expect("read_range");
    assert_eq!(
        entries.iter().map(|e| e.index).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    let entries = mgr.read_range(2, 4).expect("read_range");
    assert_eq!(entries.iter().map(|e| e.index).collect::<Vec<_>>(), [2, 3]);
    assert_eq!(
        mgr.sealed.len(),
        0,
        "a read must not seal the active segment"
    );
}

/// A replicated log is read after nearly every append (to ship entries and
/// to apply them). A read that sealed the active segment left one segment
/// per read, and every read then decoded the whole log again: each write
/// cost more than the one before it.
#[test]
fn reading_the_tail_does_not_split_the_log() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..200u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
        mgr.flush().expect("flush");
        let read = mgr.read_range(i, i + 1).expect("read tail");
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].index, i);
    }
    assert_eq!(mgr.sealed.len(), 0, "reads split the log into segments");
    let all = mgr.read_range(0, u64::MAX).expect("read all");
    assert_eq!(all.len(), 200);
}

/// A range spanning sealed segments and the active one comes back whole and
/// in order, and a start inside a later segment skips the earlier ones.
#[test]
fn read_range_spans_sealed_and_active_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..30u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
        if i % 10 == 9 && i < 29 {
            mgr.rotate().expect("rotate");
        }
    }
    assert_eq!(mgr.sealed.len(), 2);
    let indexes = |v: Vec<OplogEntry>| v.iter().map(|e| e.index).collect::<Vec<_>>();
    assert_eq!(
        indexes(mgr.read_range(8, 23).expect("span")),
        (8..23).collect::<Vec<_>>()
    );
    assert_eq!(
        indexes(mgr.read_range(15, u64::MAX).expect("from the middle")),
        (15..30).collect::<Vec<_>>()
    );
    assert!(mgr.read_range(30, 40).expect("past the end").is_empty());
}

/// Thirty entries in three segments of ten, the newest active.
fn three_segments(dir: &Path) -> OplogManager {
    let mut mgr = test_manager(dir);
    for i in 0..30u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
        if i % 10 == 9 && i < 29 {
            mgr.rotate().expect("rotate");
        }
    }
    mgr
}

fn indexes_read(read: StorageResult<Option<Vec<OplogEntry>>>) -> Vec<u64> {
    read.expect("read")
        .expect("no cut")
        .iter()
        .map(|e| e.index)
        .collect()
}

/// A planned read is carried out without the manager, which meanwhile goes
/// on appending and seals the segment the plan read frames of: the read
/// returns what was planned, the frames still where the plan found them.
#[test]
fn a_planned_read_returns_what_was_planned_while_the_log_grows() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = three_segments(dir.path());
    let plan = mgr.plan_read(5, 28).expect("plan");
    for i in 30..35u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
    }
    mgr.rotate()
        .expect("seal the segment the plan reads frames of");
    assert_eq!(indexes_read(plan.read_std()), (5..28).collect::<Vec<_>>());
}

/// A read planned before the log was cut back is not trusted: the files may
/// hold other entries under the same names since, so the reader plans again.
#[test]
fn a_read_planned_before_a_cut_is_planned_again() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = three_segments(dir.path());
    let plan = mgr.plan_read(0, u64::MAX).expect("plan");
    mgr.truncate_from(15).expect("cut");
    assert!(plan.read_std().expect("read").is_none());
    assert_eq!(
        indexes_read(mgr.plan_read(0, u64::MAX).expect("plan again").read_std()),
        (0..15).collect::<Vec<_>>()
    );
}

/// A segment a purge removed after the read was planned held only entries
/// below the purge point, which the reader keeps to: the read passes over
/// it. A segment gone without a purge is a hole, and the read fails.
#[test]
fn only_a_purge_lets_a_planned_segment_go_missing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = three_segments(dir.path());
    let plan = mgr.plan_read(0, u64::MAX).expect("plan");
    assert_eq!(mgr.purge_before(10).expect("purge"), 1);
    assert_eq!(indexes_read(plan.read_std()), (10..30).collect::<Vec<_>>());

    let plan = mgr.plan_read(0, u64::MAX).expect("plan");
    let (_, sealed) = mgr.sealed.first().expect("a sealed segment").clone();
    std::fs::remove_file(&sealed).expect("remove a segment behind the log");
    assert!(
        plan.read_std().is_err(),
        "a hole in the log is not passed over"
    );
}

/// A read of the active segment's entries opens no sealed segment: the last
/// sealed one ends where the active one begins. Its file is removed here, so
/// a read that opened it fails.
#[test]
fn a_read_of_the_active_tail_opens_no_sealed_segment() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());
    for i in 0..10u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");
    for i in 10..15u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
    }
    let (_, sealed) = mgr.sealed.last().expect("a sealed segment").clone();
    std::fs::remove_file(&sealed).expect("remove the sealed segment");

    let indexes = |v: Vec<OplogEntry>| v.iter().map(|e| e.index).collect::<Vec<_>>();
    assert_eq!(
        indexes(mgr.read_range(10, u64::MAX).expect("the active tail")),
        (10..15).collect::<Vec<_>>()
    );
    assert_eq!(
        indexes(mgr.read_range(12, 14).expect("inside the active segment")),
        vec![12, 13]
    );
}

/// The sync method the manager is given is the one each new segment uses,
/// across a rotation too; unset, it is the full flush.
#[test]
fn every_new_segment_uses_the_managers_sync_method() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());
    mgr.append(&make_entry(0, 10)).expect("append");
    assert_eq!(
        mgr.current.as_ref().expect("writer").sync_method(),
        SyncMethod::Full
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path()).with_sync_method(SyncMethod::OpenDatasync);
    mgr.append(&make_entry(0, 10)).expect("append");
    mgr.rotate().expect("rotate");
    mgr.append(&make_entry(1, 11)).expect("append");
    assert_eq!(
        mgr.current.as_ref().expect("writer").sync_method(),
        SyncMethod::OpenDatasync
    );
}

/// Reads find entries by index, so an index that does not grow is refused.
#[test]
fn an_index_that_does_not_grow_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    mgr.append(&make_entry(5, 3000)).expect("append");
    assert!(mgr.append(&make_entry(5, 3001)).is_err(), "repeated index");
    assert!(mgr.append(&make_entry(4, 3002)).is_err(), "falling index");
    mgr.rotate().expect("rotate");
    assert!(
        mgr.append(&make_entry(3, 3003)).is_err(),
        "an index below a sealed segment"
    );
    mgr.append(&make_entry(6, 3004)).expect("next index");
}

#[test]
fn rotation_creates_new_segment_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..5u64 {
        mgr.append(&make_entry(i, 4000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate first");
    assert_eq!(mgr.sealed.len(), 1);

    for i in 5..10u64 {
        mgr.append(&make_entry(i, 5000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate second");
    assert_eq!(mgr.sealed.len(), 2);
}

/// A segment's directory entry is made durable when the segment is created,
/// before any entry in it can be acknowledged: syncing the file alone does
/// not persist the name of a new file (POSIX fsync), so a power cut could
/// otherwise take a segment of synced entries with it.
#[test]
fn creating_a_segment_syncs_its_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());
    assert_eq!(mgr.dir_syncs, 0);
    mgr.append(&make_entry(0, 4000)).expect("append");
    assert_eq!(mgr.dir_syncs, 1, "the first segment's creation");
    mgr.append(&make_entry(1, 4001)).expect("append");
    assert_eq!(
        mgr.dir_syncs, 1,
        "an append to an existing segment syncs no directory"
    );
    mgr.rotate().expect("rotate");
    mgr.append(&make_entry(2, 4002)).expect("append");
    assert_eq!(mgr.dir_syncs, 2, "the next segment's creation");
}

#[test]
fn auto_rotation_on_entry_limit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(
        dir.path(),
        0,
        64 * 1024 * 1024,
        3, // max_entries = 3
        7 * 24 * 3600,
    )
    .expect("open");

    // entries 0-2 → segment 1 (auto-rotate when writing 3)
    // entries 3-5 → segment 2 (auto-rotate when writing 6)
    // entry   6   → current writer
    for i in 0..7u64 {
        mgr.append(&make_entry(i, 5000 + i)).expect("append");
    }
    assert_eq!(mgr.sealed.len(), 2, "should have 2 sealed segments");

    // read_range seals entry 6 → 3 sealed total
    let entries = mgr.read_range(0, 7).expect("read_range");
    assert_eq!(entries.len(), 7);
    assert_eq!(entries[6].index, 6);
}

#[test]
fn auto_rotation_on_byte_limit() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Very small byte limit: 1 byte forces rotation on every append after first
    let mut mgr = OplogManager::open(dir.path(), 0, 1, 50_000, 7 * 24 * 3600).expect("open");

    for i in 0..4u64 {
        mgr.append(&make_entry(i, 6000 + i)).expect("append");
    }
    // Each entry > 1 byte, so after writing entry 0 (total_bytes > 1),
    // entries 1, 2, 3 each trigger a rotation before being written.
    // Sealed: segments for entries 0, 1, 2 = 3 sealed, current has entry 3.
    assert_eq!(mgr.sealed.len(), 3);

    let entries = mgr.read_range(0, 4).expect("read_range");
    assert_eq!(entries.len(), 4);
}

#[test]
fn purge_expired_removes_old_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 50_000, 3600).expect("open");

    // Entries written at 100 s, in HLC wall-clock microseconds.
    let old_ts = 100 * 1_000_000;
    for i in 0..3u64 {
        mgr.append(&make_entry(i, old_ts)).expect("append old");
    }
    mgr.rotate().expect("rotate");
    assert_eq!(mgr.sealed.len(), 1);

    // now_secs=10000; cutoff = 10000-3600 = 6400 s; the segment ends at
    // 100 s → purged (no consumer floor, every entry durable).
    let purged = mgr
        .purge_with_floor(10_000, u64::MAX, &|_| true)
        .expect("purge");
    assert_eq!(purged, 1, "one expired segment should be removed");
    assert_eq!(mgr.sealed.len(), 0);
}

#[test]
fn purge_keeps_recent_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 50_000, 3600).expect("open");

    // Entries written at "now" = 10000 s, in microseconds.
    let recent_ts = 10_000 * 1_000_000;
    for i in 0..3u64 {
        mgr.append(&make_entry(i, recent_ts))
            .expect("append recent");
    }
    mgr.rotate().expect("rotate");

    let purged = mgr
        .purge_with_floor(10_000, u64::MAX, &|_| true)
        .expect("purge");
    assert_eq!(purged, 0, "recent segment must not be purged");
    assert_eq!(mgr.sealed.len(), 1);
}

/// The retention window holds what the clock wrote within it. Timestamps are
/// HLC wall-clock microseconds; a cutoff computed as packed milliseconds
/// (`ms << 18`) lies far in the future of every real timestamp, so the window
/// kept nothing and a segment written a minute ago was purged.
#[test]
fn a_segment_written_within_the_window_is_kept() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 50_000, 3600).expect("open");
    let now_secs = 1_800_000_000u64;
    let us = |secs: u64| secs * 1_000_000;
    for i in 0..3u64 {
        mgr.append(&make_entry(i, us(now_secs - 7200)))
            .expect("append old");
    }
    mgr.rotate().expect("rotate");
    for i in 3..6u64 {
        mgr.append(&make_entry(i, us(now_secs - 60)))
            .expect("append recent");
    }
    mgr.rotate().expect("rotate");

    let purged = mgr
        .purge_with_floor(now_secs, u64::MAX, &|_| true)
        .expect("purge");
    assert_eq!(
        purged, 1,
        "only the segment two hours old is outside the hour"
    );
    assert_eq!(
        mgr.sealed
            .iter()
            .map(|&(first, _)| first)
            .collect::<Vec<_>>(),
        vec![3]
    );
}

/// Feed (b): a time-expired segment is KEPT when its last index is at or
/// above the consumer oplog floor, and PURGED once below it — the logical
/// OR of time-window and CDC-consumer need.
#[test]
fn purge_with_floor_keeps_consumer_needed_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 50_000, 3600).expect("open");

    // Two time-expired segments (written at 100 s): seg0 = indices [0,2],
    // seg1 = [3,5].
    let old_ts = 100 * 1_000_000;
    for i in 0..3u64 {
        mgr.append(&make_entry(i, old_ts)).expect("append seg0");
    }
    mgr.rotate().expect("rotate seg0");
    for i in 3..6u64 {
        mgr.append(&make_entry(i, old_ts)).expect("append seg1");
    }
    mgr.rotate().expect("rotate seg1");
    assert_eq!(mgr.sealed.len(), 2);

    // Consumer floor = 4: seg0 (last_index 2 < 4) is expired AND below the
    // floor → purged; seg1 (last_index 5 >= 4) is needed → kept despite
    // being time-expired.
    let purged = mgr
        .purge_with_floor(10_000, 4, &|_| true)
        .expect("purge with floor");
    assert_eq!(
        purged, 1,
        "only the segment fully below the floor is purged"
    );
    assert_eq!(mgr.sealed.len(), 1, "consumer-needed segment retained");

    // Once the consumer advances past it (or none registered → u64::MAX),
    // the time-expired segment is collected.
    let purged = mgr
        .purge_with_floor(10_000, u64::MAX, &|_| true)
        .expect("purge time-only");
    assert_eq!(purged, 1, "no consumer need → pure time retention");
    assert_eq!(mgr.sealed.len(), 0);
}

#[test]
fn verify_all_passes_on_valid_data() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    for i in 0..5u64 {
        mgr.append(&make_entry(i, 9000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    let count = mgr.verify_all().expect("verify_all");
    assert_eq!(count, 1);
}

#[test]
fn empty_manager_reads_empty_range() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    let entries = mgr.read_range(0, 100).expect("read_range on empty");
    assert!(entries.is_empty());
}

#[test]
fn purge_before_removes_fully_covered_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");

    // Segment 1: entries 0-4 (first_idx=0, entry_count=5, next_index=5)
    for i in 0..5u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    // Segment 2: entries 5-9 (first_idx=5, entry_count=5, next_index=10)
    for i in 5..10u64 {
        mgr.append(&make_entry(i, 2000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    assert_eq!(mgr.sealed.len(), 2);

    // Segment 1's entries (0..5) are all below 5 → purged; segment 2's are
    // not → kept.
    let purged = mgr.purge_before(5).expect("purge_before");
    assert_eq!(purged, 1, "only the first segment should be purged");
    assert_eq!(mgr.sealed.len(), 1, "second segment must remain");

    // Entries 5-9 must still be readable.
    let entries = mgr.read_range(5, 10).expect("read after purge");
    assert_eq!(entries.len(), 5);
    assert_eq!(entries[0].index, 5);
    assert_eq!(entries[4].index, 9);
}

#[test]
fn purge_before_keeps_a_segment_that_straddles_the_bound() {
    // A bound inside a segment keeps the whole segment: the entries at and
    // above the bound are still needed, and segments are deleted whole.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");
    for i in 0..5u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    assert_eq!(mgr.purge_before(4).expect("purge_before"), 0);
    assert_eq!(mgr.sealed.len(), 1, "entry 4 is still needed");
    assert_eq!(
        mgr.purge_before(0).expect("purge_before"),
        0,
        "0 purges nothing"
    );
    assert_eq!(mgr.purge_before(5).expect("purge_before"), 1);
    assert!(mgr.sealed.is_empty());
}

/// `purge_end` names the end of what a purge at the same bound removes, and
/// nothing when it would remove no segment: the owner of the log gives up
/// only entries that really go. The active segment is never part of it.
#[test]
fn purge_end_is_where_a_purge_at_the_bound_stops() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");
    assert_eq!(mgr.purge_end(u64::MAX).expect("an empty log"), None);
    // Sealed 0..5 and 5..10.
    for i in 0..10u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");

    let end = |mgr: &OplogManager, below| mgr.purge_end(below).expect("purge_end");
    assert_eq!(end(&mgr, 4), None, "entry 4 is still needed");
    assert_eq!(end(&mgr, 5), Some(5));
    assert_eq!(end(&mgr, 9), Some(5), "a straddling segment stays");
    assert_eq!(end(&mgr, u64::MAX), Some(10), "the newest sealed one ends");

    mgr.append(&make_entry(10, 1010)).expect("append");
    assert_eq!(end(&mgr, u64::MAX), Some(10), "the active segment stays");
    assert_eq!(mgr.purge_before(9).expect("purge"), 1);
    assert_eq!(end(&mgr, 9), None, "what went is not named again");
}

#[test]
fn truncate_all_clears_all_segments_including_active() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());

    // Two sealed segments + an active (unsealed) writer.
    for i in 0..5u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate first");
    for i in 5..10u64 {
        mgr.append(&make_entry(i, 2000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate second");
    for i in 10..15u64 {
        mgr.append(&make_entry(i, 3000 + i)).expect("append");
    }
    assert_eq!(mgr.sealed.len(), 2);
    assert!(mgr.current.is_some());

    mgr.truncate_all().expect("truncate_all");

    assert_eq!(mgr.sealed.len(), 0, "all sealed segments must be removed");
    assert!(
        mgr.current.is_none(),
        "active writer must be gone after seal+delete"
    );

    // No .bin files should remain on disk.
    let bin_files: Vec<_> = std::fs::read_dir(dir.path())
        .expect("readdir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "bin"))
        .collect();
    assert!(
        bin_files.is_empty(),
        "no segment files should remain on disk"
    );
}

#[test]
fn read_range_across_multiple_segments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");

    // Writes 15 entries, rotating every 5
    for i in 0..15u64 {
        mgr.append(&make_entry(i, 7000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");
    assert_eq!(mgr.sealed.len(), 3);

    // Read a window that spans two segments
    let entries = mgr.read_range(3, 12).expect("read_range");
    assert_eq!(entries.len(), 9);
    assert_eq!(entries[0].index, 3);
    assert_eq!(entries[8].index, 11);
}

// ── Multi-endpoint open ─────────────────────────────────────────

/// `open_multi` discovers sealed segments living in a different
/// directory than the active one and merges them into the sealed
/// list in chronological order — proves cross-endpoint oplog
/// recovery actually scans `recovery_dirs`, not just the active
/// directory.
#[test]
fn open_multi_recovers_segments_from_recovery_dirs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let active = tmp.path().join("active");
    let recovery = tmp.path().join("recovery");

    // Real sealed segments: open_multi seals or discards a newest segment
    // that an unclean shutdown left open, so placeholders would not survive.
    let sealed_segment = |dir: &Path, first_index: u64| {
        let mut writer = SegmentWriter::create(
            &segment_path(dir, first_index),
            0,
            first_index,
            SyncMethod::Full,
        )
        .expect("create segment");
        writer
            .append(&make_entry(first_index, 1000 + first_index))
            .expect("append");
        writer.seal().expect("seal");
    };

    // Two sealed segments in the recovery dir...
    std::fs::create_dir_all(&recovery).expect("create recovery");
    sealed_segment(&recovery, 0);
    sealed_segment(&recovery, 100);

    // ...and one in the active dir at first_index = 200.
    std::fs::create_dir_all(&active).expect("create active");
    sealed_segment(&active, 200);

    let mgr = OplogManager::open_multi(
        &active,
        &[recovery.clone()],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        None,
    )
    .expect("open_multi");

    // All three segments discovered, sorted by first_index.
    assert_eq!(mgr.sealed.len(), 3);
    assert_eq!(mgr.sealed[0].0, 0);
    assert_eq!(mgr.sealed[1].0, 100);
    assert_eq!(mgr.sealed[2].0, 200);
    // Active dir wins for new writes — active path preserved.
    assert_eq!(mgr.dir, active);
}

/// `open_multi` rejects ambiguous fork: two segments with the same
/// `first_index` across different endpoints means the operator
/// must reconcile before the engine boots.
#[test]
fn open_multi_rejects_duplicate_first_index_across_endpoints() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let active = tmp.path().join("active");
    let recovery = tmp.path().join("recovery");
    std::fs::create_dir_all(&active).expect("create active");
    std::fs::create_dir_all(&recovery).expect("create recovery");

    // Same first_index = 42 in both directories.
    std::fs::write(segment_path(&active, 42), b"").expect("write a");
    std::fs::write(segment_path(&recovery, 42), b"").expect("write b");

    let result = OplogManager::open_multi(
        &active,
        &[recovery],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        None,
    );
    let err = match result {
        Ok(_) => panic!("duplicate first_index must fail"),
        Err(e) => e,
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("duplicate") && msg.contains("first_index"),
        "error should mention duplicate first_index, got: {msg}"
    );
}

/// `open_multi` tolerates missing recovery directories silently —
/// a previously-routed endpoint may have been removed from the
/// config and its directory pruned by the operator; this MUST NOT
/// fail the open.
#[test]
fn open_multi_skips_missing_recovery_dirs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let active = tmp.path().join("active");
    let missing = tmp.path().join("does_not_exist");

    let mgr = OplogManager::open_multi(
        &active,
        &[missing],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        None,
    )
    .expect("missing recovery dir must not error");
    assert_eq!(mgr.sealed.len(), 0);
    assert!(active.exists(), "active dir must be created");
}

/// A crash between creating a segment and durably recording its entries leaves
/// a header-only file behind. Recovery does not count it towards
/// `last_log_id`, so the next append picks the same index and used to hit
/// `create_new` on the existing file:
///
///   create segment "oplog-...0004.bin": File exists (os error 17)
///
/// Every subsequent write failed the same way, so an unclean shutdown wedged
/// the database until somebody deleted the file by hand.
#[test]
fn append_replaces_a_header_only_segment_left_by_a_crash() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Leave exactly what a crash leaves: a segment with a header and nothing
    // after it, never sealed.
    let orphan = segment_path(dir.path(), 4);
    SegmentWriter::create(&orphan, 0, 4, SyncMethod::Full).expect("create orphan");
    assert!(orphan.exists());

    let mut mgr = OplogManager::open(dir.path(), 0, 1 << 20, 1000, 3600).expect("open");
    mgr.append(&make_entry(4, 100))
        .expect("append must reuse the orphaned index");
    mgr.flush().expect("flush");

    let entries = mgr.read_range(4, 5).expect("read back");
    assert_eq!(entries.len(), 1, "entry did not survive: {entries:?}");
    assert_eq!(entries[0].index, 4);
}

/// The replacement above must never throw away entries. A segment that holds
/// durable entries is a real conflict, so it is refused rather than replaced.
#[test]
fn append_refuses_to_replace_a_segment_holding_entries() {
    let dir = tempfile::tempdir().expect("tempdir");

    let occupied = segment_path(dir.path(), 7);
    let mut writer = SegmentWriter::create(&occupied, 0, 7, SyncMethod::Full).expect("create");
    writer.append(&make_entry(7, 100)).expect("append");
    writer.flush_and_sync().expect("flush");
    drop(writer);

    match SegmentWriter::create_or_replace_empty(&occupied, 0, 7, SyncMethod::Full) {
        Ok(_) => panic!("must not replace a segment that holds entries"),
        Err(e) => assert!(
            e.to_string().contains("holds 1 entries"),
            "unexpected error: {e}"
        ),
    }
}

/// Append and fsync `indexes` through a manager, then lose it the way a
/// killed process does: no `Drop`, so the active segment is never sealed.
fn crash_after_appending(dir: &Path, indexes: std::ops::Range<u64>) {
    let mut mgr = test_manager(dir);
    for i in indexes {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.flush().expect("flush");
    std::mem::forget(mgr);
}

fn indexes_of(entries: &[OplogEntry]) -> Vec<u64> {
    entries.iter().map(|e| e.index).collect()
}

/// A process killed after its write was fsynced leaves the active segment
/// without a footer. Reopening must recover those entries: they were
/// acknowledged as durable. Treating the file as sealed made every read fail
/// on the missing footer and the store could not be opened at all.
#[test]
fn reopen_after_crash_recovers_the_unsealed_tail() {
    let dir = tempfile::tempdir().expect("tempdir");
    crash_after_appending(dir.path(), 0..3);

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read after crash");
    assert_eq!(indexes_of(&entries), vec![0, 1, 2]);
    mgr.verify_all()
        .expect("every segment verifies after recovery");
}

/// A segment that cannot be sealed, as on a full disk, stops the log: the
/// next append, which would open a new segment past the one whose tail may
/// be lost, is refused, and so is every flush and rotation after it, so no
/// entry lands past a hole and is acknowledged there. A reopen recovers the
/// log to what is durable and takes appends again, with no hole.
#[test]
fn a_failed_seal_stops_the_log_instead_of_skipping_past_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        // Two entries a segment: the third append rotates.
        let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 2, 7 * 24 * 3600)
            .expect("open manager");
        mgr.append(&make_entry(1, 1001)).expect("append 1");
        mgr.flush().expect("flush 1");
        mgr.append(&make_entry(2, 1002)).expect("append 2");
        // The disk fills before the segment holding entry 2 is sealed.
        mgr.fail_writes();
        let refused = mgr.append(&make_entry(3, 1003));
        assert!(refused.is_err(), "the rotation's seal failed");
        assert!(mgr.is_stopped());
        assert!(
            matches!(
                mgr.append(&make_entry(3, 1003)),
                Err(StorageError::LogStopped { .. })
            ),
            "no segment opens past the one that failed"
        );
        assert!(matches!(mgr.flush(), Err(StorageError::LogStopped { .. })));
        assert!(matches!(mgr.rotate(), Err(StorageError::LogStopped { .. })));
    }
    let mut mgr = test_manager(dir.path());
    let held = indexes_of(&mgr.read_range(0, u64::MAX).expect("read"));
    assert!(
        held == [1] || held == [1, 2],
        "the log ends at what is durable, with no hole: {held:?}"
    );
    let next = held.last().copied().expect("entry 1 was synced") + 1;
    mgr.append(&make_entry(next, 1000 + next))
        .expect("append after reopen");
    mgr.flush().expect("flush");
    let mut after: Vec<u64> = held.clone();
    after.push(next);
    assert_eq!(
        indexes_of(&mgr.read_range(0, u64::MAX).expect("read")),
        after
    );
}

/// An append whose write fails part way stops the log; one refused before
/// it wrote anything does not.
#[test]
fn a_failed_write_stops_the_log() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = test_manager(dir.path());
    mgr.append(&make_entry(1, 1001)).expect("append 1");
    // An index out of order is refused before any byte is written.
    assert!(mgr.append(&make_entry(1, 1001)).is_err());
    assert!(!mgr.is_stopped(), "a refusal that wrote nothing");
    mgr.fail_writes();
    assert!(mgr.append(&make_entry(2, 1002)).is_err());
    assert!(mgr.is_stopped());
    assert!(matches!(
        mgr.flush_to_os(),
        Err(StorageError::LogStopped { .. })
    ));
}

/// The recovered tail is sealed, so writes after the restart go to a new
/// segment and everything reads back in order, across restarts.
#[test]
fn appends_after_crash_recovery_continue_the_log() {
    let dir = tempfile::tempdir().expect("tempdir");
    crash_after_appending(dir.path(), 0..3);

    {
        let mut mgr = test_manager(dir.path());
        for i in 3..5 {
            mgr.append(&make_entry(i, 1000 + i))
                .expect("append after recovery");
        }
        mgr.flush().expect("flush");
    }

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read");
    assert_eq!(indexes_of(&entries), vec![0, 1, 2, 3, 4]);
}

/// A crash in the middle of writing an entry leaves a torn frame after the
/// last complete one. That frame was never acknowledged; it is cut off and
/// the entries before it are kept.
#[test]
fn reopen_after_crash_drops_a_torn_final_frame() {
    let dir = tempfile::tempdir().expect("tempdir");
    crash_after_appending(dir.path(), 0..2);
    let path = segment_path(dir.path(), 0);
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open tail");
    // A length prefix promising 50 bytes, followed by only 3 of them.
    std::io::Write::write_all(&mut file, &[50, 1, 2, 3]).expect("write torn frame");
    drop(file);

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read after torn write");
    assert_eq!(indexes_of(&entries), vec![0, 1]);
    mgr.verify_all().expect("the recovered segment verifies");
}

/// A crash between creating a segment and writing its first entry leaves a
/// header and nothing else. There is nothing to recover, so the file goes,
/// and the log starts fresh without an error.
#[test]
fn reopen_after_crash_discards_an_entryless_tail() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = segment_path(dir.path(), 5);
    let mut writer = SegmentWriter::create(&path, 0, 5, SyncMethod::Full).expect("create");
    writer.flush_and_sync().expect("flush header");
    drop(writer);

    let mut mgr = test_manager(dir.path());
    assert!(!mgr.has_segments(), "an entry-less tail holds nothing");
    assert!(mgr.read_range(0, u64::MAX).expect("read").is_empty());
    mgr.append(&make_entry(5, 1005))
        .expect("append at the same index");
    mgr.flush().expect("flush");
}

/// A crash while the footer itself was being written leaves part of it on
/// disk. The partial footer is not a frame, so it is cut away with the rest
/// of the torn tail and the segment is sealed again.
#[test]
fn reopen_after_crash_mid_seal_recovers_the_segment() {
    let dir = tempfile::tempdir().expect("tempdir");
    crash_after_appending(dir.path(), 0..4);
    let path = segment_path(dir.path(), 0);
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open tail");
    // The first 20 of the 32 footer bytes.
    std::io::Write::write_all(
        &mut file,
        &[4, 0, 0, 0, 9, 9, 9, 9, 9, 9, 9, 9, 7, 7, 7, 7, 7, 7, 7, 7],
    )
    .expect("write partial footer");
    drop(file);

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read after torn seal");
    assert_eq!(indexes_of(&entries), vec![0, 1, 2, 3]);
}

/// The time dropping a manager holding four flushed entries takes while
/// every sync takes `stall_ms`, `synced_by_owner` saying whether its owner
/// syncs every entry before letting go of it; the segment it leaves.
fn drop_under_stalled_syncs(
    dir: &Path,
    synced_by_owner: bool,
    stall_ms: u64,
) -> (std::time::Duration, PathBuf) {
    use std::sync::atomic::Ordering;
    let mut mgr = OplogManager::open(dir, 0, 64 * 1024 * 1024, 50, 3600).expect("open");
    if synced_by_owner {
        mgr = mgr.synced_by_owner_before_close();
    }
    for i in 0..4u64 {
        mgr.append(&make_entry(i, 100 + i)).expect("append");
    }
    mgr.flush().expect("flush");
    crate::oplog::segment::SYNC_STALL_MS.store(stall_ms, Ordering::Relaxed);
    let started = std::time::Instant::now();
    drop(mgr);
    let took = started.elapsed();
    crate::oplog::segment::SYNC_STALL_MS.store(0, Ordering::Relaxed);
    (took, segment_path(dir, 0))
}

/// A log whose owner synced every entry before letting go of it seals its
/// active segment on drop without waiting on a sync: its entries are
/// durable, and an open cuts away a footer a crash lost and seals the
/// segment again (see `reopen_after_crash_mid_seal_recovers_the_segment`).
/// On a disk whose syncs take a second, every stop waited one more here.
#[test]
fn a_dropped_manager_seals_without_waiting_on_a_sync() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (took, path) = drop_under_stalled_syncs(dir.path(), true, 2_000);
    assert!(
        took < std::time::Duration::from_secs(1),
        "the drop waited {took:?} on a sync"
    );
    assert_eq!(
        SegmentWriter::inspect_tail(&path, 0).expect("inspect"),
        TailState::Sealed,
        "the drop sealed the segment"
    );
    assert_eq!(reopened_indices(dir.path()), vec![0, 1, 2, 3]);
}

/// A log whose owner does not sync it before letting go of it still syncs as
/// it closes: a clean close makes durable what it holds.
#[test]
fn a_log_its_owner_leaves_unsynced_syncs_as_it_closes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (took, path) = drop_under_stalled_syncs(dir.path(), false, 300);
    assert!(
        took >= std::time::Duration::from_millis(300),
        "the close synced: it took {took:?}"
    );
    assert_eq!(
        SegmentWriter::inspect_tail(&path, 0).expect("inspect"),
        TailState::Sealed
    );
    assert_eq!(reopened_indices(dir.path()), vec![0, 1, 2, 3]);
}

/// A log stopped after a sync its owner ran outside it failed is not sealed
/// as it closes, its segment still open: no footer vouches for a tail whose
/// durability is unknown. The open recovers the segment's complete entries.
#[test]
fn a_log_stopped_by_a_failed_sync_is_left_unsealed() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 50, 3600)
            .expect("open")
            .synced_by_owner_before_close();
        for i in 0..4u64 {
            mgr.append(&make_entry(i, 100 + i)).expect("append");
        }
        mgr.flush().expect("flush");
        mgr.stop_after_failed_sync("injected");
        assert!(mgr.current.is_some(), "the segment is still open");
    }
    let path = segment_path(dir.path(), 0);
    assert_ne!(
        SegmentWriter::inspect_tail(&path, 0).expect("inspect"),
        TailState::Sealed,
        "a stopped log was sealed"
    );
    assert_eq!(reopened_indices(dir.path()), vec![0, 1, 2, 3]);
}

/// A purge that fails on one segment keeps every segment it has not removed:
/// the manager used to empty its list before the failure and then forgot
/// segments still on disk, so later reads and purges skipped them.
#[test]
fn a_failed_purge_keeps_the_segments_it_did_not_remove() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");
    for i in 0..15u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");
    assert_eq!(mgr.sealed.len(), 3);
    // Corrupt the middle segment so opening it fails.
    let middle = segment_path(dir.path(), 5);
    let mut bytes = std::fs::read(&middle).expect("read segment");
    let target = usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small") + 3;
    bytes[target] ^= 0xFF;
    std::fs::write(&middle, &bytes).expect("write corrupted segment");

    // Everything is outside the window and below no consumer floor.
    assert!(
        mgr.purge_with_floor(86_400 + 1, u64::MAX, &|_| true)
            .is_err()
    );
    assert_eq!(
        mgr.sealed
            .iter()
            .map(|&(first, _)| first)
            .collect::<Vec<_>>(),
        vec![5, 10],
        "the first segment was removed; the corrupt one and the one after it are still on disk"
    );
    assert_eq!(mgr.retained_floor().get(), Some(5));
}

/// The floor the manager publishes is what a listing of its directory finds,
/// after every change to the segments: readers take it instead of listing the
/// directory, so it must never claim history the disk no longer holds, and
/// never miss history it still does.
#[test]
fn the_published_floor_follows_the_segments_on_disk() {
    let dir = tempfile::tempdir().expect("tempdir");
    let on_disk = || {
        crate::oplog::tailer::first_retained_index(&[dir.path().to_path_buf()])
            .expect("list segments")
    };
    let mut mgr = OplogManager::open(dir.path(), 0, 64 * 1024 * 1024, 5, 86400).expect("open");
    let floor = mgr.retained_floor();
    assert_eq!(floor.get(), None, "an empty log holds nothing");

    mgr.append(&make_entry(3, 1003)).expect("append");
    assert_eq!(
        (floor.get(), on_disk()),
        (Some(3), Some(3)),
        "the active segment"
    );
    for i in 4..13u64 {
        mgr.append(&make_entry(i, 1000 + i)).expect("append");
    }
    mgr.rotate().expect("rotate");
    assert_eq!(
        (floor.get(), on_disk()),
        (Some(3), Some(3)),
        "sealed segments"
    );

    assert_eq!(mgr.purge_before(8).expect("purge_before"), 1);
    assert_eq!(
        (floor.get(), on_disk()),
        (Some(8), Some(8)),
        "after purge_before"
    );

    // A second past the window: every entry's timestamp is older.
    let now_secs = 86_400 + 1;
    assert_eq!(
        mgr.purge_with_floor(now_secs, u64::MAX, &|_| true)
            .expect("purge"),
        1
    );
    assert_eq!(
        (floor.get(), on_disk()),
        (None, None),
        "after purging everything"
    );

    mgr.append(&make_entry(13, 1013)).expect("append");
    mgr.truncate_all().expect("truncate_all");
    assert_eq!((floor.get(), on_disk()), (None, None), "after truncate_all");

    drop(mgr);
    crash_after_appending(dir.path(), 20..22);
    let reopened = test_manager(dir.path());
    assert_eq!(
        (reopened.retained_floor().get(), on_disk()),
        (Some(20), Some(20)),
        "after reopening"
    );
}

/// Sealed segments the way rotation leaves them: each pair of neighbouring
/// `bounds` is one segment, holding the indexes from the first up to the
/// second.
fn sealed_segments(dir: &Path, bounds: &[u64]) {
    let mut mgr = test_manager(dir);
    for pair in bounds.windows(2) {
        for i in pair[0]..pair[1] {
            mgr.append(&make_entry(i, 1000 + i)).expect("append");
        }
        mgr.rotate().expect("seal");
    }
}

/// Overwrite the last `bytes` of the segment starting at `first` with zeros,
/// the way a disk shows writes it lost after a failed fsync.
fn zero_tail(dir: &Path, first: u64, bytes: usize) {
    let path = segment_path(dir, first);
    let mut data = std::fs::read(&path).expect("read segment");
    let at = data.len() - bytes;
    data[at..].fill(0);
    std::fs::write(&path, &data).expect("write segment");
}

fn set_aside(dir: &Path, first: u64) -> PathBuf {
    let path = segment_path(dir, first);
    let mut name = path.file_name().expect("name").to_os_string();
    name.push(".beyond-gap");
    path.with_file_name(name)
}

/// A segment a crash left unsealed may be one whose last sync failed: the
/// entries a restart on the same kernel reads back from it may sit only in
/// the page cache. Its recovery writes every entry it keeps again before it
/// syncs, so the log goes on only from entries the disk holds; a sync of the
/// footer alone would report success over pages it never wrote.
#[test]
fn recovering_an_unsealed_segment_writes_the_entries_it_keeps_again() {
    use crate::oplog::segment::tests_support::REWRITTEN_BYTES;

    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5]);
    // The footer lost: the segment reads as a crash left it.
    zero_tail(dir.path(), 0, FOOTER_SIZE as usize);
    let kept = std::fs::metadata(segment_path(dir.path(), 0))
        .expect("stat")
        .len()
        - FOOTER_SIZE;

    REWRITTEN_BYTES.with(|bytes| bytes.set(0));
    let mut mgr = test_manager(dir.path());
    assert_eq!(
        REWRITTEN_BYTES.with(std::cell::Cell::get),
        kept,
        "every byte the recovered segment keeps is written again"
    );
    let entries = mgr.read_range(0, u64::MAX).expect("read");
    assert_eq!(indexes_of(&entries), (0..5).collect::<Vec<_>>());
    mgr.verify_all().expect("the recovered segment verifies");
}

/// After a failed fsync the page cache can hold writes the disk never got: a
/// restart on the same kernel reads them back, seals the segment and writes
/// on, and once the cache is evicted the disk shows zeros where the footer and
/// the last entries were, in a segment that is no longer the newest, followed
/// by a segment of zeros. Reopening keeps every complete entry and ends the
/// log at the first index it no longer holds. A segment after the hole would
/// continue the log past entries it lacks; it is set aside, not read and not
/// deleted.
#[test]
fn a_hole_in_the_middle_of_the_log_ends_it_there() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5, 10, 12, 14]);
    // The footer and part of entry 9.
    zero_tail(dir.path(), 5, FOOTER_SIZE as usize + 8);
    let lost = segment_path(dir.path(), 10);
    let len = std::fs::metadata(&lost).expect("stat").len();
    std::fs::write(&lost, vec![0u8; usize::try_from(len).expect("small")]).expect("zero segment");

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read after the hole");
    assert_eq!(indexes_of(&entries), (0..9).collect::<Vec<_>>());
    mgr.verify_all().expect("every kept segment verifies");
    assert!(!lost.exists(), "a segment of zeros holds nothing");
    assert!(
        set_aside(dir.path(), 12).exists(),
        "the segment past the hole is kept aside"
    );

    // The log continues at the first index it lost, across a restart.
    mgr.append(&make_entry(9, 1009))
        .expect("append at the hole");
    mgr.flush().expect("flush");
    drop(mgr);
    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read after reopen");
    assert_eq!(indexes_of(&entries), (0..10).collect::<Vec<_>>());
}

/// A segment in the middle that lost only its footer still holds every entry,
/// and the next segment starts right after its last one: nothing is missing,
/// so nothing after it is set aside.
#[test]
fn a_lost_footer_in_the_middle_of_the_log_drops_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5, 10]);
    zero_tail(dir.path(), 0, FOOTER_SIZE as usize);

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read");
    assert_eq!(indexes_of(&entries), (0..10).collect::<Vec<_>>());
    mgr.verify_all().expect("the resealed segment verifies");
    assert!(!set_aside(dir.path(), 5).exists());
}

/// A newest segment whose header never reached the disk reads as zeros. It
/// holds nothing and goes, like a header-only one; it is not refused as a
/// file of some other format.
#[test]
fn a_newest_segment_of_zeros_is_removed() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5]);
    let lost = segment_path(dir.path(), 5);
    std::fs::write(&lost, [0u8; 357]).expect("zero segment");

    let mut mgr = test_manager(dir.path());
    let entries = mgr.read_range(0, u64::MAX).expect("read");
    assert_eq!(indexes_of(&entries), (0..5).collect::<Vec<_>>());
    assert!(!lost.exists());
}

/// Entries known to be acknowledged are never cut: when the hole lies at or
/// below them the open is refused, and the segments are left exactly as they
/// were, so nothing is decided before the refusal.
#[test]
fn a_hole_below_what_must_be_kept_refuses_the_open_and_changes_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5, 10, 12]);
    zero_tail(dir.path(), 5, FOOTER_SIZE as usize + 8);
    let listing = || {
        let mut files: Vec<_> = std::fs::read_dir(dir.path())
            .expect("list")
            .map(|e| {
                let path = e.expect("entry").path();
                let bytes = std::fs::read(&path).expect("read");
                (path, bytes)
            })
            .collect();
        files.sort();
        files
    };
    let before = listing();

    let err = OplogManager::open_multi(
        dir.path(),
        &[],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        Some(10),
    )
    .err()
    .expect("a hole below index 10 must refuse the open");
    assert!(
        err.to_string().contains("from index 9"),
        "names the first lost index: {err}"
    );
    assert_eq!(listing(), before, "a refused recovery changes no file");

    // At its last complete entry the hole loses nothing that must be kept.
    let mut mgr = OplogManager::open_multi(
        dir.path(),
        &[],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        Some(8),
    )
    .expect("nothing that must be kept is lost");
    let entries = mgr.read_range(0, u64::MAX).expect("read");
    assert_eq!(indexes_of(&entries), (0..9).collect::<Vec<_>>());
}

/// Zero `len` bytes of the segment starting at `first`, from its `entry`th
/// frame on, leaving its header and footer: what a disk shows for writes it
/// lost after a failed fsync when the footer, written later, was kept.
fn zero_from_entry(dir: &Path, first: u64, entry: usize, len: usize) {
    let path = segment_path(dir, first);
    let mut data = std::fs::read(&path).expect("read segment");
    let ends = crate::oplog::segment::frame_ends(
        &data[usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small")..],
    );
    let at = usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small")
        + if entry == 0 {
            0
        } else {
            usize::try_from(ends[entry - 1]).expect("small")
        };
    data[at..at + len].fill(0);
    std::fs::write(&path, &data).expect("write segment");
}

/// A sealed segment whose footer reached the disk while entries before it
/// did not reads as zeros where those entries were: the log keeps every
/// complete entry before them and ends there, and a segment after them is
/// set aside, as for a segment that lost its footer too. Entries past the
/// zeros in the same segment continue past entries the log lacks and go with
/// them.
#[test]
fn lost_writes_inside_a_sealed_segment_end_the_log_there() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5, 10, 12]);
    // Entries 7 and 8 lost; entry 9 still reads after them.
    let frame = {
        let data = std::fs::read(segment_path(dir.path(), 5)).expect("read");
        let ends = crate::oplog::segment::frame_ends(
            &data[usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small")..],
        );
        usize::try_from(ends[1] - ends[0]).expect("small")
    };
    zero_from_entry(dir.path(), 5, 2, 2 * frame);

    let mut mgr = OplogManager::open_multi(
        dir.path(),
        &[],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        Some(6),
    )
    .expect("nothing that must be kept is lost");
    let entries = mgr.read_range(0, u64::MAX).expect("read after the loss");
    assert_eq!(indexes_of(&entries), (0..7).collect::<Vec<_>>());
    mgr.verify_all().expect("every kept segment verifies");
    assert!(
        set_aside(dir.path(), 10).exists(),
        "the segment past the loss is kept aside"
    );

    // The log continues at the first index it lost.
    mgr.append(&make_entry(7, 1007))
        .expect("append at the loss");
    mgr.flush().expect("flush");
}

/// Lost writes at or below what must be kept refuse the open, and leave the
/// segments as they were.
#[test]
fn lost_writes_inside_a_sealed_segment_below_what_must_be_kept_refuse_the_open() {
    let dir = tempfile::tempdir().expect("tempdir");
    sealed_segments(dir.path(), &[0, 5, 10]);
    let frame = {
        let data = std::fs::read(segment_path(dir.path(), 5)).expect("read");
        let ends = crate::oplog::segment::frame_ends(
            &data[usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small")..],
        );
        usize::try_from(ends[1] - ends[0]).expect("small")
    };
    zero_from_entry(dir.path(), 5, 2, frame);
    let before = std::fs::read(segment_path(dir.path(), 5)).expect("read");

    let err = OplogManager::open_multi(
        dir.path(),
        &[],
        0,
        64 * 1024 * 1024,
        50_000,
        7 * 24 * 3600,
        Some(8),
    )
    .err()
    .expect("a loss below index 8 must refuse the open");
    assert!(err.to_string().contains("from index 7"), "{err}");
    assert_eq!(
        std::fs::read(segment_path(dir.path(), 5)).expect("read"),
        before,
        "a refused recovery changes no file"
    );
}

/// Recovery is for the tail a crash can leave, and only for it. A segment
/// that was sealed (valid footer) and later lost an entry to corruption is
/// damage, not an interrupted write: it stays an error rather than being
/// truncated, which would silently drop every entry after the bad one.
#[test]
fn corruption_inside_a_sealed_segment_is_not_truncated() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut mgr = test_manager(dir.path());
        for i in 0..3u64 {
            mgr.append(&make_entry(i, 1000 + i)).expect("append");
        }
        mgr.rotate().expect("seal");
    }
    let path = segment_path(dir.path(), 0);
    let mut bytes = std::fs::read(&path).expect("read segment");
    // Flip a byte inside the first entry's payload.
    let target = usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small") + 3;
    bytes[target] ^= 0xFF;
    std::fs::write(&path, &bytes).expect("write corrupted segment");
    let len_before = bytes.len();

    let mut mgr = test_manager(dir.path());
    assert!(
        mgr.read_range(0, u64::MAX).is_err(),
        "a corrupt sealed segment must be reported"
    );
    assert_eq!(
        std::fs::read(&path).expect("read").len(),
        len_before,
        "a sealed segment is never truncated"
    );
}
