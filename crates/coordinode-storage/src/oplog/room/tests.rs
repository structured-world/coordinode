use std::path::Path;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
use crate::engine::footprint::Footprints;
use crate::error::StorageError;
use crate::oplog::{OplogEntry, OplogManager, OplogOp};

const PLENTY: u64 = 1 << 30;

/// A log in `dir` that rotates at `max_bytes` or `max_entries`, with its room.
fn log(dir: &Path, max_bytes: u64, max_entries: u32) -> (OplogManager, Arc<LogRoom>) {
    let endpoint = EndpointConfig::new("ep", dir, Media::Ssd, Durability::Durable, Tier::Warm)
        .with_hard_limit_bytes(PLENTY)
        .with_recovery_reserve_bytes(0);
    let mut log = OplogManager::open(&dir.join("oplog"), 0, max_bytes, max_entries, 3600)
        .unwrap()
        .with_footprints(Footprints::open(&[endpoint]).unwrap())
        .unwrap();
    let room = log.account_coming_writes().unwrap();
    (log, room)
}

/// The entry at `index`, its value `bytes` long.
fn entry(index: u64, bytes: u64) -> OplogEntry {
    OplogEntry {
        ts: 1,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 1,
            key: index.to_be_bytes().to_vec(),
            value: vec![7; bytes as usize],
        }],
        is_migration: false,
        pre_images: None,
    }
}

/// The most the record of an [`entry`] of `bytes` takes.
fn record(bytes: u64) -> u64 {
    bytes + 128
}

fn at(index: u64) -> LogPosition {
    LogPosition { term: 1, index }
}

fn reserve(room: &Arc<LogRoom>, index: u64, bytes: u64) -> StorageResult<LogHold> {
    room.reserve(
        &[(LogWrite::Entry(index), record(bytes))],
        Admit::Recovery,
        false,
    )
}

/// Leave the endpoint exactly what is charged and held.
fn leave_only_what_is_held(room: &LogRoom) {
    room.footprint.set_limit(room.footprint.committed(), 0);
}

/// Writes held together all fit in what is held for them, wherever the log's
/// segments end among them, and nothing stays held once they are written.
/// Bug prevented: a write let in meets the limit inside its append.
#[test]
fn what_is_held_for_writes_is_enough_across_rotations() {
    const KIB: u64 = 1 << 10;
    let sizes = [
        0,
        3,
        KIB,
        5 * KIB,
        63 * KIB,
        100 * KIB,
        200 * KIB,
        700 * KIB,
    ];
    for (max_bytes, max_entries) in [(256 * KIB, 1000), (PLENTY, 4), (PLENTY, 1000), (1, 1000)] {
        let dir = tempfile::tempdir().unwrap();
        let (mut log, room) = log(dir.path(), max_bytes, max_entries);
        let mut next = 1u64;
        for round in 0..40usize {
            let group: Vec<(u64, u64)> = (0..=round % 6)
                .map(|n| (next + n as u64, sizes[(round * 5 + n * 3) % sizes.len()]))
                .collect();
            let holds: Vec<LogHold> = group
                .iter()
                .map(|&(index, bytes)| reserve(&room, index, bytes).unwrap())
                .collect();
            leave_only_what_is_held(&room);
            for &(index, bytes) in &group {
                room.taken(at(index), [LogWrite::Entry(index)].into_iter());
                if let Err(refused) = log.append(&entry(index, bytes)) {
                    panic!("round {round}, segments of {max_bytes}/{max_entries}: {refused}");
                }
            }
            drop(holds);
            assert_eq!(room.footprint.admitted(), 0, "round {round}");
            room.footprint.set_limit(PLENTY, 0);
            next += group.len() as u64;
        }
        assert!(
            max_bytes == PLENTY && max_entries == 1000 || log.sealed.len() > 5,
            "the segments rotated"
        );
    }
}

/// One write starts one segment, however far it runs past the size a segment
/// rotates at: it holds its own bytes and one segment's allowance.
/// Bug prevented: a segment counted for every threshold the write's bytes
/// cover, gigabytes held for one entry and refused as no room.
#[test]
fn a_write_past_the_rotation_size_holds_one_segment() {
    const BYTES: u64 = 700 << 10;
    for max_bytes in [1, 4 << 10, BYTES - 1] {
        let dir = tempfile::tempdir().unwrap();
        let (mut log, room) = log(dir.path(), max_bytes, 1000);
        for index in 1..=3 {
            let hold = reserve(&room, index, BYTES).unwrap();
            let held = room.footprint.admitted();
            assert!(
                (BYTES..BYTES + (2 << 20)).contains(&held),
                "{held} held for write {index}, segments of {max_bytes}"
            );
            leave_only_what_is_held(&room);
            room.taken(at(index), [LogWrite::Entry(index)].into_iter());
            log.append(&entry(index, BYTES)).unwrap();
            drop(hold);
            assert_eq!(room.footprint.admitted(), 0);
            room.footprint.set_limit(PLENTY, 0);
        }
    }
}

/// A write that fits in the space its segment is charged ahead of the writer
/// holds nothing, and one past it only the difference.
/// Bug prevented: holding a whole segment's allowance for every write.
#[test]
fn a_write_holds_only_what_the_segment_is_not_charged_for() {
    let dir = tempfile::tempdir().unwrap();
    let (mut log, room) = log(dir.path(), PLENTY, 1000);
    let first = reserve(&room, 1, 1024).unwrap();
    assert!(room.footprint.admitted() > 0, "a segment is to be started");
    room.taken(at(1), [LogWrite::Entry(1)].into_iter());
    log.append(&entry(1, 1024)).unwrap();
    drop(first);

    let within = reserve(&room, 2, 1024).unwrap();
    assert_eq!(room.footprint.admitted(), 0, "charged for already");
    let past = reserve(&room, 3, 256 << 10).unwrap();
    let held = room.footprint.admitted();
    assert!(
        (256 << 10..768 << 10).contains(&held),
        "{held} held for 256 KiB"
    );
    drop(past);
    drop(within);
    assert_eq!(room.footprint.admitted(), 0, "given back unwritten");
}

/// A write the log cannot grow by is refused as the endpoint's capacity, and
/// leaves what was held before it.
#[test]
fn a_refused_write_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (mut log, room) = log(dir.path(), PLENTY, 1000);
    let hold = reserve(&room, 1, 1024).unwrap();
    leave_only_what_is_held(&room);
    let held = room.footprint.admitted();
    let refused = reserve(&room, 2, 1 << 20);
    assert!(
        matches!(refused, Err(StorageError::CapacityExhausted { .. })),
        "{refused:?}"
    );
    assert_eq!(room.footprint.admitted(), held);
    room.taken(at(1), [LogWrite::Entry(1)].into_iter());
    log.append(&entry(1, 1024)).unwrap();
    drop(hold);
}

/// A write the log took keeps its room until it is written, its hold gone:
/// whoever handed it over may stop waiting first.
#[test]
fn a_write_taken_keeps_its_room_until_it_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let (mut log, room) = log(dir.path(), PLENTY, 1000);
    let hold = reserve(&room, 1, 300 << 10).unwrap();
    room.taken(at(1), [LogWrite::Entry(1)].into_iter());
    drop(hold);
    leave_only_what_is_held(&room);
    log.append(&entry(1, 300 << 10)).unwrap();
    assert_eq!(room.footprint.admitted(), 0);
}

/// A write tried twice holds room for both copies the log may take, and the
/// second attempt gives back its own when only one was taken.
#[test]
fn each_attempt_at_a_write_holds_room_for_its_copy() {
    let dir = tempfile::tempdir().unwrap();
    let (mut log, room) = log(dir.path(), PLENTY, 1000);
    let write = LogWrite::Proposal(ProposalId::from_raw(9));
    let attempt = || {
        room.reserve(&[(write, record(200 << 10))], Admit::Recovery, false)
            .unwrap()
    };
    let first = attempt();
    let one = room.footprint.admitted();
    let second = attempt();
    assert!(room.footprint.admitted() >= one + (200 << 10));
    leave_only_what_is_held(&room);
    for index in [1, 2] {
        room.taken(at(index), [write].into_iter());
        log.append(&entry(index, 200 << 10)).unwrap();
    }
    drop((first, second));
    assert_eq!(room.footprint.admitted(), 0);

    room.footprint.set_limit(PLENTY, 0);
    let (first, second) = (attempt(), attempt());
    room.taken(at(3), [write].into_iter());
    log.append(&entry(3, 200 << 10)).unwrap();
    drop(first);
    assert!(room.footprint.admitted() > 0, "the second is still coming");
    drop(second);
    assert_eq!(room.footprint.admitted(), 0);
}

/// Entries that replace a part of the log start a segment after it is cut;
/// what is held for them covers that segment and the seal before it.
#[test]
fn entries_replacing_a_part_of_the_log_have_room_for_a_new_segment() {
    let dir = tempfile::tempdir().unwrap();
    let (mut log, room) = log(dir.path(), PLENTY, 1000);
    for index in 1..=3 {
        room.taken(at(index), [LogWrite::Entry(index)].into_iter());
        log.append(&entry(index, 1024)).unwrap();
    }
    let hold = room
        .reserve(&[(LogWrite::Entry(3), record(1024))], Admit::Recovery, true)
        .unwrap();
    leave_only_what_is_held(&room);
    log.truncate_from(3).unwrap();
    room.ends_at(Some(at(2)));
    assert_eq!(room.last(), Some(at(2)));
    room.taken(at(3), [LogWrite::Entry(3)].into_iter());
    log.append(&entry(3, 1024)).unwrap();
    drop(hold);
    assert_eq!(room.footprint.admitted(), 0);
}
