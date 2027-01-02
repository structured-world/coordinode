use std::sync::Arc;

use super::*;
use crate::engine::config::{Durability, Media, Tier};

const UNIT: u64 = 4096;

fn endpoint(dir: &Path, limit: u64) -> EndpointConfig {
    EndpointConfig::new("ep", dir, Media::Ssd, Durability::Durable, Tier::Warm)
        .with_hard_limit_bytes(limit)
        .with_recovery_reserve_bytes(0)
}

/// A limit under which client writes may take `units` units: client writes
/// always leave [`OVER_LIMIT_ALLOWANCE`], at least.
fn client_limit(units: u64) -> u64 {
    OVER_LIMIT_ALLOWANCE + units * UNIT
}

fn opened(dir: &Path, limit: u64) -> Arc<Footprint> {
    Footprint::open(&endpoint(dir, limit)).unwrap()
}

/// A removal that stopped partway gives back only the files that are gone,
/// reads the disk without the file table locked, and leaves a name charged
/// again meanwhile with its new charge.
#[test]
fn a_partial_removal_reads_the_disk_unlocked_and_keeps_a_recharged_name() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let under = dir.path().join("ckpt");
    std::fs::create_dir_all(&under).unwrap();
    let charge = |name: &str| {
        let path = under.join(name);
        std::fs::write(&path, b"x").unwrap();
        footprint.file(&path).grow_to(UNIT).unwrap();
        path
    };
    let gone = charge("gone");
    let kept = charge("kept");
    let reused = charge("reused");
    std::fs::remove_file(&gone).unwrap();
    std::fs::remove_file(&reused).unwrap();
    assert_eq!(footprint.charged(), 3 * UNIT);

    let during = Arc::clone(&footprint);
    let other = dir.path().join("other");
    let renamed = reused.clone();
    footprint.on_removed_partly_checking(move || {
        // The table is free while the disk is read: another thread charges
        // a file, and the reused name is charged anew.
        let (done, waited) = std::sync::mpsc::channel();
        let elsewhere = Arc::clone(&during);
        let path = other.clone();
        std::thread::spawn(move || {
            elsewhere.file(&path).grow_to(UNIT).unwrap();
            done.send(()).unwrap();
        });
        waited
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the file table was free");
        // Charged anew under the same name before its file is created: the
        // disk still shows no file, but the charge is not the one read.
        during.removed(&renamed);
        during.file(&renamed).grow_to(2 * UNIT).unwrap();
    });
    footprint.removed_partly(&under);
    assert!(kept.exists(), "the kept file is still on disk");

    // gone: given back; kept: still charged; reused: its new 2 units; other:
    // the unit charged meanwhile.
    assert_eq!(footprint.charged(), UNIT + 2 * UNIT + UNIT);
}

/// A file cannot grow past the limit: the growth that would pass it is
/// refused with StorageFull and charges nothing.
#[test]
fn growth_past_the_limit_is_refused_and_charges_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 4 * UNIT);
    let file = footprint.file(&dir.path().join("a"));
    file.grow_to(3 * UNIT).unwrap();
    let refused = file.grow_to(5 * UNIT).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::StorageFull);
    assert_eq!(footprint.charged(), 3 * UNIT);
    assert_eq!(file.bytes(), 3 * UNIT);
}

/// On an endpoint with consensus records every other growth and admission
/// stops short of the room kept for them and of what the log was promised,
/// which those records and the log's entries then have; over a lowered limit
/// as well.
/// Bug prevented: a flush took the last of the room, a refused log write
/// stopped the consensus for good.
#[test]
fn other_growth_leaves_the_consensus_its_room_and_the_log_its_promises() {
    for lowered in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let footprint = opened(dir.path(), client_limit(100));
        footprint.keep_consensus_room();
        let kept = footprint.consensus_room();
        let held = footprint.file(&dir.path().join("held"));
        held.grow_to(50 * UNIT).unwrap();
        let promised = footprint.admit_to_log(10 * UNIT, Admit::Client).unwrap();
        if lowered {
            footprint.set_limit(40 * UNIT, 0);
        }
        let limit = footprint.enforced_limit();

        let room = footprint.growth_room();
        assert_eq!(room, limit - 60 * UNIT - kept);
        let table = footprint.file(&dir.path().join("table"));
        assert!(table.grow_to(room + UNIT).is_err());
        table.grow_to(room).unwrap();
        assert!(footprint.admit(UNIT, Admit::Recovery).is_err());

        let _taking = TakingConsensusRoom::enter();
        let log = footprint.file(&dir.path().join("log"));
        log.grow_to(10 * UNIT + kept).unwrap();
        assert_eq!(footprint.charged(), limit, "never past the limit");
        drop(promised);
    }
}

/// A limit lowered to what the endpoint holds, though not below it, leaves
/// the consensus its room too, and the log what it was promised, until the
/// endpoint fits the limit with both.
/// Bug prevented: only a limit below what is held got a ceiling; at one just
/// above it the next vote took the room of an entry let in, or had none.
#[test]
fn a_limit_lowered_to_what_is_held_leaves_the_consensus_its_room() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), client_limit(200));
    footprint.keep_consensus_room();
    let kept = footprint.consensus_room();
    let held = footprint.file(&dir.path().join("held"));
    held.grow_to(150 * UNIT).unwrap();
    let promised = footprint.admit_to_log(10 * UNIT, Admit::Client).unwrap();
    let limit = 160 * UNIT;
    footprint.set_limit(limit, 0);

    let table = footprint.file(&dir.path().join("table"));
    assert!(
        table.grow_to(UNIT).is_err(),
        "the store's own work has none"
    );
    {
        let _taking = TakingConsensusRoom::enter();
        let vote = footprint.file(&dir.path().join("vote"));
        vote.grow_to(kept).unwrap();
        let log = footprint.file(&dir.path().join("log"));
        log.grow_to(10 * UNIT).unwrap();
        assert!(vote.grow_to(kept + UNIT).is_err(), "no more than is kept");
    }
    drop(promised);
    // Less than the room kept is free under the limit, then that much is.
    let fits = limit - 10 * UNIT - 2 * kept;
    held.truncate_to(fits + UNIT);
    assert!(footprint.pending_limit().is_some());
    held.truncate_to(fits);
    assert_eq!(footprint.enforced_limit(), limit);
}

/// A flush refused room a log was promised runs again once the log gives
/// that promise back. Bug prevented: no file gives anything then, and the
/// flush would sleep with room free.
#[test]
fn a_promise_the_log_gives_back_wakes_a_stalled_flush() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = footprints.get("ep").unwrap();
    footprint.keep_consensus_room();
    let promised = footprint.admit_to_log(10 * UNIT, Admit::Client).unwrap();

    let attempt = footprints.flush_attempt();
    let table = footprints.file(&dir.path().join("table")).unwrap();
    assert!(table.grow_to(footprint.growth_room() + UNIT).is_err());
    attempt.failed();
    assert!(footprints.flush_stalled());
    drop(promised);
    assert!(
        !footprints.flush_stalled(),
        "the promise given back woke it"
    );
}

/// Growth is charged in whole allocation units: one byte takes a unit.
#[test]
fn growth_is_charged_in_whole_allocation_units() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let file = footprint.file(&dir.path().join("a"));
    file.grow_to(1).unwrap();
    assert_eq!(footprint.charged(), footprint.allocation(1));
    assert!(footprint.charged() >= 1);
    // Growing within the same unit charges nothing more.
    let before = footprint.charged();
    file.grow_to(2).unwrap();
    assert_eq!(footprint.charged(), before);
}

/// Many writers growing at once never pass the limit together: each growth
/// is checked and charged in one step.
#[test]
fn concurrent_growth_never_passes_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let limit = 64 * UNIT;
    let footprint = opened(dir.path(), limit);
    let granted = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|scope| {
        for writer in 0..16 {
            let footprint = &footprint;
            let granted = &granted;
            let root = dir.path();
            scope.spawn(move || {
                for n in 0..16 {
                    let file = footprint.file(&root.join(format!("{writer}-{n}")));
                    if file.grow_to(UNIT).is_ok() {
                        granted.fetch_add(1, Ordering::Relaxed);
                    }
                    // Kept charged: the names stay in the account.
                    std::mem::forget(file);
                }
            });
        }
    });
    let unit = footprint.allocation(1);
    assert!(footprint.charged() <= limit);
    assert_eq!(footprint.charged(), granted.into_inner() * unit);
}

/// A client write leaves the recovery reserve; a recovery record may use it.
/// An admission holds its bytes until it drops.
#[test]
fn client_admission_leaves_the_recovery_reserve() {
    let dir = tempfile::tempdir().unwrap();
    // A reserve past what client writes leave anyway.
    let reserve = OVER_LIMIT_ALLOWANCE + 20 * UNIT;
    let footprint = Footprint::open(
        &endpoint(dir.path(), client_limit(100)).with_recovery_reserve_bytes(reserve),
    )
    .unwrap();
    let held = footprint.admit(80 * UNIT, Admit::Client).unwrap();
    assert_eq!(footprint.admitted(), 80 * UNIT);
    assert!(matches!(
        footprint.admit(1, Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
    let recovery = footprint.admit(reserve, Admit::Recovery).unwrap();
    assert!(footprint.admit(1, Admit::Recovery).is_err());
    drop(recovery);
    drop(held);
    assert_eq!(footprint.admitted(), 0);
    assert!(footprint.admit(80 * UNIT, Admit::Client).is_ok());
}

/// A store filled by client writes until they are refused, at the smallest
/// limit and its default reserve, still holds what its own work and an open
/// grow (up to [`OVER_LIMIT_ALLOWANCE`]) inside the limit, and not a byte
/// past it: client writes leave that room.
#[test]
fn a_store_full_of_client_writes_opens_inside_its_limit() {
    let limit = crate::engine::config::MIN_HARD_LIMIT_BYTES;
    let dir = tempfile::tempdir().unwrap();
    let config = EndpointConfig::new(
        "ep",
        dir.path(),
        Media::Ssd,
        Durability::Durable,
        Tier::Warm,
    )
    .with_hard_limit_bytes(limit);
    let footprints = Footprints::open(std::slice::from_ref(&config)).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let data = footprint.file(&dir.path().join("data"));
    let mut written = 0;
    while let Ok(admission) = footprint.admit(UNIT, Admit::Client) {
        written += UNIT;
        data.grow_to(written).unwrap();
        drop(admission);
    }
    let opened = footprint.file(&dir.path().join("opened"));
    opened
        .grow_to(OVER_LIMIT_ALLOWANCE)
        .expect("what client writes leave is there");
    assert!(opened.grow_to(OVER_LIMIT_ALLOWANCE + UNIT).is_err());
    assert!(
        footprint.charged() <= limit,
        "the store opened past its limit: {} charged under {limit}",
        footprint.charged()
    );
}

/// The room is the limit less what is charged and what admitted writes hold,
/// and nothing more: the memtables' future flushes are not held against it,
/// so a store with unflushed data but free space still compacts.
#[test]
fn the_room_is_what_charged_and_admitted_leave() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), client_limit(100));
    footprint
        .file(&dir.path().join("a"))
        .grow_to(30 * UNIT)
        .unwrap();
    let held = footprint.admit(20 * UNIT, Admit::Client).unwrap();
    assert_eq!(footprint.committed(), 50 * UNIT);
    assert_eq!(footprint.room(), client_limit(100) - 50 * UNIT);
    drop(held);
    assert_eq!(footprint.room(), client_limit(100) - 30 * UNIT);
}

/// A failed flush's own output, given back on its thread while it ran, does
/// not count as room coming back, so a flush that cannot fit is not tried
/// again in a loop; an admission given back is no room for a flush either.
/// A file another thread gives back afterwards wakes it.
#[test]
fn a_failed_flush_waits_for_room_others_give_back() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let other = footprints.file(&dir.path().join("other")).unwrap();
    other.grow_to(UNIT).unwrap();
    let held = footprints.admit(10 * UNIT, Admit::Client).unwrap();

    let attempt = footprints.flush_attempt();
    let own = footprints.file(&dir.path().join("own")).unwrap();
    own.grow_to(UNIT).unwrap();
    drop(own);
    footprints.removed(&dir.path().join("own"));
    attempt.failed();
    assert!(footprints.flush_stalled(), "its own cleanup woke nothing");
    drop(held);
    assert!(footprints.flush_stalled(), "an admission woke nothing");

    std::thread::scope(|scope| {
        scope.spawn(|| {
            drop(other);
            footprints.removed(&dir.path().join("other"));
        });
    });
    assert!(!footprints.flush_stalled(), "room given back woke it");
}

/// Work that ran out of room needs what it asked for when it was refused and
/// what it gave back cleaning up, to the byte: that much room and no more
/// lets the same work through, however much others took and returned
/// meanwhile. Bug prevented: a retry waiting for room it does not need.
#[test]
fn work_that_ran_out_needs_what_it_held_and_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let others = footprint.file(&dir.path().join("others"));
    // What it takes to get the work through: 3 units, one after another.
    let work = || {
        let file = footprint.file(&dir.path().join("work"));
        let done = (1..=3).try_for_each(|n| file.grow_to(n * UNIT));
        file.truncate_to(0);
        done
    };
    let room = footprint.growth_room();
    others.grow_to(room - 2 * UNIT).unwrap();

    let probe = footprints.probe_lack();
    assert_eq!(work().unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert_eq!(footprint.growth_room(), 2 * UNIT, "it cleaned up");
    // What others give back meanwhile is not the work's.
    std::thread::scope(|scope| {
        scope.spawn(|| others.truncate_to(others.bytes() - UNIT));
    });
    let Lack::Endpoint {
        footprint: full,
        need,
        beside: None,
    } = probe.found()
    else {
        panic!("a limit refused it");
    };
    assert!(Arc::ptr_eq(&full, &footprint));
    assert_eq!(need, 3 * UNIT);

    assert_eq!(footprint.growth_room(), need, "exactly enough is back");
    work().unwrap();
}

/// Work no limit refused ran out of the disk itself, and a probe that is
/// over leaves nothing for the next one.
#[test]
fn work_no_limit_refused_lacks_the_disk() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let file = footprint.file(&dir.path().join("work"));
    let probe = footprints.probe_lack();
    file.grow_to(footprint.growth_room() + UNIT).unwrap_err();
    drop(probe);
    file.grow_to(footprint.growth_room() + UNIT).unwrap_err();
    assert!(matches!(footprints.probe_lack().found(), Lack::Disk));
}

/// A refusal the work made room for and got past does not name the endpoint
/// as what stops it later. Bug prevented: a full disk taken for a limit with
/// room, and the same work tried again at once.
#[test]
fn a_refusal_the_work_got_past_is_not_what_it_lacked() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let old = footprint.file(&dir.path().join("old"));
    old.grow_to(footprint.growth_room()).unwrap();

    let probe = footprints.probe_lack();
    footprint.admit(UNIT, Admit::Recovery).unwrap_err();
    old.truncate_to(0);
    let _held = footprint.admit(UNIT, Admit::Recovery).unwrap();
    footprints.refusal_overcome();
    assert!(matches!(probe.found(), Lack::Disk));
}

/// Whoever watches the room is told when a file gives bytes back and when a
/// limit changes, by every watch held, and of nothing once its watch drops.
/// Growth tells nobody. An admission that ends is told to the watches for
/// admissions alone, and while none is held it costs the write no look at the
/// list of watches. Bug prevented: every commit taking the lock of a wait that
/// has no use for it.
#[test]
fn a_room_watch_is_told_of_every_change_until_it_drops() {
    use std::sync::atomic::AtomicUsize;

    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let watch = |endpoints, admissions| {
        let told = Arc::new(AtomicUsize::new(0));
        let tell = Arc::clone(&told);
        let interest = RoomInterest {
            endpoints,
            admissions,
        };
        let watch = footprints.watch_room(interest, move || {
            tell.fetch_add(1, Ordering::SeqCst);
        });
        (watch, told)
    };
    let write_ends = || drop(footprints.admit(UNIT, Admit::Client).unwrap());
    let (files, files_told) = watch(true, false);
    let (disk, disk_told) = watch(false, false);

    let file = footprint.file(&dir.path().join("a"));
    file.grow_to(2 * UNIT).unwrap();
    {
        // It would wait here for good if it looked at the list.
        let _list = footprints.squeeze.watches.lock();
        write_ends();
    }
    let (every, every_told) = watch(true, true);
    let told = || [&files_told, &disk_told, &every_told].map(|count| count.load(Ordering::SeqCst));
    assert_eq!(told(), [0, 0, 0], "no file gave room back");
    write_ends();
    assert_eq!(told(), [0, 0, 1], "an admission ended");
    file.truncate_to(UNIT);
    assert_eq!(told(), [1, 0, 2], "a file gave bytes back");
    footprint.set_limit(client_limit(200), 0);
    assert_eq!(told(), [2, 0, 3], "the limit was raised");
    footprints.free_space_read();
    assert_eq!(told(), [3, 1, 4], "the disk was read");

    drop(files);
    file.truncate_to(0);
    assert_eq!(told(), [3, 1, 5], "only the watch still held");
    drop(every);
    file.grow_to(UNIT).unwrap();
    file.truncate_to(0);
    write_ends();
    assert_eq!(told(), [3, 1, 5], "no watch for either is held");
    drop(disk);
    footprints.free_space_read();
    assert_eq!(told(), [3, 1, 5], "no watch is held");
}

/// A write that lands while the room is read is counted twice rather than not
/// at all. Bug prevented: room that never was, and an install tried again for
/// it at once.
#[test]
fn a_write_landing_while_the_room_is_read_leaves_no_room_that_is_not_there() {
    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let footprint = Arc::clone(footprints.get("ep").unwrap());
    let file = footprint.file(&dir.path().join("landed"));
    let room = footprint.admission_room(Admit::Client);
    let write = footprint.admit(UNIT, Admit::Client).unwrap();

    footprint.on_next_counting(move || {
        file.grow_to(UNIT).unwrap();
        drop(write);
    });
    assert_eq!(
        footprint.admission_room(Admit::Client),
        room - 2 * UNIT,
        "counted as admitted and as charged"
    );
    assert_eq!(footprint.admission_room(Admit::Client), room - UNIT);
}

/// Whoever listens for a squeeze is told of every write a limit refused, by
/// either way of asking, and of none it admitted.
#[test]
fn a_refused_write_tells_the_squeeze_listener() {
    use std::sync::atomic::AtomicUsize;

    let dir = tempfile::tempdir().unwrap();
    let footprints = Footprints::open(&[endpoint(dir.path(), client_limit(100))]).unwrap();
    let told = Arc::new(AtomicUsize::new(0));
    footprints.on_squeeze({
        let told = Arc::clone(&told);
        move || {
            told.fetch_add(1, Ordering::SeqCst);
        }
    });

    let held = footprints.admit(100 * UNIT, Admit::Client).unwrap();
    assert_eq!(told.load(Ordering::SeqCst), 0, "an admitted write");
    assert!(matches!(
        footprints.admit(UNIT, Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
    assert_eq!(told.load(Ordering::SeqCst), 1, "a write that does not fit");
    assert!(matches!(
        footprints.has_room(Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
    assert_eq!(told.load(Ordering::SeqCst), 2, "a client without any room");
    assert!(matches!(
        footprints.look_for_room(Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
    assert_eq!(told.load(Ordering::SeqCst), 2, "a look refuses no write");
    drop(held);
    footprints.look_for_room(Admit::Client).unwrap();
    footprints.has_room(Admit::Client).unwrap();
    assert_eq!(told.load(Ordering::SeqCst), 2, "room again");
}

/// Racing admissions never admit more than fits.
#[test]
fn concurrent_admissions_never_overcommit() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), client_limit(100));
    let admitted: Vec<Admission> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..32)
            .map(|_| {
                let footprint = &footprint;
                scope.spawn(move || footprint.admit(7 * UNIT, Admit::Client).ok())
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|handle| handle.join().unwrap())
            .collect()
    });
    assert_eq!(
        admitted.len(),
        14,
        "100 units hold fourteen admissions of 7"
    );
    assert!(footprint.admitted() <= footprint.client_ceiling());
}

/// A second name of a file is the same bytes: charged once, given back only
/// when the last name goes.
#[test]
fn a_hard_link_is_charged_once() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    footprint.file(&a).grow_to(4 * UNIT).unwrap();
    footprint.linked(&a, &b);
    assert_eq!(footprint.charged(), 4 * UNIT);
    footprint.removed(&a);
    assert_eq!(footprint.charged(), 4 * UNIT, "the file lives on under b");
    footprint.removed(&b);
    assert_eq!(footprint.charged(), 0);
}

/// An open handle keeps its file's bytes charged after the name is removed,
/// as the file system keeps the blocks of an open, unlinked file.
#[test]
fn an_open_handle_keeps_a_removed_file_charged() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let a = dir.path().join("a");
    let open = footprint.file(&a);
    open.grow_to(2 * UNIT).unwrap();
    footprint.removed(&a);
    assert_eq!(footprint.charged(), 2 * UNIT);
    drop(open);
    assert_eq!(footprint.charged(), 0);
}

/// A rename moves the charge: nothing is given back or charged again, and a
/// replaced file's bytes are given back.
#[test]
fn a_rename_moves_the_charge_and_releases_the_replaced_file() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    footprint.file(&a).grow_to(3 * UNIT).unwrap();
    footprint.file(&b).grow_to(5 * UNIT).unwrap();
    footprint.renamed(&a, &b);
    assert_eq!(footprint.charged(), 3 * UNIT);
    assert_eq!(footprint.file(&b).bytes(), 3 * UNIT);
}

/// Opening an existing store charges each file with what the file system
/// allocated to it, a hard-linked file once: it stays charged while it has a
/// name left. A file equal to it is another file.
#[test]
fn open_charges_existing_files_by_allocation_and_links_once() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b, c] = ["sub/a", "b", "c"].map(|name| dir.path().join(name));
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::fs::write(&a, vec![7u8; 10_000]).unwrap();
    std::fs::hard_link(&a, &b).unwrap();
    std::fs::write(&c, vec![7u8; 10_000]).unwrap();
    #[cfg(unix)]
    let takes = |path: &Path| {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).unwrap().blocks() * 512
    };
    // No block count there: the length in whole allocation units.
    #[cfg(windows)]
    let takes = |path: &Path| {
        let unit = fs4::allocation_granularity(path).unwrap();
        std::fs::metadata(path).unwrap().len().div_ceil(unit) * unit
    };
    let (linked, other) = (takes(&a), takes(&c));

    let footprint = opened(dir.path(), 1 << 30);
    assert_eq!(footprint.charged(), linked + other);
    let remove = |path: &Path| {
        std::fs::remove_file(path).unwrap();
        footprint.removed(path);
    };
    remove(&a);
    assert_eq!(footprint.charged(), linked + other, "it lives on under b");
    remove(&b);
    assert_eq!(footprint.charged(), other, "its last name is gone");
    remove(&c);
    assert_eq!(footprint.charged(), 0);
}

/// A limit lowered below what is held deletes nothing: the footprint keeps
/// its bytes, client writes are refused, the store's own work grows only by
/// the bounded over-limit room, and once the footprint fits the limit holds
/// again.
#[test]
fn lowering_the_limit_below_the_footprint_refuses_growth_and_deletes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let file = footprint.file(&dir.path().join("a"));
    file.grow_to(10 * UNIT).unwrap();
    footprint.set_limit(4 * UNIT, 0);
    assert_eq!(footprint.charged(), 10 * UNIT, "nothing is deleted");
    let room = footprint.over_limit_room();
    assert_eq!(footprint.room(), room);
    assert!(matches!(
        footprint.admit(1, Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
    assert!(
        file.grow_to(10 * UNIT + room + UNIT).is_err(),
        "the store's own work is bounded"
    );
    file.truncate_to(2 * UNIT);
    assert_eq!(footprint.charged(), 2 * UNIT);
    assert_eq!(footprint.pending_limit(), None, "the footprint fits again");
    assert!(file.grow_to(4 * UNIT).is_ok());
    assert!(file.grow_to(5 * UNIT).is_err(), "the limit holds again");
}

/// The room left to the next open follows the largest manifest: it grows when
/// a manifest settles larger, counts a snapshot with its own edit log and not
/// with another generation's, falls back to the next largest when the largest
/// goes, and ignores every other file.
#[test]
fn the_room_left_to_open_follows_the_largest_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 0);
    let unit = footprint.allocation(1);
    let room = || footprint.room_to_open.load(Ordering::Acquire);
    let for_one = |units: u64| {
        let manifest = (units + 1) * unit;
        manifest + allocation_ahead(manifest)
    };
    let takes = |name: &str, units: u64| {
        let path = dir.path().join(name);
        let charge = footprint.file(&path);
        footprint.manifest_takes(&path, units * unit);
        charge.settle(units * unit);
    };
    assert_eq!(room(), 0, "nothing to open");

    takes("a/v1", 20);
    takes("a/edits-1", 5);
    takes("b/v7", 20);
    assert_eq!(room(), for_one(25), "a snapshot with its edits");
    takes("b/table", 900);
    takes("b/v7.tmp", 900);
    assert_eq!(room(), for_one(25), "no other file counts");

    // The next generation of `a`, written under a temporary name first.
    takes("a/v2.tmp", 24);
    assert_eq!(room(), for_one(25));
    footprint.renamed(&dir.path().join("a/v2.tmp"), &dir.path().join("a/v2"));
    assert_eq!(room(), for_one(25), "generations are not added up");
    footprint.removed(&dir.path().join("a/v1"));
    footprint.removed(&dir.path().join("a/edits-1"));
    assert_eq!(room(), for_one(24));

    footprint.removed_tree(&dir.path().join("a"));
    assert_eq!(room(), for_one(20), "the next largest is left");
    // A handle that settles after its name went brings nothing back.
    footprint.manifest_takes(&dir.path().join("a/v2"), 24 * unit);
    assert_eq!(room(), for_one(20));
    footprint.removed(&dir.path().join("b/v7"));
    assert_eq!(room(), 0);
}

/// Only the thread inside the scope leaves the next open its room, and the
/// scope ends with its guard.
#[test]
fn leaving_room_to_open_holds_for_its_own_thread() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let manifest = dir.path().join("v1");
    let charge = footprint.file(&manifest);
    charge.grow_to(UNIT).unwrap();
    footprint.manifest_takes(&manifest, UNIT);
    let table = footprint.file(&dir.path().join("table"));
    let leaving = LeavingRoomToOpen::enter();
    let refused = table.grow_to(60 * UNIT).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::StorageFull);
    std::thread::scope(|scope| {
        scope.spawn(|| table.grow_to(50 * UNIT).unwrap());
    });
    drop(leaving);
    table.grow_to(60 * UNIT).unwrap();
}

/// A manifest that grows while a table is being charged: the table is judged
/// by the room the manifest leaves now, whether the charged total moved
/// meanwhile or came back to what it was. Judged by the room read before, it
/// would take what the next open needs.
#[test]
fn growth_beside_a_growing_manifest_leaves_the_room_it_needs_now() {
    // What another file takes of the 30 units the manifest gives back.
    for retaken in [29, 30] {
        let dir = tempfile::tempdir().unwrap();
        let footprint = opened(dir.path(), 128 * UNIT);
        assert_eq!(footprint.allocation(1), UNIT, "the sums below are in units");
        let path = dir.path().join("v1");
        let manifest = footprint.file(&path);
        manifest.grow_to(UNIT).unwrap();
        footprint.manifest_takes(&path, UNIT);
        // Charged ahead of its writer, settled while the table is charged.
        manifest.grow_to(40 * UNIT).unwrap();
        let other = footprint.file(&dir.path().join("other"));
        let (grown, taker) = (Arc::clone(&footprint), Arc::clone(&other));
        footprint.on_next_taking(move || {
            grown.manifest_takes(&path, 10 * UNIT);
            manifest.settle(10 * UNIT);
            taker.grow_to(retaken * UNIT).unwrap();
        });

        let table = footprint.file(&dir.path().join("table"));
        let leaving = LeavingRoomToOpen::enter();
        // 40 charged and 18 left to open let 65 in; the 27 left now do not.
        let refused = table.grow_to(65 * UNIT).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::StorageFull, "{retaken}");
        assert_eq!(table.bytes(), 0);
        assert_eq!(
            footprint.charged(),
            (10 + retaken) * UNIT,
            "a refusal keeps nothing charged"
        );
        table.grow_to(60 * UNIT).expect("what still fits goes in");
        drop(leaving);
    }
}

/// What the compaction of the two tests below grows its table by, and what
/// their write is admitted for: 64 units have room for either, not for both.
const COMPACTED: u64 = 50 * UNIT;
const WRITTEN: u64 = 20 * UNIT;

/// A growth of a compaction's table to [`COMPACTED`]: whether it was let in.
fn compaction(footprint: &Arc<Footprint>, dir: &Path) -> impl FnOnce() -> bool + Send + 'static {
    let table = footprint.file(&dir.join("table"));
    move || {
        let _compacting = MaintenanceScope::enter();
        table.grow_to(COMPACTED).is_ok()
    }
}

/// Run `other` on a thread of its own until it is done or waits for the
/// judgement it came into; the thread returned ends with its result.
fn until_done_or_waiting<T: Send + 'static>(
    footprint: &Footprint,
    other: impl FnOnce() -> T + Send + 'static,
) -> std::thread::JoinHandle<T> {
    let reached = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let here = std::thread::current();
    let tell = {
        let reached = Arc::clone(&reached);
        move || {
            reached.store(true, Ordering::Release);
            here.unpark();
        }
    };
    footprint.on_next_waiting(tell.clone());
    let running = std::thread::spawn(move || {
        let result = other();
        tell();
        result
    });
    while !reached.load(Ordering::Acquire) {
        std::thread::park();
    }
    running
}

/// Of a compaction's growth and a write's admission judged at once, one was
/// let in, inside the limit; a write let in is then written.
fn assert_one_holds(
    footprint: &Arc<Footprint>,
    dir: &Path,
    grown: bool,
    admission: Result<Admission, StorageError>,
) {
    let (held, limit) = (footprint.committed(), footprint.limit());
    assert!(
        grown != admission.is_ok() && held <= limit,
        "compaction let in: {grown}, write let in: {admission:?}, {held} held of {limit}"
    );
    if admission.is_ok() {
        let written = footprint.file(&dir.join("log")).grow_to(WRITTEN);
        assert!(written.is_ok(), "the write let in: {written:?}");
    }
}

/// A compaction grows its table between the check of a write's admission and
/// its hold: one of the two is let in.
/// Bug prevented: the write was judged by the bytes charged before the
/// growth, both were let in, and the write met the limit while it was written.
#[test]
fn a_write_admitted_as_a_compaction_grows_does_not_share_its_room() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let grow = compaction(&footprint, dir.path());
    let (tell, told) = std::sync::mpsc::channel();
    let growing = Arc::clone(&footprint);
    footprint.on_next_admitting(move || {
        tell.send(until_done_or_waiting(&growing, grow)).unwrap();
    });
    let admission = footprint.admit(WRITTEN, Admit::Recovery);
    let grown = told.recv().unwrap().join().unwrap();
    assert_one_holds(&footprint, dir.path(), grown, admission);
}

/// The limit falls while a growth waits for an admission to the log to be
/// judged: the growth is held to the new limit, with what it leaves the log
/// and the consensus.
/// Bug prevented: the growth was judged by the limit from before the wait and
/// took the room the log was promised.
#[test]
fn a_growth_that_waited_out_a_lowered_limit_leaves_the_log_its_promises() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), client_limit(200));
    footprint.keep_consensus_room();
    let kept = footprint.consensus_room();
    footprint
        .file(&dir.path().join("held"))
        .grow_to(20 * UNIT)
        .unwrap();
    // Room for what is held and promised, and for half the growth.
    let lowered = (20 + 10 + 5) * UNIT + kept;

    let (waits, waiting) = std::sync::mpsc::channel();
    let (admits, admitted) = std::sync::mpsc::channel::<()>();
    let (tell, told) = std::sync::mpsc::channel();
    let growing = Arc::clone(&footprint);
    let table = footprint.file(&dir.path().join("table"));
    footprint.on_next_admitting(move || {
        let lowering = Arc::clone(&growing);
        growing.on_next_waiting(move || {
            waits.send(()).unwrap();
            admitted.recv().unwrap();
            lowering.set_limit(lowered, 0);
        });
        let grown = std::thread::spawn(move || table.grow_to(10 * UNIT).is_ok());
        waiting.recv().unwrap();
        tell.send(grown).unwrap();
    });
    let promised = footprint.admit_to_log(10 * UNIT, Admit::Client).unwrap();
    admits.send(()).unwrap();

    assert!(
        !told.recv().unwrap().join().unwrap(),
        "the growth is let in"
    );
    assert_eq!(footprint.charged(), 20 * UNIT);
    assert_eq!(footprint.enforced_limit(), lowered);
    drop(promised);
}

/// A write is admitted between the check of a compaction's growth and its
/// charge: one of the two is let in.
/// Bug prevented: the growth was judged by what was admitted before the
/// write, both were let in, and the write met the limit while it was written.
#[test]
fn a_compaction_growing_as_a_write_is_admitted_does_not_take_its_room() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let grow = compaction(&footprint, dir.path());
    let (tell, told) = std::sync::mpsc::channel();
    let admitting = Arc::clone(&footprint);
    footprint.on_next_taking(move || {
        let write = Arc::clone(&admitting);
        let admit = move || write.admit(WRITTEN, Admit::Recovery);
        tell.send(until_done_or_waiting(&admitting, admit)).unwrap();
    });
    let grown = grow();
    let admission = told.recv().unwrap().join().unwrap();
    assert_one_holds(&footprint, dir.path(), grown, admission);
}

/// A store opened holding more than its limit opens: the limit is pending.
/// Client writes are refused, the store's own work grows only by the
/// over-limit room past what it holds, and the pending ceiling follows the
/// space freed down to the limit, where it ends.
#[cfg(unix)]
#[test]
fn a_store_opened_past_its_limit_holds_its_own_growth_to_a_bounded_room() {
    let dir = tempfile::tempdir().unwrap();
    let limit = client_limit(10);
    std::fs::write(
        dir.path().join("old"),
        vec![1u8; (limit + 30 * UNIT) as usize],
    )
    .unwrap();
    let held = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(dir.path().join("old")).unwrap().blocks() * 512
    };
    let footprint =
        Footprint::open(&endpoint(dir.path(), limit).with_recovery_reserve_bytes(2 * UNIT))
            .unwrap();
    let room = footprint.over_limit_room();
    assert_eq!(room, OVER_LIMIT_ALLOWANCE, "a small reserve is raised");
    assert_eq!(footprint.pending_limit(), Some(held + room));
    assert!(matches!(
        footprint.admit(1, Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));

    let work = footprint.file(&dir.path().join("manifest"));
    work.grow_to(room)
        .expect("the store's own work grows into the room");
    assert!(work.grow_to(room + UNIT).is_err(), "and no further");
    drop(work);
    footprint.removed(&dir.path().join("manifest"));

    // The old file goes: the ceiling comes down with it, to the limit.
    footprint.removed(&dir.path().join("old"));
    assert_eq!(footprint.pending_limit(), None, "the footprint fits again");
    assert_eq!(footprint.enforced_limit(), limit);
    assert!(footprint.admit(UNIT, Admit::Client).is_ok());
}

/// Opening an endpoint again raises nothing: one that fits its limit, however
/// full, is held to the limit, open after open.
#[test]
fn opening_a_full_endpoint_again_raises_no_ceiling() {
    let limit = crate::engine::config::MIN_HARD_LIMIT_BYTES;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("held"),
        vec![1u8; (limit - 64 * UNIT) as usize],
    )
    .unwrap();
    for _ in 0..3 {
        let footprint = opened(dir.path(), limit);
        assert_eq!(footprint.pending_limit(), None);
        assert_eq!(footprint.enforced_limit(), limit);
        let past = limit - footprint.charged() + UNIT;
        assert!(
            footprint
                .file(&dir.path().join("table"))
                .grow_to(past)
                .is_err(),
            "a file grew past the limit"
        );
        assert!(footprint.charged() <= limit);
    }
}

/// A limit lowered below what the endpoint holds is pending at once, and the
/// ceiling never rises again on growth: it only follows space being freed.
#[test]
fn the_pending_ceiling_only_comes_down() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let file = footprint.file(&dir.path().join("a"));
    file.grow_to(20 * UNIT).unwrap();
    footprint.set_limit(8 * UNIT, UNIT);
    let room = footprint.over_limit_room();
    assert_eq!(footprint.pending_limit(), Some(20 * UNIT + room));
    file.truncate_to(15 * UNIT);
    assert_eq!(footprint.pending_limit(), Some(15 * UNIT + room));
    assert!(
        file.grow_to(15 * UNIT + room + UNIT).is_err(),
        "no growth past the lowered ceiling"
    );
    file.truncate_to(5 * UNIT);
    assert_eq!(footprint.pending_limit(), None, "the footprint fits again");
    assert_eq!(footprint.enforced_limit(), 8 * UNIT);
}

/// A write let in before the limit falls below what the endpoint holds lands
/// at any moment of the change. Refused there, a consensus log stops for good.
#[test]
fn a_write_let_in_lands_while_the_limit_is_lowered() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let log = footprint.file(&dir.path().join("log"));
    log.grow_to(20 * UNIT).unwrap();
    let let_in = footprint.admit(UNIT, Admit::Recovery).unwrap();
    let landed = Arc::new(parking_lot::Mutex::new(None));
    footprint.on_next_counting({
        let (log, landed) = (Arc::clone(&log), Arc::clone(&landed));
        move || *landed.lock() = Some(log.grow_to(21 * UNIT).map_err(|e| e.to_string()))
    });
    footprint.set_limit(8 * UNIT, UNIT);
    assert_eq!(landed.lock().take(), Some(Ok(())));
    drop(let_in);
    assert_eq!(log.bytes(), 21 * UNIT);
}

/// A write let in under the pending ceiling as the endpoint comes to fit its
/// limit lands: the ceiling does not end on a count that missed it.
#[test]
fn a_write_let_in_as_the_pending_ceiling_ends_lands() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let old = footprint.file(&dir.path().join("old"));
    let log = footprint.file(&dir.path().join("log"));
    old.grow_to(20 * UNIT).unwrap();
    footprint.set_limit(8 * UNIT, 0);

    let admitting = Arc::new(parking_lot::Mutex::new(None));
    footprint.on_next_counting({
        let (footprint, admitting) = (Arc::clone(&footprint), Arc::clone(&admitting));
        move || {
            let (judged, seen) = std::sync::mpsc::channel();
            let waiting = judged.clone();
            footprint.on_next_waiting(move || waiting.send(()).unwrap());
            *admitting.lock() = Some(std::thread::spawn(move || {
                let admitted = footprint.admit(10 * UNIT, Admit::Recovery);
                // Nobody listens when it waited.
                judged.send(()).ok();
                admitted
            }));
            seen.recv().unwrap();
        }
    });
    old.truncate_to(5 * UNIT);
    let admitted = admitting.lock().take().unwrap().join().unwrap();
    match admitted {
        Ok(_held) => log.grow_to(10 * UNIT).expect("a write let in lands"),
        Err(refused) => assert!(matches!(refused, StorageError::CapacityExhausted { .. })),
    }
}

/// Growth judged under a limit lowered before it is charged is judged again:
/// it takes no room of a write let in under the new limit.
#[test]
fn growth_under_way_meets_the_lowered_limit() {
    let dir = tempfile::tempdir().unwrap();
    let footprint = opened(dir.path(), 64 * UNIT);
    let log = footprint.file(&dir.path().join("log"));
    log.grow_to(4 * UNIT).unwrap();
    let let_in = footprint.admit(UNIT, Admit::Recovery).unwrap();
    footprint.on_next_taking({
        let footprint = Arc::clone(&footprint);
        move || footprint.set_limit(8 * UNIT, 0)
    });
    let table = footprint.file(&dir.path().join("table"));
    assert!(table.grow_to(10 * UNIT).is_err(), "past the lowered limit");
    log.grow_to(5 * UNIT).expect("a write let in lands");
    drop(let_in);
    assert_eq!(footprint.pending_limit(), None);
}

/// A path finds the footprint of the deepest endpoint root holding it, and
/// an endpoint without a hard limit has none.
#[test]
fn a_path_finds_the_footprint_of_its_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let outer = dir.path().join("outer");
    let inner = outer.join("inner");
    let free = dir.path().join("free");
    let footprints = Footprints::open(
        &[
            endpoint(&outer, 1 << 20),
            endpoint(&inner, 1 << 20).with_recovery_reserve_bytes(0),
            EndpointConfig::new("free", &free, Media::Ssd, Durability::Durable, Tier::Warm),
        ]
        .map(|mut e| {
            let id = e.path.file_name().unwrap().to_string_lossy().into_owned();
            e.id = id;
            e
        }),
    )
    .unwrap();
    assert_eq!(footprints.for_path(&inner.join("x")).unwrap().id(), "inner");
    assert_eq!(footprints.for_path(&outer.join("x")).unwrap().id(), "outer");
    assert!(footprints.for_path(&free.join("x")).is_none());
}
