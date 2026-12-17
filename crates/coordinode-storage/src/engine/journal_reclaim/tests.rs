use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::Journal;

use super::{Grounds, Round};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;

/// The first index of each journal segment under `root`, oldest first.
fn journal_segments(root: &std::path::Path) -> Vec<u64> {
    let mut starts: Vec<u64> = std::fs::read_dir(root.join("oplog").join("0"))
        .expect("journal dir")
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            name.strip_prefix("oplog-")?
                .strip_suffix(".bin")?
                .parse()
                .ok()
        })
        .collect();
    starts.sort_unstable();
    starts
}

/// A round that failed after its flushes, with no memtable, sealed or
/// active, left to flush: room given back on another thread wakes the
/// reclaimer itself, with no write and no new table, and the round that
/// follows removes the covered journal. The test runs the reclaimer's
/// rounds by hand on its own wake, so no other round runs meanwhile.
#[test]
fn a_reclamation_failed_with_nothing_to_flush_runs_again_when_room_comes_back() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )
        .with_hard_limit_bytes(crate::engine::config::MIN_HARD_LIMIT_BYTES),
    ]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine =
        Arc::new(StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open"));
    let footprints = engine.footprints().clone();
    let scratch = dir.path().join("scratch");
    let held = footprints.file(&scratch).expect("a charge");
    held.grow_to(64 << 10).expect("room");

    let landed = engine.table_landed();
    landed.bind();
    footprints.set_reclaim_wake(Arc::clone(&landed));
    // Written until a segment is sealed: a write admitted only after a
    // reclamation may have removed the earlier ones.
    let mut index = 0u64;
    while journal_segments(dir.path()).len() < 2 {
        assert!(index < 200, "no segment sealed");
        index += 1;
        let mut state = index.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let value = (0..64 << 10)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect();
        let write = crate::engine::scope::store_unit([Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:w{index}").into_bytes(),
            value,
        }]);
        engine
            .commit_logged(&write, oracle.next().as_raw(), Journal::Journal)
            .expect("commit");
    }

    // The round flushes every memtable, then fails before any removal. Room
    // background work gives back while it runs or after wakes it again at
    // once (no wait to test then): it is run until its failure stays
    // registered with no flush left running or to run. A persist waits out
    // any flush in flight and finds every memtable empty; a table such a
    // flush landed is spent with the wake, so only room coming back can
    // wake the reclaimer afterwards.
    let first = journal_segments(dir.path()).first().copied();
    engine.fail_journal_purge.store(true, Ordering::SeqCst);
    let mut last = None;
    let mut registered = false;
    for _ in 0..20 {
        landed.wait(Some(Duration::ZERO));
        engine.journal_reclaim_round(&mut last);
        assert!(last.is_some_and(|round| round.failed), "the round failed");
        engine.persist().expect("persist");
        landed.wait(Some(Duration::ZERO));
        if footprints.flush_stalled() {
            registered = true;
            break;
        }
    }
    assert!(registered, "the failed round waits for room");
    assert_eq!(
        journal_segments(dir.path()).first().copied(),
        first,
        "nothing removed"
    );
    engine.fail_journal_purge.store(false, Ordering::SeqCst);

    let footprints = footprints.clone();
    std::thread::spawn(move || {
        footprints.removed(&scratch);
        drop(held);
    })
    .join()
    .expect("room given back");
    let start = Instant::now();
    landed.wait(Some(Duration::from_secs(5)));
    assert!(
        start.elapsed() < Duration::from_secs(4),
        "room given back woke the reclaimer"
    );
    engine.journal_reclaim_round(&mut last);
    assert!(
        last.is_some_and(|round| !round.failed),
        "the round succeeded"
    );
    assert!(
        journal_segments(dir.path()).first().copied() != first,
        "the covered journal went: {:?}",
        journal_segments(dir.path())
    );
}

/// A 64 KiB value no codec shrinks, distinct per `seed`.
fn incompressible(seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..64 << 10)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

/// An engine with a journal under a hard limit of `limit` bytes.
fn capped_engine(
    dir: &tempfile::TempDir,
    limit: u64,
) -> (Arc<StorageEngine>, Arc<TimestampOracle>) {
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )
        .with_hard_limit_bytes(limit),
    ]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine =
        Arc::new(StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open"));
    (engine, oracle)
}

/// One 64 KiB node write.
fn put(index: u64) -> Vec<Mutation> {
    crate::engine::scope::store_unit([Mutation::Put {
        partition: PartitionId::Node,
        key: format!("node:1:w{index}").into_bytes(),
        value: incompressible(index),
    }])
}

/// A round that ran while an earlier entry of a sealed segment was still
/// applying (a concurrent writer's) could not remove that segment and
/// succeeded with its grounds unchanged. Once the entry applied, with no
/// further write and no new segment sealed, the next round runs and removes
/// the segment the trees now cover. The rounds run by hand, so what is
/// checked is whether a round is due, not what wakes it.
#[test]
fn a_segment_left_for_an_entry_still_applying_goes_once_it_applied() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (engine, oracle) = capped_engine(&dir, 64 << 20);

    // The first entry is journalled and held before its apply.
    let (journalled, appended) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let released = parking_lot::Mutex::new(Some(released));
    *engine.on_journalled.lock() = Some(Arc::new(move |index| {
        // Taken out of the lock before waiting: the writers that follow run
        // this hook too.
        let receiver = released.lock().take();
        if let Some(receiver) = receiver {
            journalled.send(index).expect("signal");
            receiver.recv().expect("release");
        }
    }));
    let writer = Arc::clone(&engine);
    let held = put(0);
    let ts = oracle.next().as_raw();
    let applying = std::thread::spawn(move || {
        writer
            .commit_logged(&held, ts, Journal::Journal)
            .expect("the held commit");
    });
    appended.recv().expect("journalled");
    // Later entries apply around it until its segment is sealed.
    let mut index = 0u64;
    while journal_segments(dir.path()).len() < 2 {
        assert!(index < 200, "no segment sealed");
        index += 1;
        engine
            .commit_logged(&put(index), oracle.next().as_raw(), Journal::Journal)
            .expect("commit");
    }
    let first = journal_segments(dir.path()).first().copied();

    let mut last = None;
    engine.journal_reclaim_round(&mut last);
    assert!(
        last.is_some_and(|round| !round.failed),
        "the round succeeded"
    );
    assert_eq!(
        journal_segments(dir.path()).first().copied(),
        first,
        "a segment holding an entry not applied stays"
    );

    release.send(()).expect("release");
    applying.join().expect("the held commit applied");
    *engine.on_journalled.lock() = None;
    engine.journal_reclaim_round(&mut last);
    assert!(
        journal_segments(dir.path()).first().copied() != first,
        "the covered segment went without a write: {:?}",
        journal_segments(dir.path())
    );
}

/// A raised limit is room the reclaimer may need, with no flush running or
/// failed to say so: it is told directly, as when room comes back after a
/// failure. The wake is a fresh one no table landing notifies.
#[test]
fn a_raised_limit_tells_the_reclaimer() {
    let dir = tempfile::tempdir().expect("tempdir");
    let limit = 64 << 20;
    let (engine, _oracle) = capped_engine(&dir, limit);
    let footprints = engine.footprints().clone();
    let reclaim = Arc::new(coordinode_core::txn::wake::Wake::default());
    footprints.set_reclaim_wake(Arc::clone(&reclaim));
    assert!(!footprints.flush_stalled(), "no flush waits for room");
    let endpoint = footprints.iter().next().expect("the capped endpoint");
    endpoint.set_limit(2 * limit, endpoint.reserve());
    assert!(reclaim.is_pending(), "the raised limit told the reclaimer");
}

const BEFORE: Grounds = Grounds {
    newest_sealed: Some(40),
    floor: u64::MAX,
    covered: 50,
};

/// A round that succeeded runs again only on a new ground: a segment sealed
/// since it began (also one sealed while it ran, since it records what it
/// read before), or a floor raised. Its own removals, a journal emptied by
/// it, or entries applied since when it left no sealed segment, are no
/// ground.
#[test]
fn a_succeeded_round_runs_again_only_on_a_new_ground() {
    let round = Round {
        checked: BEFORE,
        failed: false,
        left_sealed: false,
    };
    assert!(!round.due(BEFORE), "nothing new");
    let emptied = Grounds {
        newest_sealed: None,
        ..BEFORE
    };
    assert!(
        !round.due(emptied),
        "its own removals emptied the sealed list"
    );
    let applied = Grounds {
        covered: 90,
        ..BEFORE
    };
    assert!(
        !round.due(applied),
        "entries applied since, with no sealed segment left"
    );
    let sealed = Grounds {
        newest_sealed: Some(56),
        ..BEFORE
    };
    assert!(round.due(sealed), "a segment sealed while it ran or since");
    let held = Round {
        checked: Grounds { floor: 0, ..BEFORE },
        failed: false,
        left_sealed: false,
    };
    let raised = Grounds { floor: 1, ..BEFORE };
    assert!(held.due(raised), "a checkpoint or consumer floor raised");
}

/// A round that left a sealed segment runs again once the bound it could
/// not reach moves: the applied prefix past what it read. A floor that holds
/// the bound where it was makes an applied prefix moving above it no ground,
/// so the reclaimer does not repeat on every wake.
#[test]
fn a_round_that_left_a_segment_runs_again_once_its_bound_moves() {
    let left = Round {
        checked: BEFORE,
        failed: false,
        left_sealed: true,
    };
    assert!(!left.due(BEFORE), "nothing new");
    assert!(
        left.due(Grounds {
            covered: 56,
            ..BEFORE
        }),
        "an entry still applying when it ran has applied"
    );
    let pinned = Round {
        checked: Grounds {
            floor: 45,
            ..BEFORE
        },
        failed: false,
        left_sealed: true,
    };
    assert!(
        !pinned.due(Grounds {
            floor: 45,
            covered: 90,
            ..BEFORE
        }),
        "a floor holds the bound where it was"
    );
}

/// A failed round runs on the next wake: only an event wakes the reclaimer
/// (a table landing, which after a failure follows room coming back or a
/// raised limit), so the failure does not repeat by itself.
#[test]
fn a_failed_round_runs_on_the_next_wake() {
    let round = Round {
        checked: BEFORE,
        failed: true,
        left_sealed: false,
    };
    assert!(round.due(BEFORE), "the wake is the new ground");
}
