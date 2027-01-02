use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::*;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

const MIB: usize = 1 << 20;

thread_local! {
    /// Whether this thread's next event stops at [`position_taken`].
    static STOPS: Cell<bool> = const { Cell::new(false) };
}
/// A stopped event has its position and has not read the reservation.
static STOPPED: AtomicBool = AtomicBool::new(false);
/// The work has moved on past the stopped event.
static MOVED_ON: AtomicBool = AtomicBool::new(false);
/// The stopped event has read the reservation and is recorded.
static RECORDED: AtomicBool = AtomicBool::new(false);

/// Between an event's position and its reading of the reservation: a thread
/// told to stop here gives the work time to move on. Allocates nothing.
pub(super) fn position_taken() {
    if !STOPS.replace(false) {
        return;
    }
    STOPPED.store(true, Ordering::SeqCst);
    // Work kept from recording events meanwhile cannot move on, so the wait
    // has an end.
    let since = Instant::now();
    while !MOVED_ON.load(Ordering::SeqCst) && since.elapsed() < Duration::from_millis(500) {
        std::hint::spin_loop();
    }
}

/// A thread outside the work takes a position while the work holds a reserved
/// transient, and yields before reading the reservation; the work frees the
/// transient and releases its room. The late reading must not stand against
/// what was held at the early position. A transient past its reservation is
/// still found in the same interleaving, against the reservation it had.
#[test]
fn a_reading_belongs_to_the_instant_of_its_position() {
    for (room, over) in [(2 * MIB, None), (MIB / 2, Some((MIB, MIB as u64 / 2)))] {
        STOPPED.store(false, Ordering::SeqCst);
        MOVED_ON.store(false, Ordering::SeqCst);
        RECORDED.store(false, Ordering::SeqCst);
        let go = Arc::new(AtomicBool::new(false));
        let outside = std::thread::spawn({
            let go = Arc::clone(&go);
            move || {
                while !go.load(Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
                STOPS.set(true);
                std::hint::black_box(Box::new(1u64));
                RECORDED.store(true, Ordering::SeqCst);
            }
        });
        let reserved = Arc::new(AtomicU64::new(0));
        let read = Arc::clone(&reserved);
        let ((), held) = held_against(Arc::new(move || read.load(Ordering::Relaxed)), || {
            reserved.store(room as u64, Ordering::Relaxed);
            let batch = vec![9u8; MIB];
            std::hint::black_box(&batch);
            go.store(true, Ordering::SeqCst);
            while !STOPPED.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
            drop(batch);
            reserved.store(0, Ordering::Relaxed);
            MOVED_ON.store(true, Ordering::SeqCst);
            // The stopped event reads this run's reservation, not that no
            // run reads one.
            while !RECORDED.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
        });
        outside.join().unwrap();
        assert_eq!(held.transient, MIB, "{held:?}");
        assert_eq!(
            held.over.map(|(_, held, reserved)| (held, reserved)),
            over,
            "room {room}: {held:?}"
        );
    }
}

/// An unreserved transient held early, then a much larger allocation kept
/// past the end: comparing the whole run's peak with the reservation plus
/// what is kept at the end lets the late memory cover the early transient;
/// the trace sees the transient over the reservation at its own instant.
#[test]
fn an_early_unreserved_transient_is_caught_behind_a_larger_kept_tail() {
    let work = || {
        let early = vec![1u8; MIB];
        std::hint::black_box(&early);
        drop(early);
        let kept = vec![2u8; 8 * MIB];
        std::hint::black_box(&kept);
        kept
    };
    let (kept, peak, kept_bytes) = peak_and_kept_of(work);
    drop(kept);
    assert!(
        peak <= kept_bytes,
        "the whole-run comparison is fooled: peak {peak} within 0 reserved + {kept_bytes} kept"
    );

    let (kept, held) = held_against(Arc::new(|| 0), work);
    drop(kept);
    assert_eq!(held.kept, 8 * MIB);
    assert_eq!(held.transient, MIB);
    let (_, over, reserved) = held
        .over
        .expect("the early transient is over the reservation");
    assert_eq!((over, reserved), (MIB, 0));
    // For an owner the reservation pays for as well, the tail counts too.
    assert_eq!(held.whole, 8 * MIB);
    let (_, over, reserved) = held.whole_over.expect("the tail is over it");
    assert_eq!((over, reserved), (8 * MIB, 0));
}

/// Of what the work made, the part given back afterwards is told from the part
/// left, and nothing the later step allocates itself is taken for either.
#[test]
fn what_is_left_of_the_work_is_told_from_what_came_after_it() {
    let (after, kept, left) = kept_and_left_of(
        || (vec![1u8; MIB], vec![2u8; 2 * MIB]),
        |(given_back, left)| {
            drop(given_back);
            (left, vec![3u8; 8 * MIB])
        },
    );
    std::hint::black_box(&after);
    assert_eq!((kept, left), (3 * MIB, 2 * MIB));
}

/// A transient the rayon pool holds for the work counts like the calling
/// thread's own.
#[test]
fn a_transient_on_the_rayon_pool_is_counted() {
    let ((), held) = held_against(Arc::new(|| 0), || {
        rayon::join(
            || {
                let on_pool = vec![3u8; 2 * MIB];
                std::hint::black_box(&on_pool);
            },
            || (),
        );
        // Either half may run on the calling thread; both on the pool here.
        rayon::scope(|scope| {
            scope.spawn(|_| {
                let on_pool = vec![4u8; 2 * MIB];
                std::hint::black_box(&on_pool);
            });
        });
    });
    assert!(held.transient >= 2 * MIB, "{held:?}");
    assert!(held.over.is_some(), "{held:?}");
}

/// An allocation the work hands to a thread outside it, which frees it
/// there (a store's background worker), is that thread's to hold, as one
/// still held when the work returns is: it never stands over the work's
/// reservation, however long the other thread keeps it.
#[test]
fn an_allocation_freed_by_another_thread_is_not_the_works() {
    let (handed, taken) = std::sync::mpsc::channel::<Vec<u8>>();
    let (freed, done) = std::sync::mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        let handed_over = taken.recv().unwrap();
        drop(handed_over);
        freed.send(()).unwrap();
    });
    let ((), held) = held_against(Arc::new(|| 0), || {
        let handed_over = vec![6u8; MIB];
        std::hint::black_box(&handed_over);
        handed.send(handed_over).unwrap();
        done.recv().unwrap();
    });
    worker.join().unwrap();
    assert_eq!(held.over, None, "{held:?}");
}

/// A thread outside the work (a store's background worker) that entered the
/// allocator's hook while an earlier run was tracing, took its slot and read
/// the reservation once that run had ended, and wrote its event only during
/// the next run, is not an event of the next run: its "nothing reserved"
/// never stands for that run's reservation, nor does its write take the
/// place of one of that run's events.
#[test]
fn a_late_event_of_an_earlier_run_is_not_the_next_runs() {
    let ((), _) = held_against(Arc::new(|| 0), || {
        let first = vec![7u8; 16];
        std::hint::black_box(&first);
    });
    // Taken after the earlier run ended: no reservation to read.
    let late = Peaks::claim().expect("the trace is allocated");

    let reserved = Arc::new(AtomicU64::new(0));
    let read = Arc::clone(&reserved);
    let ((), held) = held_against(Arc::new(move || read.load(Ordering::Relaxed)), || {
        reserved.store(4 * MIB as u64, Ordering::Relaxed);
        let within = vec![8u8; MIB];
        std::hint::black_box(&within);
        let small: Vec<Box<u64>> = (0..64).map(Box::new).collect();
        std::hint::black_box(&small);
        // The late writer gets its turn only now.
        Peaks::record(&late, 0, 1, Maker::Other);
        drop(small);
        drop(within);
        reserved.store(0, Ordering::Relaxed);
    });
    assert_eq!(held.over, None, "{held:?}");
}

/// A transient reserved before it is allocated and released after it is
/// freed never stands over the reservation.
#[test]
fn a_reserved_transient_is_within_its_reservation() {
    let reserved = Arc::new(AtomicU64::new(0));
    let read = Arc::clone(&reserved);
    let ((), held) = held_against(Arc::new(move || read.load(Ordering::Relaxed)), || {
        reserved.store(2 * MIB as u64, Ordering::Relaxed);
        let within = vec![5u8; MIB];
        std::hint::black_box(&within);
        drop(within);
        reserved.store(0, Ordering::Relaxed);
    });
    assert_eq!(held.over, None, "{held:?}");
    assert!(held.transient >= MIB, "{held:?}");
}
