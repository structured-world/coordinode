use super::*;
use core::sync::atomic::Ordering;
use std::sync::mpsc::{RecvTimeoutError, channel};

/// Far past what a wait that ends takes.
const PATIENCE: Duration = Duration::from_secs(20);
/// Long enough for a wait that must go on to be seen going on.
const MEANWHILE: Duration = Duration::from_millis(100);

/// A change begins only once the step under way has ended, and the fold
/// begins its next one only once every change has.
/// Bug prevented: a change read the definition a step was about to rewrite,
/// or the end of one change let the fold into another.
#[test]
fn a_change_and_a_step_never_overlap() {
    let turns = FoldTurns::default();
    let step = turns.step(None).expect("nothing is under way");
    std::thread::scope(|threads| {
        let (began, begins) = channel();
        let (end, ends) = channel::<()>();
        let turns = &turns;
        threads.spawn(move || {
            let held = turns.hold(PATIENCE);
            began.send(()).expect("the test listens");
            ends.recv().unwrap_or_default();
            drop(held);
        });
        assert_eq!(
            begins.recv_timeout(MEANWHILE),
            Err(RecvTimeoutError::Timeout),
            "the step is under way"
        );
        drop(step);
        begins.recv_timeout(PATIENCE).expect("the step ended");

        let second = turns.hold(PATIENCE);
        let (stepped, steps) = channel();
        threads.spawn(move || {
            let _step = turns.step(None).expect("its turn");
            stepped.send(()).expect("the test listens");
        });
        end.send(()).expect("the first change is under way");
        assert_eq!(
            steps.recv_timeout(MEANWHILE),
            Err(RecvTimeoutError::Timeout),
            "the second change is under way"
        );
        drop(second);
        steps.recv_timeout(PATIENCE).expect("no change is left");
    });
}

/// Changes that overlap one another without a gap let the fold take a step
/// between them: it waits for those under way when it asked, and the ones
/// asked for later wait for that step.
/// Bug prevented: changes of unrelated labels kept the fold from ever
/// finishing, and the next change of its own label waited for it in vain.
#[test]
fn changes_without_a_gap_do_not_hold_the_fold_for_good() {
    const ROUNDS: usize = 8;

    let turns = &FoldTurns::default();
    std::thread::scope(|threads| {
        let mut under_way = turns.hold(PATIENCE);
        for round in 0..ROUNDS {
            let (stepped, steps) = channel();
            let (go_on, goes_on) = channel::<()>();
            threads.spawn(move || {
                let _step = turns.step(None).expect("its turn");
                stepped.send(()).unwrap_or_default();
                goes_on.recv().unwrap_or_default();
            });
            std::thread::sleep(MEANWHILE);
            let next = threads.spawn(|| turns.hold(PATIENCE));
            std::thread::sleep(MEANWHILE);
            // The next change is asked for before the one under way ends.
            drop(under_way);
            assert_eq!(
                steps.recv_timeout(10 * MEANWHILE),
                Ok(()),
                "round {round}: the fold was passed over"
            );
            assert!(!next.is_finished(), "round {round}: within a step");
            go_on.send(()).expect("the step is under way");
            under_way = next.join().expect("the next change begins");
        }
    });
}

/// A change waits for a step no longer than it was told to, and the fold
/// still stands aside for it afterwards.
/// Bug prevented: a step held back by the log held the change with it.
#[test]
fn a_change_waits_for_a_step_within_its_time() {
    let turns = FoldTurns::default();
    let step = turns.step(None).expect("nothing is under way");
    let held = turns.hold(Duration::from_millis(1));
    drop(step);
    std::thread::scope(|threads| {
        let next = threads.spawn(|| turns.step(None).map(drop));
        std::thread::sleep(MEANWHILE);
        assert!(!next.is_finished(), "the change is under way");
        drop(held);
        next.join().expect("the fold ends").expect("its turn");
    });
}

/// A fold waiting for its turn ends when the service stops, and so does the
/// wait of a change asked for after it.
/// Bug prevented: closing waited for a change that waited for the closing.
#[test]
fn a_fold_waiting_for_its_turn_stops() {
    let turns = FoldTurns::default();
    let stop = AtomicBool::new(false);
    let held = turns.hold(PATIENCE);
    std::thread::scope(|threads| {
        let fold = threads.spawn(|| turns.step(Some(&stop)).map(drop));
        std::thread::sleep(MEANWHILE);
        assert!(!fold.is_finished(), "the change is under way");
        let later = threads.spawn(|| drop(turns.hold(PATIENCE)));
        stop.store(true, Ordering::Release);
        turns.wake();
        assert!(matches!(
            fold.join().expect("the fold ends"),
            Err(BackfillError::Stopped)
        ));
        later.join().expect("the later change goes on");
    });
    drop(held);
}
