use super::*;

/// A reservation within the limit is held until its charge drops, and the
/// peak remembers the most held at once.
#[test]
fn a_reservation_is_held_until_its_charge_drops() {
    let budget = QueryBudget::new(100);
    {
        let a = budget.reserve(40).expect("within the limit");
        let b = budget.reserve(60).expect("exactly the limit");
        assert_eq!((a.bytes(), b.bytes()), (40, 60));
        assert_eq!(budget.memory_used(), 100);
    }
    assert_eq!(budget.memory_used(), 0, "both returned");
    assert_eq!(budget.memory_peak(), 100);
}

/// Memory that changes owner is paid for once: moving bytes between two
/// charges of one budget leaves what the budget holds as it was, a move of
/// more than the source holds is refused with neither charge changed, and
/// each charge returns what it ends with.
#[test]
fn a_charge_moves_to_another_owner_without_paying_twice() {
    let budget = QueryBudget::new(100);
    let mut batch = budget.reserve(80).expect("within the limit");
    let mut found = budget.empty_charge();
    batch.transfer(30, &mut found).expect("held");
    assert_eq!((batch.bytes(), found.bytes()), (50, 30));
    assert_eq!(budget.memory_used(), 80, "nothing paid again");
    assert_eq!(
        batch.transfer(51, &mut found),
        Err(TransferRefused::MoreThanHeld {
            held: 50,
            asked: 51
        }),
        "memory it does not hold would move unpaid"
    );
    assert_eq!((batch.bytes(), found.bytes()), (50, 30), "neither changed");
    batch.transfer(50, &mut found).expect("all it holds");
    assert_eq!((batch.bytes(), found.bytes()), (0, 80));
    drop(batch);
    assert_eq!(
        budget.memory_used(),
        80,
        "the moved bytes stay with their owner"
    );
    drop(found);
    assert_eq!(budget.memory_used(), 0);
}

/// A charge never moves to another budget's charge, whose drop would return
/// bytes the first budget lent: the move is refused and neither budget nor
/// charge changes.
#[test]
fn a_charge_does_not_move_to_another_budget() {
    let one = QueryBudget::new(100);
    let other = QueryBudget::new(100);
    let mut from = one.reserve(40).expect("within the limit");
    let mut to = other.reserve(10).expect("within the limit");
    assert_eq!(
        from.transfer(20, &mut to),
        Err(TransferRefused::OtherBudget)
    );
    assert_eq!((from.bytes(), to.bytes()), (40, 10));
    drop(from);
    drop(to);
    assert_eq!((one.memory_used(), other.memory_used()), (0, 0));
}

/// Memory handed to the query's later stages stays reserved after its charge
/// is let go, so what they hold still counts against the limit; an empty
/// charge grows like any other.
#[test]
fn a_charge_kept_for_the_query_stays_reserved() {
    let budget = QueryBudget::new(100);
    let mut rows = budget.empty_charge();
    assert_eq!(budget.memory_used(), 0);
    rows.grow(60).expect("within the limit");
    rows.keep_until_query_ends();
    assert_eq!(budget.memory_used(), 60, "still held by the rows handed on");
    // Rows dropped before the query ends make room again, in a part of the
    // query as in all of it.
    budget.give_back_kept(20);
    assert_eq!(budget.memory_used(), 40);
    budget.give_back_kept(0);
    let whole = std::sync::Arc::new(budget);
    let part = whole.part();
    part.reserve(50)
        .expect("room again")
        .keep_until_query_ends();
    part.give_back_kept(30);
    assert_eq!((part.memory_used(), whole.memory_used()), (20, 60));
    drop(part);
    assert_eq!(whole.memory_used(), 40);
    let budget = whole;
    assert!(budget.reserve(61).is_err(), "the kept rows count");
    budget.reserve(60).expect("what is left");
}

/// A reservation past the limit is refused before anything is held, names
/// what it asked for, and leaves the budget as it was.
#[test]
fn a_reservation_past_the_limit_is_refused_and_changes_nothing() {
    let budget = QueryBudget::new(100);
    let _held = budget.reserve(70).expect("within the limit");
    let refused = budget.reserve(31);
    assert_eq!(
        refused.err(),
        Some(BudgetStop::Memory {
            requested: 31,
            used: 70,
            limit: 100,
        })
    );
    assert_eq!(budget.memory_used(), 70);
    assert_eq!(budget.memory_peak(), 70, "a refused reservation is no peak");
    assert!(budget.reserve(30).is_ok(), "the rest is still there");
}

/// A request near the top of the integer range is refused, not wrapped into
/// a small number that fits.
#[test]
fn a_huge_request_is_refused_rather_than_wrapping() {
    let budget = QueryBudget::new(QUERY_MEMORY_CEILING);
    let _held = budget.reserve(10).expect("within the limit");
    assert!(matches!(
        budget.reserve(u64::MAX - 5),
        Err(BudgetStop::Memory { .. })
    ));
    assert_eq!(budget.memory_used(), 10);
}

/// A charge grows before the growth it pays for and shrinks as memory is
/// released; a refused growth keeps what it held, and a shrink never returns
/// more than the charge holds.
#[test]
fn a_charge_grows_and_shrinks_with_its_memory() {
    let budget = QueryBudget::new(100);
    let mut charge = budget.reserve(10).expect("within the limit");
    charge.grow(50).expect("within the limit");
    assert_eq!(budget.memory_used(), 60);
    assert!(charge.grow(41).is_err());
    assert_eq!(charge.bytes(), 60, "a refused growth keeps what it held");
    charge.shrink(25);
    assert_eq!((charge.bytes(), budget.memory_used()), (35, 35));
    charge.shrink(1_000);
    assert_eq!((charge.bytes(), budget.memory_used()), (0, 0));
    drop(charge);
    assert_eq!(
        budget.memory_used(),
        0,
        "an emptied charge returns nothing twice"
    );
}

/// Operators sharing one budget from several threads never hold more than
/// the limit together, and a reservation that fits is never refused because
/// another thread's refused one passed through the counter.
#[test]
fn parallel_reservations_share_one_limit() {
    let budget = QueryBudget::new(1_000);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..10_000 {
                    // Each thread fits on its own: 8 x 100 is under 1000, so
                    // only an add-then-undo counter could refuse these.
                    let charge = budget.reserve(100).expect("fits beside the others");
                    // A request that never fits must not disturb the others.
                    assert!(budget.reserve(2_000).is_err());
                    drop(charge);
                }
            });
        }
    });
    assert_eq!(budget.memory_used(), 0);
    assert!(budget.memory_peak() <= 1_000);
}

fn fake_now() -> u64 {
    NOW.load(Ordering::Acquire)
}

static NOW: AtomicU64 = AtomicU64::new(0);

/// Work is counted as done; the deadline is checked every CHECK_EVERY units,
/// not per unit, and stops the query once passed.
#[test]
fn the_deadline_is_checked_as_work_accrues() {
    NOW.store(0, Ordering::Release);
    let budget = QueryBudget::new(100).with_deadline(1_000, fake_now);
    for _ in 0..CHECK_EVERY - 1 {
        budget.work(1).expect("before the deadline");
    }
    NOW.store(1_000, Ordering::Release);
    assert_eq!(
        budget.work(1),
        Err(BudgetStop::Deadline),
        "the CHECK_EVERY-th unit checks"
    );
    assert_eq!(budget.work_done(), CHECK_EVERY);
    assert_eq!(budget.check(), Err(BudgetStop::Deadline));
}

/// What is left of a query's time: the distance to its deadline, zero once
/// passed, none without one.
#[test]
fn time_left_counts_down_to_zero_and_none_without_a_deadline() {
    static NOW_LEFT: AtomicU64 = AtomicU64::new(0);
    fn now() -> u64 {
        NOW_LEFT.load(Ordering::Acquire)
    }
    let budget = QueryBudget::new(100).with_deadline(1_000_000, now);
    NOW_LEFT.store(400_000, Ordering::Release);
    assert_eq!(
        budget.time_left(),
        Some(core::time::Duration::from_nanos(600_000))
    );
    NOW_LEFT.store(2_000_000, Ordering::Release);
    assert_eq!(budget.time_left(), Some(core::time::Duration::ZERO));
    assert_eq!(QueryBudget::new(100).time_left(), None);
}

/// Work between checks is not interrupted, even past the deadline: the cost
/// of a check is paid once per CHECK_EVERY units.
#[test]
fn work_between_checks_reads_no_clock() {
    NOW.store(5_000, Ordering::Release);
    let budget = QueryBudget::new(100).with_deadline(1_000, fake_now);
    for _ in 0..CHECK_EVERY - 1 {
        budget.work(1).expect("no check yet");
    }
    assert!(budget.work(1).is_err());
}

/// A cancelled query is stopped at its next check, and a budget without a
/// deadline never stops for time.
#[test]
fn cancellation_stops_at_the_next_check() {
    let budget = QueryBudget::new(100);
    budget
        .work(CHECK_EVERY * 3)
        .expect("no deadline, not cancelled");
    budget.cancel();
    assert_eq!(budget.check(), Err(BudgetStop::Cancelled));
    assert_eq!(budget.work(CHECK_EVERY), Err(BudgetStop::Cancelled));
}

/// A part spends from the whole's limit while it lives, and what it kept
/// for the rest of its evaluation returns to the whole when it is dropped;
/// what the whole kept itself stays.
#[test]
fn a_part_returns_what_it_kept_when_it_ends() {
    let whole = Arc::new(QueryBudget::new(100));
    whole.reserve(30).expect("whole").keep_until_query_ends();
    for _ in 0..10 {
        let part = whole.part();
        part.reserve(60).expect("part").keep_until_query_ends();
        assert_eq!(whole.memory_used(), 90);
        assert!(
            matches!(part.reserve(20), Err(BudgetStop::Memory { limit: 100, .. })),
            "the part is held to the whole's limit"
        );
        let mut charge = part.empty_charge();
        charge.grow(5).expect("within");
        charge.shrink(5);
        assert_eq!(whole.memory_used(), 90);
    }
    assert_eq!(whole.memory_used(), 30);
    assert_eq!(whole.memory_peak(), 95);
}

/// Memory that outlives its evaluation moves to the budget the part belongs
/// to without being reserved twice: with no room for a second copy it moves,
/// the rest returns with the part, and the moved bytes with their new owner.
#[test]
fn a_part_hands_what_outlives_it_to_the_whole() {
    let whole = Arc::new(QueryBudget::new(100));
    let mut part = whole.part();
    part.reserve(90).expect("within").keep_until_query_ends();
    let mut result = whole.empty_charge();
    part.hand_to_whole(60, &mut result).expect("kept");
    assert_eq!((result.bytes(), part.memory_used()), (60, 30));
    assert_eq!((whole.memory_used(), whole.memory_peak()), (90, 90));
    drop(part);
    assert_eq!(whole.memory_used(), 60);
    drop(result);
    assert_eq!(whole.memory_used(), 0);
}

/// A live charge on a part is the query's to count: the part returns only
/// what is kept until it ends, once, and the room left is the query's from
/// wherever it is asked. Bugs prevented: every charge inside a part was
/// counted twice over, and a part told the room its query had already spent.
#[test]
fn a_part_counts_what_it_keeps_and_the_query_what_is_held() {
    let query = Arc::new(QueryBudget::new(100));
    let own = query.reserve(10).expect("within");
    let part = Arc::new(query.part());
    let inner = part.part();
    let mut live = inner.reserve(30).expect("within");
    assert_eq!((inner.memory_used(), query.memory_used()), (0, 40));
    let left = [&inner, &part, &query].map(QueryBudget::memory_left);
    assert_eq!(left, [60, 60, 60]);
    assert_eq!(
        inner.out_of_memory(61),
        inner.reserve(61).expect_err("no room")
    );

    let mut kept = live.empty_like();
    live.transfer(20, &mut kept).expect("held");
    kept.keep_until_query_ends();
    assert_eq!((inner.memory_used(), query.memory_used()), (20, 40));
    drop(live);
    assert_eq!((inner.memory_used(), query.memory_used()), (20, 30));
    drop(inner);
    assert_eq!((part.memory_used(), query.memory_used()), (0, 10));
    drop(own);
    assert_eq!((query.memory_used(), query.memory_peak()), (0, 40));
}

/// Neither more than the part keeps, nor to a budget it is not directly a
/// part of: a refused move leaves every count as it was.
#[test]
fn a_part_hands_over_only_what_it_keeps_and_only_to_its_whole() {
    let whole = Arc::new(QueryBudget::new(100));
    let part = Arc::new(whole.part());
    let mut inner = part.part();
    inner.reserve(40).expect("within").keep_until_query_ends();

    let mut near = part.empty_charge();
    assert_eq!(
        inner.hand_to_whole(41, &mut near),
        Err(TransferRefused::MoreThanHeld {
            held: 40,
            asked: 41
        })
    );
    let mut far = whole.empty_charge();
    assert_eq!(
        inner.hand_to_whole(40, &mut far),
        Err(TransferRefused::OtherBudget),
        "past the part between them, whose count would keep the bytes"
    );
    assert_eq!(
        QueryBudget::new(100).hand_to_whole(0, &mut near),
        Err(TransferRefused::OtherBudget),
        "a whole is a part of nothing"
    );
    assert_eq!((near.bytes(), far.bytes()), (0, 0));
    assert_eq!((inner.memory_used(), whole.memory_used()), (40, 40));
}

/// However deep a part is, the query alone admits its memory and counts its
/// work, once: the parts between count only what is handed to them, and each
/// returns its own when it ends. Bug prevented: every level between paid for
/// each reservation again, so a row cost more the deeper its operator.
#[test]
fn a_part_of_a_part_spends_from_the_query_once() {
    let query = Arc::new(QueryBudget::new(100));
    let mut outer = Arc::new(query.part());
    let inner = outer.part();
    inner.reserve(40).expect("within").keep_until_query_ends();
    inner.work(3).expect("not cancelled");
    let used = |inner: &QueryBudget, outer: &QueryBudget| {
        [inner, outer, &query].map(QueryBudget::memory_used)
    };
    assert_eq!(used(&inner, &outer), [40, 0, 40]);
    assert_eq!((query.work_done(), query.memory_peak()), (3, 40));
    assert!(
        matches!(
            inner.reserve(61),
            Err(BudgetStop::Memory {
                requested: 61,
                used: 40,
                limit: 100
            })
        ),
        "held to what the query has left"
    );

    let mut taken = outer.empty_charge();
    let mut inner = inner;
    inner.hand_to_whole(30, &mut taken).expect("kept");
    // A live charge on the outer part returns its bytes itself.
    assert_eq!(used(&inner, &outer), [10, 0, 40]);
    drop(inner);
    assert_eq!((outer.memory_used(), query.memory_used()), (0, 30));
    taken.shrink(5);
    taken.keep_until_query_ends();
    assert_eq!((outer.memory_used(), query.memory_used()), (25, 25));

    // What came from the inner part goes on to the query as its own does.
    let mut result = query.empty_charge();
    let owned = Arc::get_mut(&mut outer).expect("one owner is left");
    owned.hand_to_whole(20, &mut result).expect("kept");
    drop(outer);
    assert_eq!(query.memory_used(), 20);
    drop(result);
    assert_eq!((query.memory_used(), query.memory_peak()), (0, 40));
}

/// A part something still holds is not its owner's alone, so nothing of it
/// can be handed over: neither while a part of it lives nor while another
/// handle to it may have charges. Bug prevented: a live charge's bytes were
/// moved, and returned a second time by its drop.
#[test]
fn a_part_still_shared_hands_nothing_over() {
    let whole = Arc::new(QueryBudget::new(100));
    let mut part = Arc::new(whole.part());

    let inner = part.part();
    let nested = inner.reserve(50).expect("within");
    assert!(Arc::get_mut(&mut part).is_none(), "a part of it lives");
    drop(nested);
    drop(inner);

    let other = Arc::clone(&part);
    let live = other.reserve(90).expect("within");
    assert!(Arc::get_mut(&mut part).is_none(), "a charge on it lives");
    drop(live);
    drop(other);

    let owned = Arc::get_mut(&mut part).expect("one owner is left");
    let mut result = whole.empty_charge();
    assert_eq!(
        owned.hand_to_whole(1, &mut result),
        Err(TransferRefused::MoreThanHeld { held: 0, asked: 1 }),
        "what the charges held went back with them"
    );
    assert_eq!(whole.memory_used(), 0);
}

/// Memory held for the query from inside a part, itself a part of a part,
/// stays reserved after the parts end, returns when its owner drops it, and
/// is refused past the query's limit with nothing left reserved.
#[test]
fn memory_held_for_the_query_outlives_the_part_it_was_made_in() {
    let whole = Arc::new(QueryBudget::new(100));
    let part = Arc::new(whole.part());
    let inner = Arc::new(part.part());
    let held = inner.hold_for_query(60).expect("within");
    assert_eq!(
        inner.hold_for_query(50).err(),
        Some(BudgetStop::Memory {
            requested: 50,
            used: 60,
            limit: 100,
        })
    );
    drop(inner);
    drop(part);
    assert_eq!(whole.memory_used(), 60);
    drop(held);
    assert_eq!(whole.memory_used(), 0);
}

/// Memory held for the query grows and shrinks with what it pays for: a
/// growth past the limit is refused with what was held still held, and only
/// what is left is returned in the end.
#[test]
fn memory_held_for_the_query_grows_and_shrinks() {
    let whole = Arc::new(QueryBudget::new(100));
    let mut held = whole.hold_for_query(0).expect("nothing yet");
    held.grow(70).expect("within");
    assert_eq!(
        held.grow(40).err(),
        Some(BudgetStop::Memory {
            requested: 40,
            used: 70,
            limit: 100,
        })
    );
    assert_eq!(whole.memory_used(), 70);
    held.shrink(50);
    assert_eq!(whole.memory_used(), 20);
    held.grow(80).expect("what was returned is there again");
    assert_eq!(held.bytes(), 100);
    let mut apart = held.empty_like();
    assert_eq!(apart.bytes(), 0);
    assert!(apart.grow(1).is_err(), "the same query's limit");
    held.shrink(30);
    apart.grow(10).expect("within");
    assert_eq!(whole.memory_used(), 80);
    drop(apart);
    assert_eq!(whole.memory_used(), 70, "each returns its own");
    drop(held);
    assert_eq!(whole.memory_used(), 0);
}

/// A batch hands its work to the budget a full batch at a time, checking
/// then, and the remainder when finished; its scratch is held until it is
/// dropped.
#[test]
fn a_batch_counts_its_work_and_holds_its_scratch() {
    let budget = QueryBudget::new(100);
    let mut batch = BatchedWork::new(&budget);
    batch.reserve(40).expect("scratch");
    assert_eq!(budget.memory_used(), 40);
    for _ in 0..CHECK_EVERY - 1 {
        batch.add(1).expect("below a batch");
    }
    assert_eq!(budget.work_done(), 0, "nothing handed over yet");
    budget.cancel();
    assert_eq!(batch.add(1), Err(BudgetStop::Cancelled));
    assert_eq!(budget.work_done(), CHECK_EVERY);
    batch.add(3).expect("below a batch");
    assert_eq!(batch.finish(), Err(BudgetStop::Cancelled));
    assert_eq!(budget.work_done(), CHECK_EVERY + 3);
    assert_eq!(
        budget.memory_used(),
        0,
        "the scratch returns with the batch"
    );
}

/// A step that is over leaves the charge of what it kept beside what was held
/// before it, and the next one has the rest of the room again. Its work and
/// a cancellation stand.
#[test]
fn a_settled_step_leaves_the_charge_of_what_it_kept() {
    let budget = QueryBudget::new(100);
    let mut batch = BatchedWork::new(&budget);
    batch.reserve(10).expect("held before the steps");
    for step in 0..2 {
        let before = batch.held();
        assert_eq!(before, 10 + 5 * step);
        batch.add(1).expect("below a batch");
        batch.reserve(80).expect("room for one step at a time");
        assert!(matches!(batch.reserve(80), Err(BudgetStop::Memory { .. })));
        batch.settle(before, 5).expect("less than it reserved");
        assert_eq!(budget.memory_used(), before + 5);
    }
    // A step that kept more than it reserved pays the rest, if it can.
    batch.settle(20, 30).expect("room for it");
    assert_eq!((batch.held(), budget.memory_used()), (50, 50));
    assert!(matches!(
        batch.settle(50, 51),
        Err(BudgetStop::Memory { .. })
    ));
    assert_eq!(budget.memory_used(), 50);
    budget.cancel();
    assert_eq!(batch.finish(), Err(BudgetStop::Cancelled));
    assert_eq!((budget.work_done(), budget.memory_used()), (2, 0));
}

/// Loops of a unit each hand their work over once they fill a batch
/// together, and are stopped there.
#[test]
fn a_paused_batch_goes_on_from_where_it_was() {
    let budget = QueryBudget::new(100);
    budget.cancel();
    let mut pending = 0;
    for _ in 0..CHECK_EVERY - 1 {
        let mut batch = BatchedWork::resumed(&budget, pending);
        batch.add(1).expect("below a batch");
        pending = batch.pause();
    }
    assert_eq!((pending, budget.work_done()), (CHECK_EVERY - 1, 0));
    let mut batch = BatchedWork::resumed(&budget, pending);
    assert_eq!(batch.add(1), Err(BudgetStop::Cancelled));
    assert_eq!((batch.pause(), budget.work_done()), (0, CHECK_EVERY));
}

/// Short loops that each hand over their rest are counted together: the one
/// whose units complete a batch of the query's learns that it was cancelled.
/// A loop that did nothing, or ended on a full batch, has no rest to count.
#[test]
fn the_rest_of_a_batch_counts_toward_the_check_of_the_query() {
    let budget = QueryBudget::new(100);
    BatchedWork::new(&budget).hand_over().expect("nothing done");
    let mut full = BatchedWork::new(&budget);
    full.add(CHECK_EVERY).expect("not cancelled");
    full.hand_over().expect("no rest");
    assert_eq!(budget.work_done(), CHECK_EVERY);

    budget.cancel();
    let rest = |units| {
        let mut batch = BatchedWork::new(&budget);
        batch.add(units).expect("below a batch");
        batch.hand_over()
    };
    assert_eq!(rest(CHECK_EVERY - 1), Ok(()));
    assert_eq!(rest(1), Err(BudgetStop::Cancelled));
    assert_eq!(budget.work_done(), 2 * CHECK_EVERY);
}

/// A part counts its work toward the whole's checks and stops for the
/// whole's cancellation.
#[test]
fn a_part_works_and_stops_with_the_whole() {
    let whole = Arc::new(QueryBudget::new(100));
    let part = whole.part();
    part.work(CHECK_EVERY - 1).expect("no check yet");
    whole.cancel();
    assert_eq!(part.check(), Err(BudgetStop::Cancelled));
    assert_eq!(part.work(1), Err(BudgetStop::Cancelled));
    assert_eq!(whole.work_done(), CHECK_EVERY);
}

/// A task waiting on a cancel switch is woken when the switch is thrown
/// from elsewhere, and one thrown before it waits resolves at once.
#[tokio::test]
async fn a_task_waiting_on_a_switch_wakes_when_it_is_thrown() {
    let flag = CancelFlag::new();
    let thrower = flag.clone();
    let waiting = tokio::spawn(async move { flag.thrown().await });
    tokio::task::yield_now().await;
    assert!(!waiting.is_finished(), "nothing thrown yet");
    thrower.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), waiting)
        .await
        .expect("woken by the throw")
        .expect("task");

    thrower.thrown().await;
}

/// Everyone waiting on one switch is woken by its throw. Bug prevented: the
/// second to wait took the place of the first, which then slept on.
#[tokio::test]
async fn a_thrown_switch_wakes_everyone_waiting_on_it() {
    let flag = CancelFlag::new();
    let waiting = [(); 3].map(|()| {
        let flag = flag.clone();
        tokio::spawn(async move { flag.thrown().await })
    });
    tokio::task::yield_now().await;
    assert!(waiting.iter().all(|task| !task.is_finished()));
    flag.cancel();
    for task in waiting {
        tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .expect("woken by the throw")
            .expect("task");
    }
}

/// A wait on a switch keeps one place however often it is polled, and gives
/// it up when it is dropped, leaving the others theirs.
#[test]
fn a_wait_on_a_switch_holds_one_place_until_it_is_dropped() {
    use core::future::Future as _;
    let flag = CancelFlag::new();
    let waiting = || flag.0.waiters.lock().len();
    let mut cx = core::task::Context::from_waker(core::task::Waker::noop());
    let (mut one, mut other) = (Box::pin(flag.thrown()), Box::pin(flag.thrown()));
    assert_eq!(waiting(), 0, "nothing polled yet");
    for _ in 0..3 {
        assert!(one.as_mut().poll(&mut cx).is_pending());
        assert!(other.as_mut().poll(&mut cx).is_pending());
    }
    assert_eq!(waiting(), 2);
    drop(one);
    assert_eq!(waiting(), 1, "the other keeps its place");
    flag.cancel();
    assert_eq!(waiting(), 0);
    assert!(other.as_mut().poll(&mut cx).is_ready());
}

/// What a table is said to grow to covers the one it moves to, whether or not
/// a few entries were removed before. Bug prevented: slots a removal leaves
/// unusable are not in `capacity`, so a table grew to twice what was paid for.
#[test]
fn the_growth_of_a_table_covers_the_one_it_moves_to() {
    use std::collections::HashMap;
    for removed_every in [0, 5] {
        let mut map: HashMap<u32, [u64; 3]> = HashMap::new();
        // The slots of the table in place. `capacity` says how many entries
        // fit, which a removal raises and an insertion into a freed slot
        // may, in the same table.
        let mut slots = 0;
        for at in 0..5000 {
            let room = map.capacity();
            let told = table_growth::<(u32, [u64; 3])>(map.len(), room);
            map.insert(at, [0; 3]);
            if table_buckets(map.capacity()) > slots {
                slots = table_buckets(map.capacity());
                let made = table_bytes::<(u32, [u64; 3])>(map.capacity());
                assert!(told >= made, "{room} to {}: {told} told", map.capacity());
            }
            if removed_every > 0 && at % removed_every == 0 {
                map.remove(&(at / 2));
            }
        }
    }
}

/// A table is told whole: the first entry takes four slots, each as wide as
/// the pair with its padding, and their control bytes.
#[test]
fn a_table_is_counted_with_the_slots_it_does_not_use() {
    let slot = core::mem::size_of::<(u32, u64)>() as u64;
    assert_eq!(table_bytes::<(u32, u64)>(0), 0);
    assert_eq!(table_growth::<(u32, u64)>(0, 0), 4 * slot + 4 + 16);
    assert_eq!(table_growth::<(u32, u64)>(2, 3), 0);
    assert_eq!(table_growth::<(u32, u64)>(3, 3), 8 * slot + 8 + 16);
    assert_eq!(table_growth::<(u32, u64)>(7, 7), 16 * slot + 16 + 16);
}

/// An ordered map is counted by its nodes: one leaf up to the last length
/// that surely fits it, then every node that so many entries may be spread
/// over. The count never falls as the map grows, which is what lets the
/// difference of two lengths pay for the way between them.
#[test]
fn an_ordered_map_is_counted_by_the_nodes_it_may_have() {
    // A row's entry: eleven of them, a link and two short lengths.
    type Name = [u64; 3];
    type Held = [u64; 6];
    let leaf = 808;
    let branch = 904;
    assert_eq!(tree_leaf_bytes::<Name, Held>(), leaf);
    assert_eq!(tree_bytes::<Name, Held>(0), 0);
    for len in 1..TREE_PLACES {
        assert_eq!(tree_bytes::<Name, Held>(len), leaf, "{len} entries");
    }
    // From here two leaves of five may stay below a root of one.
    for len in [11, 12, 16] {
        assert_eq!(
            tree_bytes::<Name, Held>(len),
            2 * leaf + branch,
            "{len} entries"
        );
    }
    assert_eq!(tree_bytes::<Name, Held>(17), 3 * leaf + branch);
    let mut before = 0;
    for len in 0..5_000 {
        let most = tree_bytes::<Name, Held>(len);
        assert!(most >= before, "{len} entries take less than one fewer");
        assert!(tree_least_bytes::<Name, Held>(len) <= most, "{len} entries");
        before = most;
    }
}

/// Room for several items at once is what they need or twice the list,
/// whichever is more, and room that is there already costs nothing.
#[test]
fn room_for_several_items_is_paid_for_at_once() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut list: alloc::vec::Vec<u32> = alloc::vec::Vec::new();
    reserve_charged(&mut list, 0, &mut charge).expect("nothing asked");
    assert_eq!((list.capacity(), charge.bytes()), (0, 0));
    for (more, room) in [(10, 10), (3, 10), (11, 20), (100, 100)] {
        reserve_charged(&mut list, more, &mut charge).expect("room");
        assert_eq!(list.capacity(), room, "for {more} more");
        assert_eq!(charge.bytes(), 4 * room as u64);
    }
    let small = QueryBudget::new(15);
    let mut charge = small.empty_charge();
    let mut list: alloc::vec::Vec<u32> = alloc::vec::Vec::new();
    let refused = reserve_charged(&mut list, 4, &mut charge);
    assert!(
        matches!(refused, Err(BudgetStop::Memory { limit: 15, .. })),
        "{refused:?}"
    );
    assert_eq!((list.capacity(), charge.bytes()), (0, 0));
}

/// Memory held for the query is changed by a function that takes a borrowed
/// charge, and holds what that left it, a refused change included. Bug
/// prevented: a refusal inside lost what was held before it, or gave it back
/// twice.
#[test]
fn memory_held_for_the_query_is_lent_as_a_charge() {
    let whole = Arc::new(QueryBudget::new(100));
    let mut held = whole.hold_for_query(40).expect("within");
    let told = held.with_charge(|charge| {
        assert_eq!(charge.bytes(), 40);
        charge.grow(30).expect("within");
        charge.shrink(10);
        "told"
    });
    assert_eq!((told, held.bytes(), whole.memory_used()), ("told", 60, 60));

    let refused = held.with_charge(|charge| {
        charge.grow(15)?;
        charge.grow(50)
    });
    assert_eq!(
        refused.err(),
        Some(BudgetStop::Memory {
            requested: 50,
            used: 75,
            limit: 100,
        })
    );
    assert_eq!((held.bytes(), whole.memory_used()), (75, 75));
    held.with_charge(|charge| charge.shrink(75));
    assert_eq!((held.bytes(), whole.memory_used()), (0, 0));
    held.with_charge(|charge| charge.grow(5)).expect("within");
    drop(held);
    assert_eq!(whole.memory_used(), 0);
}
