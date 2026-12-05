use super::*;

fn slots(commands: usize, session_commands: usize) -> CommandSlots {
    CommandSlots::new(
        SlotCount::new(commands).expect("commands"),
        SlotCount::new(session_commands).expect("session commands"),
        0,
    )
}

/// A member runs no more commands at once than its slots, from all its
/// sessions and single calls together; a freed slot is taken again.
#[test]
fn the_member_bounds_every_command_however_it_arrives() {
    let slots = slots(2, 2);
    let (one, two) = (slots.session(), slots.session());
    let first = one.take().expect("the first command runs");
    let second = two.take().expect("another session's runs beside it");
    assert!(
        slots.take().is_none(),
        "a single call past the member's slots is refused"
    );
    assert!(
        one.take().is_none(),
        "a session's command past them is refused"
    );
    drop(first);
    assert!(slots.take().is_some(), "a freed slot is taken again");
    drop(second);
    assert_eq!(
        slots.available(),
        2,
        "every slot comes back once its command ends"
    );
}

/// A session runs no more commands at once than its own slots, and a session
/// at its bound leaves the member's slots to the others.
#[test]
fn a_session_at_its_bound_takes_nothing_of_the_member() {
    let slots = slots(4, 1);
    let session = slots.session();
    let _running = session.take().expect("the session's one command runs");
    assert!(session.take().is_none(), "its second is refused");
    assert_eq!(slots.available(), 3, "the refusal took no member slot");
    assert!(
        slots.session().take().is_some(),
        "another session still runs"
    );
}

/// A command that only ends work runs on a member out of slots, takes none of
/// them, and a session runs no more such commands at once than its own bound.
#[test]
fn an_ending_runs_on_a_full_member_within_its_sessions_bound() {
    let slots = slots(1, 2);
    let session = slots.session();
    let _busy = slots.take().expect("the member's one slot");
    let first = session.take_ending().expect("an ending on a full member");
    let _second = session.take_ending().expect("a second within the bound");
    assert!(
        session.take_ending().is_none(),
        "a third past the session's bound is refused"
    );
    assert_eq!(slots.available(), 0, "endings took no member slot");
    drop(first);
    assert!(
        session.take_ending().is_some(),
        "a freed one is taken again"
    );
}

/// A member with one slot and room for `waiting` commands to wait for it.
fn waiting_slots(waiting: usize) -> CommandSlots {
    CommandSlots::new(
        SlotCount::new(1).expect("commands"),
        SlotCount::new(4).expect("session commands"),
        waiting,
    )
}

/// The place a claim made while no slot is free gives.
fn waiting(claim: Option<Claim>) -> SlotWait {
    match claim {
        Some(Claim::Waiting(wait)) => wait,
        other => panic!("a place to wait, not {other:?}"),
    }
}

/// With no slot free a command takes a place to wait instead of being
/// refused, places are bounded, and slots go to waiters in the order they
/// began to wait.
#[tokio::test]
async fn waiters_take_freed_slots_in_order_within_their_places() {
    let slots = waiting_slots(2);
    let held = slots.take().expect("the one slot");
    let first = waiting(slots.claim());
    let second = waiting(slots.session().claim());
    assert!(
        slots.claim().is_none(),
        "a command past the waiting places is refused"
    );

    let first = tokio::spawn(first.slot(None));
    tokio::task::yield_now().await;
    let second = tokio::spawn(second.slot(None));
    tokio::task::yield_now().await;
    drop(held);
    let first_slot = first
        .await
        .unwrap()
        .expect("the first waiter gets the slot");
    tokio::task::yield_now().await;
    assert!(!second.is_finished(), "the second still waits");
    assert!(
        matches!(slots.claim(), Some(Claim::Waiting(_))),
        "the first waiter's place is free again"
    );
    drop(first_slot);
    drop(second.await.unwrap().expect("then the second"));
    assert_eq!(slots.available(), 1);
}

/// A waiter whose time runs out gets no slot and gives its place back; one
/// that is dropped gives its place back too; a member that stops taking
/// commands ends its waiters and takes no new ones.
#[tokio::test]
async fn a_wait_ends_at_its_time_its_drop_or_the_members_close() {
    let slots = waiting_slots(1);
    let held = slots.take().expect("the one slot");

    let until = Instant::now() + std::time::Duration::from_millis(20);
    let failed = waiting(slots.claim())
        .slot(Some(until))
        .await
        .expect_err("no slot came");
    assert_eq!(failed.end(), SlotWaitEnd::TimedOut);
    drop(failed);

    let dropped = waiting(slots.claim());
    drop(dropped);
    let stopped = waiting(slots.claim())
        .slot_unless(None, std::future::ready(()))
        .await
        .expect_err("stopped");
    assert_eq!(stopped.end(), SlotWaitEnd::Stopped);
    drop(stopped);

    let pending = tokio::spawn(waiting(slots.claim()).slot(None));
    tokio::task::yield_now().await;
    slots.close();
    let closed = pending.await.unwrap().expect_err("the member closed");
    assert_eq!(closed.end(), SlotWaitEnd::Closed);
    assert!(slots.claim().is_none(), "a closed member takes none");
    assert!(slots.session().claim().is_none());
    drop(held);
}

/// A session's command waiting for an earlier one of its transaction holds
/// one of its session's waiting places and none of the member's; at its
/// turn it claims a slot, or is refused keeping its place until dropped.
#[tokio::test]
async fn a_turn_place_holds_no_slot_until_its_turn() {
    let slots = waiting_slots(0);
    let session = slots.session();
    let places: Vec<TurnPlace> = (0..4)
        .map(|_| session.turn_place().expect("a place"))
        .collect();
    assert!(
        session.turn_place().is_none(),
        "past the session's places a command is refused"
    );
    assert_eq!(slots.available(), 1, "waiting places hold no slot");

    let mut places = places.into_iter();
    let first = places.next().expect("a place");
    let slot = match first.claim() {
        Ok(Claim::Ready(slot)) => slot,
        other => panic!("a free slot at its turn, not {other:?}"),
    };
    let refill = session
        .turn_place()
        .expect("the place is given back once the slot is taken");
    let refused = places
        .next()
        .expect("a place")
        .claim()
        .expect_err("no slot free and no member place to wait in");
    assert!(
        session.turn_place().is_none(),
        "a refused command keeps its place until dropped"
    );
    drop(refused);
    assert!(session.turn_place().is_some());
    drop((slot, refill));
}

/// No slots, or more than can be counted, is no count.
#[test]
fn a_count_of_none_or_too_many_is_refused() {
    assert!(SlotCount::new(0).is_none());
    assert!(SlotCount::new(SlotCount::MAX + 1).is_none());
    assert_eq!(SlotCount::new(1).map(SlotCount::get), Some(1));
    assert_eq!(
        SlotCount::new(SlotCount::MAX).map(SlotCount::get),
        Some(SlotCount::MAX)
    );
}
