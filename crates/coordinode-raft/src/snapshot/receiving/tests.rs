use futures_util::FutureExt as _;

use super::*;

/// The leader of `term`, as its transfers name it.
fn leader(term: u64) -> Vote {
    Vote::new_committed(term, term)
}

fn ended(transfer: &Transfer) -> bool {
    transfer.superseded().now_or_never().is_some()
}

/// The latest transfer of the same leader, or of a newer one, ends the one
/// before it and gets the slot only when that one let its store go.
#[tokio::test]
async fn a_later_transfer_ends_the_one_before_and_waits_for_its_slot() {
    let receiving = Receiving::default();
    let first = receiving.admit(leader(1)).expect("the first");
    let held = first.slot().await;
    assert!(!ended(&first), "nothing else was sent");

    let again = receiving
        .admit(leader(1))
        .expect("the same leader sends again");
    assert!(ended(&first));
    let newer = receiving.admit(leader(2)).expect("a newer leader");
    assert!(ended(&again), "ended before it had its turn");
    assert!(!ended(&newer));

    assert!(newer.slot().now_or_never().is_none(), "the store is there");
    drop(held);
    assert!(newer.slot().now_or_never().is_some());
}

/// A leader voted out cannot end the transfer of the one that followed it,
/// whether that transfer is still under way or not.
#[test]
fn a_transfer_of_an_older_leader_is_refused_and_ends_nothing() {
    let receiving = Receiving::default();
    let newest = receiving.admit(leader(3)).expect("the newest leader");
    assert!(receiving.admit(leader(2)).is_none());
    assert!(!ended(&newest));
    drop(newest);
    assert!(receiving.admit(leader(2)).is_none(), "nor after it");
    assert!(receiving.admit(leader(3)).is_some());
}

/// A receive hears that nobody waits for it exactly once nobody does.
#[test]
fn a_receive_is_given_up_when_its_waiter_goes() {
    let (waiting, given_up) = GivenUp::watch();
    let seen = given_up.clone();
    assert!(!seen.is_set());
    drop(waiting);
    assert!(seen.is_set() && given_up.is_set());
}
