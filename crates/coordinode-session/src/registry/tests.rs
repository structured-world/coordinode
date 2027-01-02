use super::*;
use coordinode_core::budget::{CHECK_EVERY, CancelFlag, DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};

/// The sessions listed with all the room they take.
fn sessions(reg: &SessionRegistry) -> Vec<SessionSnapshot> {
    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    reg.sessions(&mut budget.empty_charge()).expect("room")
}

fn txid(n: u8) -> TransactionId {
    TransactionId::from_raw([n; 16])
}

#[test]
fn registers_sessions_with_distinct_ids_and_snapshots_them() {
    let reg = SessionRegistry::new();
    let a = reg.register_session("10.0.0.1:1".into());
    let b = reg.register_session("10.0.0.2:2".into());
    assert_ne!(a, b, "session ids are distinct");

    let snap = sessions(&reg);
    assert_eq!(snap.len(), 2);
    assert!(
        snap.iter()
            .all(|s| s.in_flight == 0 && s.attached.is_empty())
    );
    assert!(snap.iter().any(|s| s.peer == "10.0.0.1:1"));
}

#[test]
fn close_session_removes_it() {
    let reg = SessionRegistry::new();
    let id = reg.register_session("p".into());
    reg.close_session(id);
    assert!(sessions(&reg).is_empty());
}

#[test]
fn in_flight_counts_up_and_down_without_underflow() {
    let reg = SessionRegistry::new();
    let id = reg.register_session("p".into());
    reg.request_started(id);
    reg.request_started(id);
    assert_eq!(sessions(&reg)[0].in_flight, 2);
    reg.request_finished(id);
    assert_eq!(sessions(&reg)[0].in_flight, 1);
    // Extra finishes must not underflow past zero.
    reg.request_finished(id);
    reg.request_finished(id);
    assert_eq!(sessions(&reg)[0].in_flight, 0);
}

/// A session's attachments are reported as the transaction IDs a client
/// carries, and detaching one leaves the others.
#[test]
fn attachments_appear_and_detach_one_at_a_time() {
    let reg = SessionRegistry::new();
    let id = reg.register_session("p".into());
    reg.attach(id, txid(1));
    reg.attach(id, txid(2));
    reg.attach(id, txid(2));
    reg.detach(id, &txid(1));

    assert_eq!(sessions(&reg)[0].attached, [txid(2)]);
}

/// A listing takes no memory its reader has no room for: it is refused, and
/// what it charged goes with its charge. With the room it charges at least
/// what its texts take.
#[test]
fn a_listing_is_refused_without_room_for_its_texts() {
    const PEER: usize = 1 << 20;
    let reg = SessionRegistry::new();
    let id = reg.register_session("p".repeat(PEER));
    reg.attach(id, txid(1));

    let short = QueryBudget::new(PEER as u64 / 2);
    let mut paid = short.empty_charge();
    let refused = reg.sessions(&mut paid);
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    drop(paid);
    assert_eq!(short.memory_used(), 0);

    let enough = QueryBudget::new(2 * PEER as u64);
    let mut paid = enough.empty_charge();
    let listed = reg.sessions(&mut paid).expect("room");
    assert_eq!(listed[0].peer.len(), PEER);
    assert_eq!(listed[0].attached, [txid(1)]);
    assert!(paid.bytes() >= PEER as u64, "{} bytes", paid.bytes());
}

/// A reader that gave up ends the walk over many sessions, and the registry
/// goes on.
#[test]
fn a_cancelled_reader_stops_inside_the_walk() {
    let reg = SessionRegistry::new();
    let many = 4 * CHECK_EVERY;
    for _ in 0..many {
        reg.register_session("p".into());
    }
    let flag = CancelFlag::new();
    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT).with_cancel(flag.clone());
    flag.cancel();
    let stopped = reg.sessions(&mut budget.empty_charge());
    assert!(
        matches!(stopped, Err(BudgetStop::Cancelled)),
        "{:?}",
        stopped.map(|listed| listed.len())
    );
    assert!(budget.work_done() < many, "{} units", budget.work_done());
    reg.register_session("p".into());
    assert_eq!(sessions(&reg).len() as u64, many + 1);
}
