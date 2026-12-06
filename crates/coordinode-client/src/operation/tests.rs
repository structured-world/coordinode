use std::sync::Arc;

use parking_lot::Mutex;

use super::*;

fn state() -> IssuerState {
    IssuerState {
        issuer: [7; 16],
        incarnation: 3,
        next_sequence: 10,
        deployment: [9; 16],
    }
}

/// A reference survives its byte encoding unchanged.
#[test]
fn a_reference_round_trips_through_bytes() {
    let issuer = Issuer::new(state(), None);
    let op = issuer.allocate().unwrap();
    assert_eq!(OperationRef::from_bytes(&op.to_bytes()).unwrap(), op);
    assert!(OperationRef::from_bytes(&[0; 47]).is_err());
}

/// Allocations number one after another from the enrolled start and never
/// repeat.
#[test]
fn allocations_number_in_turn() {
    let issuer = Issuer::new(state(), None);
    let first = issuer.allocate().unwrap();
    let second = issuer.allocate().unwrap();
    assert_eq!((first.sequence(), second.sequence()), (10, 11));
    assert_eq!(first.incarnation(), 3);
    assert_eq!(first.deployment(), [9; 16]);
    assert_eq!(issuer.state().next_sequence, 12);
}

struct Recorded {
    states: Mutex<Vec<IssuerState>>,
    refuse: bool,
}

impl OperationStore for Recorded {
    fn persist(&self, state: &IssuerState) -> Result<(), String> {
        if self.refuse {
            return Err("disk full".into());
        }
        self.states.lock().push(*state);
        Ok(())
    }
}

/// The store records the state past a number before that number is handed
/// out, so a restart resumes beyond it.
#[test]
fn the_store_records_past_each_number_first() {
    let store = Arc::new(Recorded {
        states: Mutex::new(Vec::new()),
        refuse: false,
    });
    let issuer = Issuer::new(state(), Some(store.clone()));
    let op = issuer.allocate().unwrap();
    let recorded = store.states.lock();
    assert_eq!(recorded.last().unwrap().next_sequence, op.sequence() + 1);
}

/// A store that refuses refuses the allocation, and the number is not used.
#[test]
fn a_refusing_store_refuses_the_allocation() {
    let store = Arc::new(Recorded {
        states: Mutex::new(Vec::new()),
        refuse: true,
    });
    let issuer = Issuer::new(state(), Some(store));
    let refused = issuer.allocate().unwrap_err();
    assert!(matches!(refused, ClientError::Persistence(_)), "{refused}");
    assert_eq!(issuer.state().next_sequence, 10);
}

/// Allocations from several threads never repeat a number.
#[test]
fn concurrent_allocations_never_repeat() {
    let issuer = Arc::new(Issuer::new(state(), None));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let issuer = Arc::clone(&issuer);
            std::thread::spawn(move || {
                (0..100)
                    .map(|_| issuer.allocate().unwrap().sequence())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut all: Vec<u64> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 800);
}

/// The resolution states map to outcomes, a committed one with its time.
#[test]
fn resolution_states_map_to_outcomes() {
    let response = |state: wire::OperationState, commit_ts| wire::ResolveOperationResponse {
        state: state as i32,
        commit_ts,
    };
    assert_eq!(
        OperationOutcome::from_proto(&response(wire::OperationState::Committed, 5)),
        OperationOutcome::Committed { commit_ts: 5 }
    );
    assert_eq!(
        OperationOutcome::from_proto(&response(wire::OperationState::Aborted, 0)),
        OperationOutcome::Aborted
    );
    assert_eq!(
        OperationOutcome::from_proto(&response(wire::OperationState::Retired, 0)),
        OperationOutcome::Retired
    );
    assert_eq!(
        OperationOutcome::from_proto(&response(wire::OperationState::Unknown, 0)),
        OperationOutcome::Unknown
    );
}
