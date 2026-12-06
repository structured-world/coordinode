use std::collections::HashMap;

use tonic_types::{ErrorDetails, StatusExt as _};

use super::*;
use crate::operation::{Issuer, IssuerState};

fn op() -> OperationRef {
    Issuer::new(
        IssuerState {
            issuer: [1; 16],
            incarnation: 1,
            next_sequence: 1,
            deployment: [2; 16],
        },
        None,
    )
    .allocate()
    .unwrap()
}

fn refusal(code: tonic::Code, reason: &str, metadata: &[(&str, &str)]) -> ClientError {
    let metadata: HashMap<String, String> = metadata
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    tonic::Status::with_error_details(
        code,
        "refused",
        ErrorDetails::with_error_info(reason, "coordinode.dev", metadata),
    )
    .into()
}

/// Transaction IDs are version-4 UUIDs, and two are never equal.
#[test]
fn transaction_ids_are_random_uuids() {
    let a = random_txid();
    let b = random_txid();
    assert_ne!(a, b);
    assert_eq!(a[6] >> 4, 4, "version 4");
    assert_eq!(a[8] >> 6, 0b10, "RFC 9562 variant");
}

/// A refusal naming a settled operation becomes OperationSettled with its
/// outcome; one without an operation stays the plain refusal.
#[test]
fn a_settled_refusal_names_its_operation() {
    let operation = op();
    let settled = settle(
        Some(operation),
        refusal(
            tonic::Code::FailedPrecondition,
            "OPERATION_SETTLED",
            &[("outcome", "COMMITTED"), ("commit_ts", "8")],
        ),
    );
    match settled {
        ClientError::OperationSettled {
            operation: named,
            outcome,
            ..
        } => {
            assert_eq!(named, operation);
            assert_eq!(outcome, crate::OperationOutcome::Committed { commit_ts: 8 });
        }
        other => panic!("{other}"),
    }
    let unbound = settle(
        None,
        refusal(tonic::Code::FailedPrecondition, "OPERATION_SETTLED", &[]),
    );
    assert!(matches!(unbound, ClientError::Server(_)), "{unbound}");
}

/// An outcome the server itself does not know is an unknown outcome of the
/// operation, never a refusal.
#[test]
fn a_server_unknown_outcome_carries_the_operation() {
    let operation = op();
    let unknown = settle(
        Some(operation),
        refusal(tonic::Code::Unavailable, "WRITE_OUTCOME_UNKNOWN", &[]),
    );
    assert!(
        matches!(unknown, ClientError::OutcomeUnknown { operation: named, .. } if named == operation),
        "{unknown}"
    );
}

/// A plain refusal of a bound write stays a refusal: nothing was applied.
#[test]
fn a_conflict_stays_a_refusal() {
    let refused = settle(
        Some(op()),
        refusal(tonic::Code::Aborted, "TRANSACTION_CONFLICT", &[]),
    );
    assert_eq!(refused.reason(), Some(Reason::TransactionConflict));
}

/// A lost commit answer with an operation is resolvable; without one it is
/// the bare cause.
#[test]
fn a_lost_commit_answer_is_resolvable_only_with_an_operation() {
    let operation = op();
    assert!(matches!(
        unknown(Some(operation), ClientError::SessionClosed),
        ClientError::OutcomeUnknown { .. }
    ));
    assert!(matches!(
        unknown(None, ClientError::SessionClosed),
        ClientError::SessionClosed
    ));
}

/// Expectations carry the version, or its absence for create-if-absent.
#[test]
fn expectations_carry_versions() {
    assert_eq!(Expect::version(5, 9).to_proto().version, Some(9));
    assert_eq!(Expect::absent(5).to_proto().version, None);
    assert_eq!(Expect::absent(5).to_proto().node_id, 5);
}
