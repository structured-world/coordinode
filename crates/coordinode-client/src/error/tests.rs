use std::collections::HashMap;

use tonic_types::ErrorDetails;

use super::*;

fn refusal(code: tonic::Code, reason: &str, metadata: &[(&str, &str)]) -> tonic::Status {
    let metadata: HashMap<String, String> = metadata
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    tonic::Status::with_error_details(
        code,
        "refused",
        ErrorDetails::with_error_info(reason, "coordinode.dev", metadata),
    )
}

/// A duplicate key arrives typed, naming the index it collided in.
#[test]
fn a_duplicate_key_names_its_index() {
    let error = ServerError::from(refusal(
        tonic::Code::AlreadyExists,
        "DUPLICATE_KEY",
        &[("index", "user_email"), ("key", "a@b")],
    ));
    assert_eq!(error.reason(), Some(Reason::DuplicateKey));
    assert_eq!(error.index(), Some("user_email"));
    assert_eq!(error.meta("key"), Some("a@b"));
    assert_eq!(error.domain(), Some("coordinode.dev"));
    assert_eq!(error.code(), tonic::Code::AlreadyExists);
}

/// A revision mismatch carries both versions; an absent version (the node
/// did not exist, or was required absent) reads as None, never as zero.
#[test]
fn a_revision_mismatch_carries_its_versions() {
    let both = ServerError::from(refusal(
        tonic::Code::Aborted,
        "REVISION_MISMATCH",
        &[("expected_version", "7"), ("current_version", "9")],
    ));
    assert_eq!(both.reason(), Some(Reason::RevisionMismatch));
    assert_eq!(both.expected_version(), Some(7));
    assert_eq!(both.current_version(), Some(9));

    let absent = ServerError::from(refusal(
        tonic::Code::Aborted,
        "REVISION_MISMATCH",
        &[("current_version", "9")],
    ));
    assert_eq!(absent.expected_version(), None);
}

/// A settled operation's outcome is decoded from its metadata.
#[test]
fn a_settled_operation_names_its_outcome() {
    let committed = ServerError::from(refusal(
        tonic::Code::FailedPrecondition,
        "OPERATION_SETTLED",
        &[("outcome", "COMMITTED"), ("commit_ts", "42")],
    ));
    assert_eq!(
        committed.settled_outcome(),
        Some(OperationOutcome::Committed { commit_ts: 42 })
    );
    let aborted = ServerError::from(refusal(
        tonic::Code::FailedPrecondition,
        "OPERATION_SETTLED",
        &[("outcome", "ABORTED")],
    ));
    assert_eq!(aborted.settled_outcome(), Some(OperationOutcome::Aborted));
    // Another reason never reads as settled.
    let conflict = ServerError::from(refusal(
        tonic::Code::Aborted,
        "TRANSACTION_CONFLICT",
        &[("outcome", "COMMITTED")],
    ));
    assert_eq!(conflict.settled_outcome(), None);
}

/// A reason the client does not name is kept as sent.
#[test]
fn an_unnamed_reason_is_kept() {
    let error = ServerError::from(refusal(tonic::Code::Internal, "SOMETHING_NEW", &[]));
    assert_eq!(error.reason(), Some(Reason::Other("SOMETHING_NEW".into())));
    assert_eq!(error.reason_str(), Some("SOMETHING_NEW"));
}

/// A status without details is a server error with no reason.
#[test]
fn a_bare_status_has_no_reason() {
    let error = ClientError::from(tonic::Status::unavailable("gone"));
    let server = error.server().unwrap();
    assert_eq!(server.reason(), None);
    assert_eq!(server.code(), tonic::Code::Unavailable);
    assert!(!error.outcome_unknown());
}

/// The reasons that say a write's outcome is unknown mark the error so.
#[test]
fn an_unknown_write_outcome_is_recognised() {
    let error = ClientError::from(refusal(
        tonic::Code::Unavailable,
        "WRITE_OUTCOME_UNKNOWN",
        &[("cause", "LEADERSHIP_LOST")],
    ));
    assert!(error.outcome_unknown());
}

/// The retry delay a RetryInfo names is read.
#[test]
fn a_retry_delay_is_read() {
    let mut details = ErrorDetails::with_error_info("READ_NOT_READY", "d", HashMap::new());
    details.set_retry_info(Some(std::time::Duration::from_millis(250)));
    let status = tonic::Status::with_error_details(tonic::Code::Unavailable, "wait", details);
    assert!(status.get_details_retry_info().is_some());
    let error = ServerError::from(status);
    assert_eq!(error.reason(), Some(Reason::ReadNotReady));
    assert_eq!(
        error.retry_delay(),
        Some(std::time::Duration::from_millis(250))
    );
}
