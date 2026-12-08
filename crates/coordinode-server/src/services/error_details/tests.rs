use super::*;
use tonic_types::StatusExt;

/// Every reason, in the order of [`ordinal`].
const EVERY_REASON: [Reason; 69] = [
    Reason::QuerySyntax,
    Reason::QuerySemantics,
    Reason::UnknownFunction,
    Reason::UnknownProcedure,
    Reason::ProcedureCall,
    Reason::DivideByZero,
    Reason::LongOverflow,
    Reason::VectorDomain,
    Reason::VectorRefused,
    Reason::UnknownTransaction,
    Reason::TransactionIdInUse,
    Reason::TransactionAborted,
    Reason::TransactionBusy,
    Reason::OperationRequired,
    Reason::OperationDiffers,
    Reason::TransactionCommittedOnTimeout,
    Reason::TransactionOutcomeUnknown,
    Reason::TransactionConflict,
    Reason::InvariantRefused,
    Reason::RevisionMismatch,
    Reason::RevisionUnavailable,
    Reason::TransactionTooLarge,
    Reason::CapacityExhausted,
    Reason::StorageFull,
    Reason::SchemaViolation,
    Reason::DuplicateMember,
    Reason::PathNotTraversable,
    Reason::PathTypeMismatch,
    Reason::WriteBackpressure,
    Reason::MemberBusy,
    Reason::NamespaceRequired,
    Reason::UnknownNamespace,
    Reason::NamespaceExists,
    Reason::NamespaceRefused,
    Reason::NamespaceInUse,
    Reason::AccessRefused,
    Reason::NamespaceMismatch,
    Reason::NotServing,
    Reason::NotLeader,
    Reason::MemberReadOnly,
    Reason::OutsideRetention,
    Reason::HistoryUncovered,
    Reason::InvalidWriteConcern,
    Reason::ReadNotReady,
    Reason::DuplicateKey,
    Reason::UniquenessUnresolved,
    Reason::KeyImmutable,
    Reason::ConstraintViolation,
    Reason::RetentionLost,
    Reason::ConsumerTerminated,
    Reason::ChangeFeedUnsupported,
    Reason::InvalidField,
    Reason::CatalogObjectExists,
    Reason::CatalogObjectNotFound,
    Reason::CatalogChangeRefused,
    Reason::CatalogObjectDiffers,
    Reason::CatalogRevisionMismatch,
    Reason::ExceedsMemoryBudget,
    Reason::QueryDeadlineExceeded,
    Reason::QueryCancelled,
    Reason::IndexUnresolved,
    Reason::TextIndexNotReady,
    Reason::IndexEntryRefused,
    Reason::OperationSettled,
    Reason::ForeignOperation,
    Reason::MemberUnreachable,
    Reason::RoutedOutcomeUnknown,
    Reason::WriteOutcomeUnknown,
    Reason::BlobNotReplicated,
];

/// A reason's place in [`EVERY_REASON`]. Exhaustive, so a reason added to
/// the server does not compile until it is given a place there.
const fn ordinal(reason: Reason) -> usize {
    match reason {
        Reason::QuerySyntax => 0,
        Reason::QuerySemantics => 1,
        Reason::UnknownFunction => 2,
        Reason::UnknownProcedure => 3,
        Reason::ProcedureCall => 4,
        Reason::DivideByZero => 5,
        Reason::LongOverflow => 6,
        Reason::VectorDomain => 7,
        Reason::VectorRefused => 8,
        Reason::UnknownTransaction => 9,
        Reason::TransactionIdInUse => 10,
        Reason::TransactionAborted => 11,
        Reason::TransactionBusy => 12,
        Reason::OperationRequired => 13,
        Reason::OperationDiffers => 14,
        Reason::TransactionCommittedOnTimeout => 15,
        Reason::TransactionOutcomeUnknown => 16,
        Reason::TransactionConflict => 17,
        Reason::InvariantRefused => 18,
        Reason::RevisionMismatch => 19,
        Reason::RevisionUnavailable => 20,
        Reason::TransactionTooLarge => 21,
        Reason::CapacityExhausted => 22,
        Reason::StorageFull => 23,
        Reason::SchemaViolation => 24,
        Reason::DuplicateMember => 25,
        Reason::PathNotTraversable => 26,
        Reason::PathTypeMismatch => 27,
        Reason::WriteBackpressure => 28,
        Reason::MemberBusy => 29,
        Reason::NamespaceRequired => 30,
        Reason::UnknownNamespace => 31,
        Reason::NamespaceExists => 32,
        Reason::NamespaceRefused => 33,
        Reason::NamespaceInUse => 34,
        Reason::AccessRefused => 35,
        Reason::NamespaceMismatch => 36,
        Reason::NotServing => 37,
        Reason::NotLeader => 38,
        Reason::MemberReadOnly => 39,
        Reason::OutsideRetention => 40,
        Reason::HistoryUncovered => 41,
        Reason::InvalidWriteConcern => 42,
        Reason::ReadNotReady => 43,
        Reason::DuplicateKey => 44,
        Reason::UniquenessUnresolved => 45,
        Reason::KeyImmutable => 46,
        Reason::ConstraintViolation => 47,
        Reason::RetentionLost => 48,
        Reason::ConsumerTerminated => 49,
        Reason::ChangeFeedUnsupported => 50,
        Reason::InvalidField => 51,
        Reason::CatalogObjectExists => 52,
        Reason::CatalogObjectNotFound => 53,
        Reason::CatalogChangeRefused => 54,
        Reason::CatalogObjectDiffers => 55,
        Reason::CatalogRevisionMismatch => 56,
        Reason::ExceedsMemoryBudget => 57,
        Reason::QueryDeadlineExceeded => 58,
        Reason::QueryCancelled => 59,
        Reason::IndexUnresolved => 60,
        Reason::TextIndexNotReady => 61,
        Reason::IndexEntryRefused => 62,
        Reason::OperationSettled => 63,
        Reason::ForeignOperation => 64,
        Reason::MemberUnreachable => 65,
        Reason::RoutedOutcomeUnknown => 66,
        Reason::WriteOutcomeUnknown => 67,
        Reason::BlobNotReplicated => 68,
    }
}

/// Every reason the server names reaches the official client typed, never
/// as the client's catch-all for a reason it does not know, so a caller
/// branches on a variant instead of matching the string. Before, the client
/// named a part of them: a creation of a namespace that exists, among
/// others, came back as an unnamed string.
#[test]
fn every_reason_reaches_the_client_typed() {
    for (place, reason) in EVERY_REASON.iter().enumerate() {
        assert_eq!(ordinal(*reason), place, "{reason:?} out of place");
        let typed = coordinode_client::Reason::from_wire(reason.as_str());
        assert!(
            !matches!(typed, coordinode_client::Reason::Other(_)),
            "{} reaches the client untyped",
            reason.as_str()
        );
    }
}

#[test]
fn the_reason_survives_the_round_trip_a_client_makes() {
    // What a client actually does: take the status, ask for the details, read
    // the reason and the domain. If this breaks, every caller branching on a
    // reason silently falls back to guessing from the message.
    let status = status_with_reason(
        Code::InvalidArgument,
        "Unknown function 'lenght'",
        Reason::UnknownFunction,
        [("function", "lenght".to_string())],
    );

    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "Unknown function 'lenght'");

    let details = status.get_error_details();
    let info = details
        .error_info()
        .expect("the status must carry ErrorInfo");
    assert_eq!(info.reason, "UNKNOWN_FUNCTION");
    assert_eq!(info.domain, ERROR_DOMAIN);
    assert_eq!(
        info.metadata.get("function").map(String::as_str),
        Some("lenght")
    );
}

#[test]
fn a_retryable_reason_says_so_and_the_rest_do_not() {
    // The retry advice is the server's, published so a client does not have to
    // keep its own copy of which of our failures are worth repeating.
    let conflict = status_with_reason(
        Code::Aborted,
        "conflict",
        Reason::TransactionConflict,
        [("transaction", "01ab".to_string())],
    );
    assert!(
        conflict.get_error_details().retry_info().is_some(),
        "a conflict is resolved by re-running the transaction"
    );

    let syntax = status_with_reason(Code::InvalidArgument, "bad", Reason::QuerySyntax, []);
    assert!(
        syntax.get_error_details().retry_info().is_none(),
        "a syntax error fails identically every time"
    );

    // Backpressure is retryable too, but with a NON-zero delay: an immediate
    // retry bounces off the same shedding verdict, so the advice is a floor
    // for the client's backoff (a conflict advises zero, retry-now).
    let shed = status_with_reason(
        Code::ResourceExhausted,
        "shedding",
        Reason::WriteBackpressure,
        [],
    );
    let details = shed.get_error_details();
    let retry = details.retry_info().expect("backpressure is retryable");
    assert!(
        retry.retry_delay.unwrap_or_default() > std::time::Duration::ZERO,
        "backpressure must advise waiting, not retry-now"
    );
}

#[test]
fn every_reason_has_a_distinct_wire_string() {
    // A duplicate would make two situations indistinguishable to a client
    // while looking perfectly fine in the source.
    let all = [
        Reason::QuerySyntax,
        Reason::QuerySemantics,
        Reason::UnknownFunction,
        Reason::UnknownProcedure,
        Reason::ProcedureCall,
        Reason::DivideByZero,
        Reason::LongOverflow,
        Reason::VectorDomain,
        Reason::VectorRefused,
        Reason::UnknownTransaction,
        Reason::TransactionAborted,
        Reason::TransactionBusy,
        Reason::OperationRequired,
        Reason::OperationDiffers,
        Reason::TransactionCommittedOnTimeout,
        Reason::TransactionOutcomeUnknown,
        Reason::MemberUnreachable,
        Reason::RoutedOutcomeUnknown,
        Reason::WriteOutcomeUnknown,
        Reason::TransactionConflict,
        Reason::InvariantRefused,
        Reason::RevisionMismatch,
        Reason::TransactionTooLarge,
        Reason::CapacityExhausted,
        Reason::SchemaViolation,
        Reason::DuplicateMember,
        Reason::PathNotTraversable,
        Reason::PathTypeMismatch,
        Reason::WriteBackpressure,
        Reason::NotLeader,
        Reason::OutsideRetention,
        Reason::HistoryUncovered,
        Reason::InvalidWriteConcern,
        Reason::ReadNotReady,
        Reason::TextIndexNotReady,
        Reason::IndexEntryRefused,
        Reason::DuplicateKey,
        Reason::KeyImmutable,
        Reason::ConstraintViolation,
        Reason::RetentionLost,
        Reason::ConsumerTerminated,
        Reason::ChangeFeedUnsupported,
    ];
    let mut seen = std::collections::BTreeSet::new();
    for reason in all {
        assert!(
            seen.insert(reason.as_str()),
            "duplicate reason string: {}",
            reason.as_str()
        );
        assert!(
            reason
                .as_str()
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_'),
            "{} is not SCREAMING_SNAKE_CASE",
            reason.as_str()
        );
    }
}

/// A write that reached the wrong node must tell the caller where the right
/// one is, and that a retry is worth making.
///
/// Without the id in the metadata a client can only guess which node to try
/// next, and without the retry advice it cannot tell this apart from a
/// failure that will repeat forever. Both live in the structured details, not
/// in the message, so a client never has to parse prose.
#[test]
fn a_leader_change_carries_the_leader_and_says_retry_now() {
    let redirect = status_with_reason(
        Code::FailedPrecondition,
        "not the leader; leader is node 3",
        Reason::NotLeader,
        [("leader_id", "3".to_string())],
    );
    let details = redirect.get_error_details();
    let info = details.error_info().expect("carries ErrorInfo");
    assert_eq!(info.reason, "NOT_LEADER");
    assert_eq!(
        info.metadata.get("leader_id").map(String::as_str),
        Some("3"),
        "the caller cannot redirect without the leader's id"
    );
    let retry = details.retry_info().expect("a leader change is retryable");
    assert_eq!(
        retry.retry_delay.unwrap_or_default(),
        std::time::Duration::ZERO,
        "waiting does not help; the write has to go to another node"
    );

    // An election in flight leaves no leader to name. The failure is still
    // retryable, and the absent id is what tells the client to poll rather
    // than redirect.
    let electing = status_with_reason(
        Code::FailedPrecondition,
        "not the leader; no leader known yet",
        Reason::NotLeader,
        [],
    );
    let details = electing.get_error_details();
    assert!(
        !details
            .error_info()
            .expect("carries ErrorInfo")
            .metadata
            .contains_key("leader_id"),
        "no leader is known, so none must be claimed"
    );
    assert!(
        details.retry_info().is_some(),
        "an election settles; the write is still worth retrying"
    );
}
