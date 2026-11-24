use super::*;

use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole, PrincipalId};
use coordinode_core::graph::types::VectorMetric;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::schema::computed::{ComputedSpec, DecayFormula, TtlScope};
use coordinode_core::schema::definition::{MAX_ARRAY_NESTING, PropertyType};

fn txid() -> TransactionId {
    TransactionId::from_raw([0x2a; 16])
}

fn alice() -> PrincipalId {
    PrincipalId::new("alice", "https://issuer.example").expect("a valid principal")
}

/// An access refusal on the wire whose principal or right this member cannot
/// take is unreadable, never a refusal of another principal or right: a
/// caller decides on both.
#[test]
fn an_access_refusal_this_member_cannot_take_is_unreadable() {
    use wire::access_refused::Missing;
    let refusal = |subject: &str, missing: Option<Missing>| {
        wire::RoutedError {
            kind: Some(Kind::AccessRefused(wire::AccessRefused {
                subject: subject.into(),
                trust_scope: "https://issuer.example".into(),
                missing,
            })),
        }
        .encode_to_vec()
    };
    let on = |role: i32| {
        Some(Missing::Namespace(wire::NamespaceRight {
            namespace_id: 1,
            role,
        }))
    };
    // A role this member does not know, and the unspecified role.
    assert!(decode(&refusal("alice", on(99))).is_err());
    assert!(decode(&refusal("alice", on(0))).is_err());
    // No right named.
    assert!(decode(&refusal("alice", None)).is_err());
    // A principal no member admits: an empty subject, an overlong one.
    let create = Some(Missing::CreateNamespace(wire::Empty {}));
    assert!(decode(&refusal("", create.clone())).is_err());
    let overlong = "a".repeat(coordinode_core::access::MAX_PRINCIPAL_PART_BYTES + 1);
    assert!(decode(&refusal(&overlong, create)).is_err());
    // An issuer of another length than 16 bytes.
    assert!(decode(&refusal("alice", Some(Missing::Issuer(vec![1; 15])))).is_err());
}

/// One error of every variant an executing member can answer with, each with
/// its fields set to values a mix-up would show.
fn every_variant() -> Vec<DatabaseError> {
    use DatabaseError as E;
    vec![
        E::Parse(ParseError::Syntax {
            message: "expected RETURN".into(),
            span: ErrorSpan {
                start: 3,
                end: 9,
                line: 2,
                col: 4,
            },
        }),
        E::Parse(ParseError::Invalid("no pattern".into())),
        E::Plan("query must contain at least one clause".into()),
        E::Semantic("variable `x` not defined".into()),
        E::SessionSetting {
            setting: "vector_consistency".into(),
            reason: "unknown mode".into(),
        },
        E::Arithmetic(EvalError::DivideByZero),
        E::Arithmetic(EvalError::LongOverflow),
        E::Arithmetic(EvalError::UnknownFunction("lenght".into())),
        E::VectorDomain(VectorDomainError::DimensionMismatch {
            left: 3,
            right: 768,
        }),
        E::VectorDomain(VectorDomainError::Empty),
        E::VectorDomain(VectorDomainError::NonFinite { index: 41 }),
        E::VectorDomain(VectorDomainError::ZeroVectorCosine),
        E::VectorRefused {
            label: "Doc".into(),
            property: "embedding".into(),
            element_id: "n:7".into(),
            error: VectorDomainError::NonFinite { index: 2 },
        },
        E::Procedure(ProcedureError::Unknown {
            procedure: "db.nosuch".into(),
        }),
        E::Procedure(ProcedureError::TooManyArguments {
            procedure: "db.p".into(),
            declared: 2,
            given: 5,
        }),
        E::Procedure(ProcedureError::MissingArgument {
            procedure: "db.p".into(),
            argument: "limit".into(),
        }),
        E::Procedure(ProcedureError::ArgumentType {
            procedure: "db.p".into(),
            argument: "limit".into(),
            expected: "INTEGER".into(),
            found: "STRING".into(),
        }),
        E::Procedure(ProcedureError::InvalidArgument {
            procedure: "db.p".into(),
            argument: "limit".into(),
            reason: "negative".into(),
        }),
        E::Procedure(ProcedureError::UnknownOutput {
            procedure: "db.p".into(),
            column: "nope".into(),
        }),
        E::Procedure(ProcedureError::YieldRequired {
            procedure: "db.p".into(),
        }),
        E::Procedure(ProcedureError::OutputShape {
            procedure: "db.p".into(),
            declared: 3,
            found: 1,
        }),
        E::Procedure(ProcedureError::DuplicateName {
            procedure: "db.p".into(),
        }),
        E::Unsupported("MERGE on a table".into()),
        E::Budget(BudgetStop::Memory {
            requested: 4096,
            used: 1_000_000,
            limit: 1 << 20,
        }),
        E::Budget(BudgetStop::Deadline),
        E::Budget(BudgetStop::Cancelled),
        E::IndexUnresolved {
            label: "U".into(),
            property: "email".into(),
            operator: "Aggregate".into(),
        },
        E::TextIndexNotReady {
            label: "Article".into(),
            property: "body".into(),
            reason: "the text index reader has not caught up with its last commit".into(),
        },
        E::CascadeOverflow {
            current: 9,
            limit: 8,
            chain: vec!["a".into(), "b".into()],
        },
        E::CascadeFanoutOverflow {
            trigger: "t".into(),
            count: 70,
            limit: 64,
        },
        E::SchemaViolation("undeclared property `x`".into()),
        E::DuplicateMember {
            property: "body".into(),
            path: "ops".into(),
        },
        E::PathNotTraversable {
            path: "body.ops.0.node.deep".into(),
        },
        E::PathTypeMismatch {
            path: "body.qty".into(),
        },
        E::DuplicateKey {
            table: "Account".into(),
            key: "7".into(),
            element_id: "0000000000007".into(),
        },
        E::UniqueViolation {
            index: "user_email".into(),
            property: "email".into(),
            value: "\"a@b\"".into(),
            element_id: "0000000000003".into(),
        },
        E::UniquenessUnresolved {
            index: "user_email".into(),
            limit: 100_000,
        },
        E::ConstraintViolation {
            constraint: "item_qty".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::Int)),
            label: "Item".into(),
            property: "qty".into(),
            element_id: "0000000000007".into(),
        },
        E::ConstraintViolation {
            constraint: "item_grid".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::in_arrays(
                PropertyType::Vector {
                    dimensions: 384,
                    metric: VectorMetric::L1,
                },
                MAX_ARRAY_NESTING,
            ))),
            label: "Item".into(),
            property: "grid".into(),
            element_id: "0000000000008".into(),
        },
        E::ConstraintViolation {
            constraint: "item_sku".into(),
            kind: Box::new(ConstraintKind::NodeKey),
            label: "Item".into(),
            property: "sku".into(),
            element_id: "0000000000009".into(),
        },
        E::ConstraintViolation {
            constraint: "item_ttl".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::Computed(
                ComputedSpec::Ttl {
                    duration_secs: 86_400,
                    anchor_field: "created".into(),
                    scope: TtlScope::Subtree,
                    target_field: Some("meta".into()),
                },
            ))),
            label: "Item".into(),
            property: "expires".into(),
            element_id: "000000000000a".into(),
        },
        E::ConstraintViolation {
            constraint: "item_score".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::Computed(
                ComputedSpec::Decay {
                    formula: DecayFormula::PowerLaw {
                        tau: 0.25,
                        alpha: 1.5,
                    },
                    initial: 10.0,
                    target: 1.0,
                    duration_secs: 3_600,
                    anchor_field: "seen".into(),
                },
            ))),
            label: "Item".into(),
            property: "score".into(),
            element_id: "000000000000b".into(),
        },
        E::ConstraintViolation {
            constraint: "item_boost".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::Computed(
                ComputedSpec::VectorDecay {
                    formula: DecayFormula::Exponential { lambda: 0.7 },
                    duration_secs: 60,
                    anchor_field: "seen".into(),
                },
            ))),
            label: "Item".into(),
            property: "boost".into(),
            element_id: "000000000000c".into(),
        },
        E::KeyImmutable {
            table: "Account".into(),
            column: "id".into(),
        },
        E::CatalogObjectExists {
            object: CatalogObject::Label,
            name: "User".into(),
        },
        E::CatalogObjectDiffers {
            object: CatalogObject::Index,
            name: "i".into(),
            revision: 4,
        },
        E::CatalogRevisionMismatch {
            object: CatalogObject::Constraint,
            name: "c".into(),
            expected: 2,
            current: None,
        },
        E::CatalogObjectMissing {
            object: CatalogObject::Trigger,
            name: "t".into(),
        },
        E::CatalogObjectMissing {
            object: CatalogObject::EdgeType,
            name: "KNOWS".into(),
        },
        E::CatalogRefused("still validating".into()),
        E::UnknownTransaction(txid()),
        E::TransactionIdInUse(txid()),
        E::TransactionBusy(txid()),
        E::OperationRequired(txid()),
        E::OperationDiffers(txid()),
        E::TransactionCommittedOnTimeout(txid()),
        E::TransactionOutcomeUnknown(txid()),
        E::WriteOutcomeUnknown {
            cause: UnknownOutcome::LeadershipLost { term: 7 },
            transaction: None,
        },
        E::WriteOutcomeUnknown {
            cause: UnknownOutcome::NotSeenCommitted { retries: 3 },
            transaction: Some(txid()),
        },
        E::WriteOutcomeUnknown {
            cause: UnknownOutcome::WriteConcernTimeout { timeout_ms: 250 },
            transaction: None,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::StatementFailed,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::IdleExpired,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::IdleCommitted,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::IdleCommitRefused,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::IdleCommitUnknown,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::RolledBack,
        },
        E::TransactionAborted {
            id: txid(),
            end: TransactionEnd::StreamLost,
        },
        E::TransactionConflict {
            transaction: Some(txid()),
            message: "key k".into(),
        },
        E::TransactionConflict {
            transaction: None,
            message: "key k".into(),
        },
        E::InvariantRefused {
            transaction: Some(txid()),
            reason: "acyclic".into(),
        },
        E::InvariantRefused {
            transaction: None,
            reason: "acyclic".into(),
        },
        E::RevisionMismatch {
            transaction: Some(txid()),
            expected: Some(4),
            current: None,
        },
        E::RevisionMismatch {
            transaction: None,
            expected: None,
            current: Some(5),
        },
        E::RevisionUnavailable { partition: "node" },
        E::RevisionUnavailable {
            partition: "schema",
        },
        E::TransactionTooLarge {
            id: txid(),
            buffered: 300,
            limit: 200,
        },
        E::WriteBackpressure,
        E::MemberBusy,
        E::NotServing,
        E::UnknownNamespace("tenant".into()),
        E::NamespaceRequired,
        E::NamespaceExists("tenant".into()),
        E::NamespaceRefused {
            name: "".into(),
            reason: "a namespace has a name".into(),
        },
        E::NamespaceInUse("tenant".into()),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::Namespace {
                namespace: NamespaceId::from_raw(41),
                role: NamespaceRole::Writer,
            },
        }),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::Namespace {
                namespace: NamespaceId::from_raw(7),
                role: NamespaceRole::Admin,
            },
        }),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::Namespace {
                namespace: NamespaceId::from_raw(9),
                role: NamespaceRole::Reader,
            },
        }),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::CreateNamespace,
        }),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::DeploymentAdmin,
        }),
        E::AccessRefused(AccessRefusal {
            principal: alice(),
            missing: MissingRight::Issuer(IssuerId([0x5a; 16])),
        }),
        E::NamespaceMismatch {
            principal: "tenant-a".into(),
            session: "tenant-b".into(),
        },
        E::CapacityExhausted {
            endpoint_id: "hot".into(),
            used_bytes: 10,
            hard_limit_bytes: 8,
        },
        E::StorageFull {
            path: "/data".into(),
            available_bytes: 1,
            min_free_bytes: 2,
        },
        E::NotLeader { leader_id: Some(2) },
        E::NotLeader { leader_id: None },
        E::Mismatched(Mismatch {
            own: VersionPair {
                engine: 3,
                host_epoch: 1,
            },
            group: VersionPair {
                engine: 4,
                host_epoch: 0,
            },
            behind: true,
            leader: Some((2, "10.0.0.2:7080".into())),
            as_of: 88,
        }),
        E::Mismatched(Mismatch {
            own: VersionPair {
                engine: 4,
                host_epoch: 0,
            },
            group: VersionPair {
                engine: 3,
                host_epoch: 0,
            },
            behind: false,
            leader: None,
            as_of: 0,
        }),
        E::SettingsRefused("readConcern.at_timestamp is only valid with level=SNAPSHOT".into()),
        E::ReadFence {
            kind: ReadFenceFailure::Role,
            message: "not the leader".into(),
        },
        E::ReadFence {
            kind: ReadFenceFailure::Stale,
            message: "behind".into(),
        },
        E::ReadFence {
            kind: ReadFenceFailure::Timeout,
            message: "timed out".into(),
        },
        E::OutsideRetention {
            requested: 5,
            oldest_readable: 99,
        },
        E::HistoryUncovered {
            what: "nodes carrying :Plain at 5".into(),
        },
        E::ReadNotReady {
            requested: 50,
            ready_through: Some(40),
        },
        E::ReadNotReady {
            requested: 50,
            ready_through: None,
        },
        E::OperationSettled {
            op: OperationId {
                issuer: IssuerId([5; 16]),
                incarnation: 2,
                sequence: 9,
            },
            outcome: OperationOutcome::Committed {
                attempt: 3,
                commit_ts: 70,
            },
            intent_differs: true,
        },
        E::OperationSettled {
            op: OperationId {
                issuer: IssuerId([6; 16]),
                incarnation: 1,
                sequence: 1,
            },
            outcome: OperationOutcome::Aborted,
            intent_differs: false,
        },
        E::ForeignOperation {
            descriptor: DeploymentId([9; 16]),
        },
        E::Other("the build of index 'i' was cancelled".into()),
    ]
}

/// Every variant an executing member answers with reaches the ingress as the
/// same variant with the same fields.
#[test]
fn every_variant_round_trips_with_its_fields() {
    for err in every_variant() {
        let sent = format!("{err:?}");
        let rendered = err.to_string();
        let bytes = encode(err);
        assert!(bytes.len() <= MAX_ROUTED_ERROR);
        let back = decode(&bytes).unwrap_or_else(|e| panic!("{sent}: {e}"));
        assert_eq!(format!("{back:?}"), sent);
        assert_eq!(back.to_string(), rendered);
    }
}

/// A vector domain error raised by a function's evaluation crosses as the
/// vector domain error it is, the one variant a caller branches on for it.
#[test]
fn a_vector_function_domain_error_crosses_as_a_vector_domain_error() {
    let domain = VectorDomainError::ZeroVectorCosine;
    let back = decode(&encode(DatabaseError::Arithmetic(EvalError::VectorDomain(
        domain,
    ))))
    .expect("decoded");
    assert!(
        matches!(back, DatabaseError::VectorDomain(e) if e == domain),
        "{back:?}"
    );
}

/// An unclassified storage failure crosses with its message; its cause stays
/// with the member that raised it.
#[test]
fn a_storage_failure_crosses_without_its_cause() {
    let err = DatabaseError::from(coordinode_storage::error::StorageError::Io("disk".into()));
    let rendered = err.to_string();
    let back = decode(&encode(err)).expect("decoded");
    assert!(back.storage_cause().is_none());
    assert!(matches!(back, DatabaseError::Storage(_)));
    assert_eq!(back.to_string(), rendered);
}

/// Free text past the bound is cut; the fields a caller decides on cross
/// whole, and the error stays within its bound.
#[test]
fn long_text_is_cut_and_fields_are_kept() {
    let err = DatabaseError::TransactionConflict {
        transaction: Some(txid()),
        message: "é".repeat(MAX_ROUTED_ERROR),
    };
    let bytes = encode(err);
    assert!(bytes.len() <= MAX_ROUTED_ERROR);
    match decode(&bytes).expect("decoded") {
        DatabaseError::TransactionConflict {
            transaction,
            message,
        } => {
            assert_eq!(transaction, Some(txid()));
            assert!(message.len() <= TEXT_LIMIT, "{}", message.len());
            assert!(message.chars().all(|c| c == 'é'), "cut at a character");
        }
        other => panic!("{other:?}"),
    }
}

/// A value a caller acts on (the duplicate key, the held unique value) is
/// structured data, not display text: past the free-text bound it still
/// crosses whole, never cut into another value.
#[test]
fn a_semantic_value_past_the_text_bound_crosses_whole() {
    let key = "k".repeat(TEXT_LIMIT * 4);
    let value = "v".repeat(TEXT_LIMIT * 4);
    let errors = [
        DatabaseError::DuplicateKey {
            table: "Account".into(),
            key: key.clone(),
            element_id: "0000000000007".into(),
        },
        DatabaseError::UniqueViolation {
            index: "user_email".into(),
            property: "email".into(),
            value: value.clone(),
            element_id: "0000000000003".into(),
        },
    ];
    for err in errors {
        let name = variant_name(&err);
        let sent = format!("{err:?}");
        let bytes = encode(err);
        assert!(bytes.len() <= MAX_ROUTED_ERROR);
        let back = format!("{:?}", decode(&bytes).expect("decoded"));
        assert!(
            back == sent,
            "{name}: sent {} bytes of Debug, got {}",
            sent.len(),
            back.len()
        );
    }
}

/// An error whose fields a caller acts on do not fit the bound is not
/// delivered as some other error: the ingress cannot read it, which is a lost
/// answer, never a refusal with the fields missing.
#[test]
fn an_error_whose_fields_do_not_fit_is_not_delivered_as_another() {
    let errors = [
        DatabaseError::DuplicateKey {
            table: "Account".into(),
            key: "k".repeat(MAX_ROUTED_ERROR),
            element_id: "0000000000007".into(),
        },
        DatabaseError::CascadeOverflow {
            current: 1,
            limit: 1,
            chain: vec!["t".repeat(1 << 10); 128],
        },
        // A computed type's field names are carried whole and count toward
        // the bound like every other field.
        DatabaseError::ConstraintViolation {
            constraint: "c".into(),
            kind: Box::new(ConstraintKind::Type(PropertyType::Computed(
                ComputedSpec::Ttl {
                    duration_secs: 1,
                    anchor_field: "a".repeat(MAX_ROUTED_ERROR),
                    scope: TtlScope::Field,
                    target_field: None,
                },
            ))),
            label: "L".into(),
            property: "p".into(),
            element_id: "0000000000001".into(),
        },
    ];
    for err in errors {
        let name = variant_name(&err);
        let bytes = encode(err);
        assert!(bytes.len() <= MAX_ROUTED_ERROR);
        let unreadable = decode(&bytes).expect_err("not delivered");
        assert!(unreadable.contains(name), "{name}: {unreadable}");
    }
}

/// Exactly at the bound an error crosses; one byte of a field past it, it is
/// not delivered.
#[test]
fn the_bound_holds_at_its_edge() {
    let fits = |len: usize| {
        let err = DatabaseError::DuplicateKey {
            table: String::new(),
            key: "k".repeat(len),
            element_id: String::new(),
        };
        decode(&encode(err)).is_ok()
    };
    let mut low = 0;
    let mut high = MAX_ROUTED_ERROR;
    while low + 1 < high {
        let mid = (low + high) / 2;
        if fits(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    assert!(fits(low) && !fits(low + 1), "edge at {low}");
    let at_edge = DatabaseError::DuplicateKey {
        table: String::new(),
        key: "k".repeat(low),
        element_id: String::new(),
    };
    assert_eq!(
        encode(at_edge).len(),
        MAX_ROUTED_ERROR,
        "the whole bound is usable"
    );
}

/// Bytes past the bound are refused before they are decoded.
#[test]
fn bytes_past_the_bound_are_refused_unread() {
    let err = decode(&vec![0; MAX_ROUTED_ERROR + 1]).expect_err("refused");
    assert!(err.contains("bound"), "{err}");
}

/// A case, a value or a field this member does not know is unreadable, never
/// read as some refusal.
#[test]
fn what_this_member_does_not_know_is_unreadable() {
    let unknown_case = wire::RoutedError { kind: None }.encode_to_vec();
    assert!(decode(&unknown_case).is_err());

    let unknown_end = wire::RoutedError {
        kind: Some(Kind::TransactionAborted(wire::TransactionAborted {
            transaction_id: txid().to_bytes().to_vec(),
            end: 99,
        })),
    }
    .encode_to_vec();
    assert!(decode(&unknown_end).is_err());

    let short_id = wire::RoutedError {
        kind: Some(Kind::UnknownTransaction(wire::TransactionRef {
            transaction_id: vec![1; 3],
        })),
    }
    .encode_to_vec();
    assert!(decode(&short_id).is_err());

    let violation = |kind: Option<wire::RoutedConstraintKind>| {
        wire::RoutedError {
            kind: Some(Kind::ConstraintViolation(wire::ConstraintViolation {
                kind,
                ..wire::ConstraintViolation::default()
            })),
        }
        .encode_to_vec()
    };
    let of_type = |t: wire::RoutedPropertyType| {
        Some(wire::RoutedConstraintKind {
            kind: Some(wire::routed_constraint_kind::Kind::Type(t)),
        })
    };
    // No kind, an empty kind, a type with no base, an unspecified scalar.
    assert!(decode(&violation(None)).is_err());
    assert!(decode(&violation(Some(wire::RoutedConstraintKind { kind: None }))).is_err());
    assert!(decode(&violation(of_type(wire::RoutedPropertyType::default()))).is_err());
    assert!(
        decode(&violation(of_type(wire::RoutedPropertyType {
            array_depth: 0,
            base: Some(wire::routed_property_type::Base::Scalar(0)),
        })))
        .is_err()
    );

    assert!(decode(&[0xff, 0xff, 0xff]).is_err());
}

/// A type nested past the engine's bound is not delivered: it never reaches
/// the wire as some other refusal.
#[test]
fn a_type_nested_past_the_bound_is_not_delivered() {
    let err = DatabaseError::ConstraintViolation {
        constraint: "deep".into(),
        kind: Box::new(ConstraintKind::Type(PropertyType::in_arrays(
            PropertyType::Int,
            MAX_ARRAY_NESTING + 1,
        ))),
        label: "L".into(),
        property: "p".into(),
        element_id: "0000000000001".into(),
    };
    let unreadable = decode(&encode(err)).expect_err("not delivered");
    assert!(unreadable.contains("ConstraintViolation"), "{unreadable}");
}

/// A received nesting past the bound is refused by its count, before any
/// type is built: a four-billion-deep claim costs nothing to refuse.
#[test]
fn a_received_nesting_past_the_bound_is_unreadable() {
    for depth in [MAX_ARRAY_NESTING as u32 + 1, u32::MAX] {
        let bytes = wire::RoutedError {
            kind: Some(Kind::ConstraintViolation(wire::ConstraintViolation {
                kind: Some(wire::RoutedConstraintKind {
                    kind: Some(wire::routed_constraint_kind::Kind::Type(
                        wire::RoutedPropertyType {
                            array_depth: depth,
                            base: Some(wire::routed_property_type::Base::Scalar(
                                wire::RoutedScalarType::Int as i32,
                            )),
                        },
                    )),
                }),
                ..wire::ConstraintViolation::default()
            })),
        }
        .encode_to_vec();
        let unreadable = decode(&bytes).expect_err("refused by its count");
        assert!(unreadable.contains("nest"), "{depth}: {unreadable}");
    }
}
