use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use tonic::{Request, Response, Status};

use coordinode_core::graph::edge::discriminated_edgeprop_key_len;
use coordinode_core::graph::types::{PathRel, PathValue, Value, VectorConsistencyMode};
use coordinode_core::txn::read_concern::ReadConcernLevel as ExecutorReadConcernLevel;
use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};
use coordinode_embed::db::AdmittedRun;
use coordinode_embed::{Database, DatabaseError};
use coordinode_query::advisor::source::{self, SourceContext, grpc_keys};
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::read_fence::ReadPreference;

use coordinode_core::txn::command::TransactionId;
use coordinode_embed::replication::routing::{RoutedAnswer, RoutedStatement};

use super::statement::{
    Admission, Admitted, HOPS_HEADER, ReadForward, Requested, StatementExecutor, Submitted,
    leader_hint, mismatch_metadata,
};
use crate::config::StatementDefaults;
use crate::proto::{common, query, replication};
use coordinode_embed::replication::executor::routed_settings;

/// Extract source location context from gRPC request metadata.
///
/// Returns `None` if no source metadata is present (debug mode not enabled).
fn extract_source_context<T>(request: &Request<T>) -> Option<SourceContext> {
    let metadata = request.metadata();
    let get = |key: &str| -> Option<String> {
        metadata
            .get(key)
            .and_then(|v| v.to_str().ok())
            .map(String::from)
    };
    source::extract_from_map(
        &get,
        grpc_keys::FILE,
        grpc_keys::LINE,
        grpc_keys::FUNCTION,
        grpc_keys::APP,
        grpc_keys::VERSION,
    )
}

/// Convert a coordinode Value to a proto PropertyValue.
pub(crate) fn value_to_proto_pub(value: &Value) -> common::PropertyValue {
    value_to_proto(value)
}

fn value_to_proto(value: &Value) -> common::PropertyValue {
    let v = match value {
        Value::Null => None,
        Value::Bool(b) => Some(common::property_value::Value::BoolValue(*b)),
        Value::Int(i) => Some(common::property_value::Value::IntValue(*i)),
        Value::Float(f) => Some(common::property_value::Value::FloatValue(*f)),
        Value::String(s) => Some(common::property_value::Value::StringValue(s.clone())),
        Value::Timestamp(ts) => Some(common::property_value::Value::TimestampValue(
            common::Timestamp { unix_micros: *ts },
        )),
        Value::Vector(v) => Some(common::property_value::Value::VectorValue(common::Vector {
            values: v.clone(),
        })),
        Value::Blob(b) | Value::Binary(b) => {
            Some(common::property_value::Value::BytesValue(b.clone()))
        }
        Value::Array(arr) => {
            let items = arr.iter().map(value_to_proto).collect();
            Some(common::property_value::Value::ListValue(
                common::PropertyList { values: items },
            ))
        }
        Value::Map(map) => {
            let entries = map
                .iter()
                .map(|(k, v)| (k.clone(), value_to_proto(v)))
                .collect();
            Some(common::property_value::Value::MapValue(
                common::PropertyMap { entries },
            ))
        }
        Value::Geo(_) => Some(common::property_value::Value::StringValue(format!(
            "{value:?}"
        ))),
        // The encoding the store keeps, so a client sending it back writes
        // the same document.
        Value::Document(v) => Some(common::property_value::Value::DocumentValue(
            encode_document(v),
        )),
        Value::MultiVector(rows) => Some(common::property_value::Value::MultiVectorValue(
            common::MultiVector {
                rows: rows
                    .iter()
                    .map(|row| common::Vector {
                        values: row.clone(),
                    })
                    .collect(),
            },
        )),
        Value::Path(p) => Some(common::property_value::Value::PathValue(common::Path {
            nodes: p.nodes.clone(),
            rels: p
                .rels
                .iter()
                .map(|r| common::PathRel {
                    edge_type: r.edge_type.clone(),
                    source: r.source,
                    target: r.target,
                    discriminator: r.discriminator.as_ref().map(value_to_proto),
                })
                .collect(),
        })),
    };
    common::PropertyValue { value: v }
}

/// Convert a proto PropertyValue a request carries to a coordinode Value.
///
/// # Errors
///
/// What is wrong with a document whose bytes are not exactly one MessagePack
/// value, or with a path naming a relationship by a value that identifies
/// none. The caller names the field it came from in the `INVALID_FIELD` it
/// answers, building that name only then.
pub(crate) fn proto_to_value(pv: &common::PropertyValue) -> Result<Value, String> {
    Ok(match &pv.value {
        None => Value::Null,
        Some(v) => match v {
            common::property_value::Value::BoolValue(b) => Value::Bool(*b),
            common::property_value::Value::IntValue(i) => Value::Int(*i),
            common::property_value::Value::FloatValue(f) => Value::Float(*f),
            common::property_value::Value::StringValue(s) => Value::String(s.clone()),
            // Opaque whatever the bytes are: only `document_value` is a
            // document.
            common::property_value::Value::BytesValue(b) => Value::Binary(b.clone()),
            common::property_value::Value::DocumentValue(b) => Value::Document(decode_document(b)?),
            common::property_value::Value::VectorValue(v) => Value::Vector(v.values.clone()),
            common::property_value::Value::ListValue(list) => Value::Array(
                list.values
                    .iter()
                    .map(proto_to_value)
                    .collect::<Result<_, _>>()?,
            ),
            common::property_value::Value::MapValue(map) => Value::Map(
                map.entries
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), proto_to_value(v)?)))
                    .collect::<Result<_, String>>()?,
            ),
            common::property_value::Value::TimestampValue(ts) => Value::Timestamp(ts.unix_micros),
            common::property_value::Value::MultiVectorValue(mv) => {
                Value::MultiVector(mv.rows.iter().map(|row| row.values.clone()).collect())
            }
            common::property_value::Value::PathValue(p) => Value::Path(PathValue {
                nodes: p.nodes.clone(),
                rels: p
                    .rels
                    .iter()
                    .map(proto_to_path_rel)
                    .collect::<Result<_, _>>()?,
            }),
        },
    })
}

/// One relationship of a path a request carries.
///
/// # Errors
///
/// A discriminator that is present and is no value a relationship can be
/// identified by (null, a list, a map, NaN): dropping it would name another
/// relationship. One of a type that never identifies is refused before
/// anything inside it is converted.
fn proto_to_path_rel(rel: &common::PathRel) -> Result<PathRel, String> {
    let refused = |type_name: &str| {
        format!(
            "a path's relationship of type '{}' cannot be identified by a {type_name} value",
            rel.edge_type
        )
    };
    let discriminator = match &rel.discriminator {
        None => None,
        Some(given) => {
            if let Some(type_name) = type_that_never_identifies(given) {
                return Err(refused(type_name));
            }
            let value = proto_to_value(given)?;
            if discriminated_edgeprop_key_len(&rel.edge_type, &value).is_none() {
                return Err(refused(value.type_name()));
            }
            Some(value)
        }
    };
    Ok(PathRel {
        edge_type: rel.edge_type.clone(),
        source: rel.source,
        target: rel.target,
        discriminator,
    })
}

/// The name of `given`'s type when no value of that type identifies a
/// relationship: null and everything that holds other values.
fn type_that_never_identifies(given: &common::PropertyValue) -> Option<&'static str> {
    use common::property_value::Value as Given;
    match &given.value {
        None => Some("NULL"),
        Some(Given::ListValue(_)) => Some("ARRAY"),
        Some(Given::MapValue(_)) => Some("MAP"),
        Some(Given::DocumentValue(_)) => Some("DOCUMENT"),
        Some(Given::VectorValue(_)) => Some("VECTOR"),
        Some(Given::MultiVectorValue(_)) => Some("MULTIVECTOR"),
        Some(Given::PathValue(_)) => Some("PATH"),
        Some(
            Given::BoolValue(_)
            | Given::IntValue(_)
            | Given::FloatValue(_)
            | Given::StringValue(_)
            | Given::BytesValue(_)
            | Given::TimestampValue(_),
        ) => None,
    }
}

/// The MessagePack encoding of `document`.
#[expect(
    clippy::expect_used,
    reason = "the encoder fails only when its writer does, and a Vec<u8> never does"
)]
fn encode_document(document: &rmpv::Value) -> Vec<u8> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, document).expect("a Vec<u8> accepts every write");
    bytes
}

/// The document `bytes` encode: exactly one MessagePack value. The reader's
/// own nesting limit bounds the decode.
fn decode_document(bytes: &[u8]) -> Result<rmpv::Value, String> {
    let mut rest = bytes;
    let value = rmpv::decode::read_value(&mut rest)
        .map_err(|e| format!("a document is not a MessagePack value: {e}"))?;
    if !rest.is_empty() {
        return Err(format!(
            "a document is one MessagePack value; {} bytes follow it",
            rest.len()
        ));
    }
    // `rmpv` reads 0xc1, which begins no value, as nil. The same byte is data
    // inside one, though never in UTF-8, so a document that holds it is read
    // once more by a reader that refuses the marker.
    if bytes.contains(&0xc1) {
        rmp_serde::from_slice::<serde::de::IgnoredAny>(bytes)
            .map_err(|e| format!("a document is not a MessagePack value: {e}"))?;
    }
    Ok(value)
}

/// Convert proto parameters map to coordinode Value map.
///
/// # Errors
///
/// `INVALID_FIELD` at `parameters.<name>` for a malformed document.
fn convert_params(
    proto_params: &std::collections::HashMap<String, common::PropertyValue>,
) -> Result<std::collections::HashMap<String, Value>, Status> {
    proto_params
        .iter()
        .map(|(k, v)| {
            let value = proto_to_value(v).map_err(|problem| {
                crate::services::error_details::invalid_field(format!("parameters.{k}"), problem)
            })?;
            Ok((k.clone(), value))
        })
        .collect()
}

/// The value `req` gives its parameter `name`; `None` without one, and for a
/// malformed one, which the conversion of them all refuses before the run.
fn submitted_value(req: &query::ExecuteCypherRequest, name: &str) -> Option<Value> {
    proto_to_value(req.parameters.get(name)?).ok()
}

/// The `ErrorInfo` metadata of a vector domain error: what is wrong, and the
/// numbers that say where.
fn vector_problem(
    domain: &coordinode_vector::hnsw::VectorDomainError,
) -> Vec<(&'static str, String)> {
    use coordinode_vector::hnsw::VectorDomainError as D;
    match domain {
        D::DimensionMismatch { left, right } => vec![
            ("problem", "dimension_mismatch".to_owned()),
            ("left", left.to_string()),
            ("right", right.to_string()),
        ],
        D::Empty => vec![("problem", "empty".to_owned())],
        D::NonFinite { index } => vec![
            ("problem", "non_finite".to_owned()),
            ("index", index.to_string()),
        ],
        D::ZeroVectorCosine => vec![("problem", "zero_vector_cosine".to_owned())],
    }
}

/// Convert a DatabaseError to a tonic Status.
///
/// Capacity-exhausted errors — whether they arrive as
/// `DatabaseError::Storage(CapacityExhausted)` (direct engine write)
/// or `DatabaseError::Execution(ExecutionError::Storage(CapacityExhausted))`
/// (Cypher writes through the proposal pipeline) — delegate to
/// [`crate::services::db_err_to_status`], which drills into both
/// shapes and emits `Status::resource_exhausted` with structured
/// metadata (`endpoint-id`, `used-bytes`, `hard-limit-bytes`).
///
/// Remaining variants keep their pre-existing categorisation:
/// Parse/Semantic/Plan → `invalid_argument`; Execution/Storage(other)/Other
/// → `internal`.
/// Translate a database failure into the status a client sees.
///
/// Classification is by TYPE, never by the text of a message. An earlier
/// version rebuilt the category by matching English prefixes on the rendered
/// error ("Cypher: execution error: /
/// by zero"), which made every message a wire contract: rewording one silently
/// changed the code a client received.
///
/// Whatever a caller may branch on also carries a machine-readable reason in
/// the status details, so branching does not require reading prose either. See
/// [`crate::services::error_details`].
pub(crate) fn db_error_to_status(err: DatabaseError) -> Status {
    use crate::services::error_details::{Reason, status_with_reason};
    use coordinode_embed::{PeerFailure, ReadFenceFailure};
    use coordinode_query::executor::eval::EvalError;
    use tonic::Code;

    let rendered = err.to_string();
    match &err {
        // Faults in the QUERY rather than in the server. Retrying them cannot
        // help and paging someone about them is noise, so they answer
        // INVALID_ARGUMENT, the same class a syntax error gets.
        DatabaseError::Parse(_) => {
            return status_with_reason(
                Code::InvalidArgument,
                format!("Parse error: {rendered}"),
                Reason::QuerySyntax,
                [],
            );
        }
        DatabaseError::Semantic(detail) => {
            return status_with_reason(
                Code::InvalidArgument,
                format!("Semantic error: {detail}"),
                Reason::QuerySemantics,
                [],
            );
        }
        DatabaseError::Plan(_) => {
            return status_with_reason(Code::InvalidArgument, rendered, Reason::QuerySemantics, []);
        }
        DatabaseError::Arithmetic(EvalError::VectorDomain(domain))
        | DatabaseError::VectorDomain(domain) => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::VectorDomain,
                vector_problem(domain),
            );
        }
        // A spent budget is its own class, wherever it was met.
        DatabaseError::Arithmetic(EvalError::Budget(stop)) => {
            return db_error_to_status(DatabaseError::Budget(*stop));
        }
        DatabaseError::Arithmetic(eval) => {
            let (reason, metadata) = match eval {
                EvalError::DivideByZero => (Reason::DivideByZero, Vec::new()),
                EvalError::LongOverflow => (Reason::LongOverflow, Vec::new()),
                EvalError::UnknownFunction(name) => (
                    Reason::UnknownFunction,
                    // The name is what a caller acts on, whether to suggest a
                    // spelling or to report which call failed. Reading it back
                    // out of the message would be the same mistake this
                    // classification exists to undo.
                    vec![("function", name.clone())],
                ),
                // Taken by the arm above.
                EvalError::VectorDomain(domain) => (Reason::VectorDomain, vector_problem(domain)),
                // Taken by the arm above too.
                EvalError::Budget(stop) => {
                    return db_error_to_status(DatabaseError::Budget(*stop));
                }
                // An accounting fault of the engine, not of the argument.
                EvalError::ChargeTransfer(refused) => {
                    return db_error_to_status(DatabaseError::Other(refused.to_string()));
                }
                // An expression the engine cannot run, as any other it does
                // not support.
                EvalError::PatternNotBuilt(_) | EvalError::EncryptedMatchUnanswered => {
                    return db_error_to_status(DatabaseError::Unsupported(eval.to_string()));
                }
                EvalError::NotANode(_)
                | EvalError::PercentileNotNumeric(_)
                | EvalError::EncryptedMatchShape
                | EvalError::EncryptedMatchToken => (Reason::QuerySemantics, Vec::new()),
                EvalError::RevisionUnavailable => {
                    return db_error_to_status(DatabaseError::RevisionUnavailable {
                        partition: "node",
                    });
                }
            };
            return status_with_reason(Code::InvalidArgument, eval.to_string(), reason, metadata);
        }
        DatabaseError::VectorRefused {
            label,
            property,
            element_id,
            error,
        } => {
            let mut metadata = vec![
                ("label", label.clone()),
                ("property", property.clone()),
                ("element_id", element_id.clone()),
            ];
            metadata.extend(vector_problem(error));
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::VectorRefused,
                metadata,
            );
        }
        // A CALL the catalog refused: a fault in the query, like a syntax
        // error, with the procedure and the argument or column it names.
        DatabaseError::Procedure(refusal) => {
            use coordinode_query::procedure::ProcedureError as P;
            let (reason, metadata): (Reason, Vec<(&str, String)>) = match refusal {
                P::Unknown { procedure } => (
                    Reason::UnknownProcedure,
                    vec![("procedure", procedure.clone())],
                ),
                P::MissingArgument {
                    procedure,
                    argument,
                }
                | P::ArgumentType {
                    procedure,
                    argument,
                    ..
                }
                | P::InvalidArgument {
                    procedure,
                    argument,
                    ..
                } => (
                    Reason::ProcedureCall,
                    vec![
                        ("procedure", procedure.clone()),
                        ("argument", argument.clone()),
                    ],
                ),
                P::UnknownOutput { procedure, column } => (
                    Reason::ProcedureCall,
                    vec![("procedure", procedure.clone()), ("column", column.clone())],
                ),
                P::TooManyArguments { procedure, .. } | P::YieldRequired { procedure } => (
                    Reason::ProcedureCall,
                    vec![("procedure", procedure.clone())],
                ),
                // A procedure breaking its own signature, or a registration
                // clash, is the server's fault, not the query's.
                P::OutputShape { .. } | P::DuplicateName { .. } => {
                    return Status::internal(rendered);
                }
            };
            return status_with_reason(Code::InvalidArgument, rendered, reason, metadata);
        }
        DatabaseError::SchemaViolation(detail) => {
            return status_with_reason(
                Code::FailedPrecondition,
                format!("Schema violation: {detail}"),
                Reason::SchemaViolation,
                [],
            );
        }
        DatabaseError::DuplicateMember { property, path } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::DuplicateMember,
                [("property", property.clone()), ("path", path.clone())],
            );
        }
        DatabaseError::PathNotTraversable { path } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::PathNotTraversable,
                [("path", path.clone())],
            );
        }
        DatabaseError::PathTypeMismatch { path } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::PathTypeMismatch,
                [("path", path.clone())],
            );
        }
        DatabaseError::DuplicateKey {
            table,
            key,
            element_id,
        } => {
            return status_with_reason(
                Code::AlreadyExists,
                rendered,
                Reason::DuplicateKey,
                [
                    ("table", table.clone()),
                    ("key", key.clone()),
                    ("element_id", element_id.clone()),
                ],
            );
        }
        DatabaseError::UniqueViolation {
            index,
            property,
            value,
            element_id,
        } => {
            return status_with_reason(
                Code::AlreadyExists,
                rendered,
                Reason::DuplicateKey,
                [
                    ("index", index.clone()),
                    ("property", property.clone()),
                    ("key", value.clone()),
                    ("element_id", element_id.clone()),
                ],
            );
        }
        // Not a duplicate: the value may be free. UNAVAILABLE, since the
        // same write succeeds once the build covers the stored nodes.
        // A spent budget is not a server fault: the statement asked for more
        // than its limit, or for longer than its caller waits.
        DatabaseError::Budget(stop) => {
            use coordinode_core::budget::BudgetStop;
            return match stop {
                BudgetStop::Memory {
                    requested,
                    used,
                    limit,
                } => status_with_reason(
                    Code::ResourceExhausted,
                    rendered,
                    Reason::ExceedsMemoryBudget,
                    [
                        ("requested_bytes", requested.to_string()),
                        ("used_bytes", used.to_string()),
                        ("limit_bytes", limit.to_string()),
                    ],
                ),
                BudgetStop::Deadline => status_with_reason(
                    Code::DeadlineExceeded,
                    rendered,
                    Reason::QueryDeadlineExceeded,
                    [],
                ),
                BudgetStop::Cancelled => {
                    status_with_reason(Code::Cancelled, rendered, Reason::QueryCancelled, [])
                }
            };
        }
        DatabaseError::IndexUnresolved {
            label,
            property,
            operator,
        } => {
            return status_with_reason(
                Code::Unavailable,
                rendered,
                Reason::IndexUnresolved,
                [
                    ("label", label.clone()),
                    ("property", property.clone()),
                    ("operator", operator.clone()),
                ],
            );
        }
        // The index answers again once the member maintaining it catches
        // up: transient, retried after a pause (AIP-194).
        DatabaseError::TextIndexNotReady {
            label, property, ..
        } => {
            return status_with_reason(
                Code::Unavailable,
                rendered,
                Reason::TextIndexNotReady,
                [("label", label.clone()), ("property", property.clone())],
            );
        }
        // The values themselves cannot be indexed, whatever the state: the
        // request's argument, not a precondition (AIP-193).
        DatabaseError::IndexEntry(entry) => {
            use coordinode_core::index::derive::EntryError;
            let detail = match entry {
                EntryError::KeyTooLong(key) => ("key_length", key.len.to_string()),
                EntryError::FanOut(_) => (
                    "fan_out",
                    coordinode_core::index::derive::MAX_ENTRY_FAN_OUT.to_string(),
                ),
            };
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::IndexEntryRefused,
                [(detail.0, detail.1)],
            );
        }
        DatabaseError::SessionSetting { setting, reason } => {
            return super::error_details::invalid_field(setting, reason.clone());
        }
        // A retry of a settled operation ran nothing; the outcome is its
        // answer, carried as metadata a client branches on.
        DatabaseError::OperationSettled {
            outcome,
            intent_differs,
            ..
        } => {
            return super::operation::settled_status(rendered, *outcome, *intent_differs);
        }
        DatabaseError::ForeignOperation { descriptor } => {
            return super::operation::foreign_status(rendered, *descriptor);
        }
        DatabaseError::UniquenessUnresolved { index, limit } => {
            return status_with_reason(
                Code::Unavailable,
                rendered,
                Reason::UniquenessUnresolved,
                [("index", index.clone()), ("limit", limit.to_string())],
            );
        }
        DatabaseError::ConstraintViolation {
            constraint,
            kind,
            label,
            property,
            element_id,
        } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::ConstraintViolation,
                [
                    ("constraint", constraint.clone()),
                    ("kind", kind.to_string()),
                    ("label", label.clone()),
                    ("property", property.clone()),
                    ("element_id", element_id.clone()),
                ],
            );
        }
        DatabaseError::KeyImmutable { table, column } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::KeyImmutable,
                [("table", table.clone()), ("column", column.clone())],
            );
        }
        DatabaseError::CatalogObjectExists { object, name } => {
            return crate::services::error_details::catalog_object_status(
                Code::AlreadyExists,
                rendered,
                Reason::CatalogObjectExists,
                &object.to_string(),
                name,
            );
        }
        DatabaseError::CatalogObjectMissing { object, name } => {
            return crate::services::error_details::catalog_object_status(
                Code::NotFound,
                rendered,
                Reason::CatalogObjectNotFound,
                &object.to_string(),
                name,
            );
        }
        DatabaseError::CatalogRefused(_) => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::CatalogChangeRefused,
                [],
            );
        }
        DatabaseError::CatalogObjectDiffers {
            object,
            name,
            revision,
        } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::CatalogObjectDiffers,
                [
                    ("object", object.to_string()),
                    ("name", name.clone()),
                    ("revision", revision.to_string()),
                ],
            );
        }
        DatabaseError::CatalogRevisionMismatch {
            object,
            name,
            expected,
            current,
        } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::CatalogRevisionMismatch,
                [
                    ("object", object.to_string()),
                    ("name", name.clone()),
                    ("expected", expected.to_string()),
                    (
                        "current",
                        current.map(|c| c.to_string()).unwrap_or_default(),
                    ),
                ],
            );
        }
        // Transaction lifecycle. NOT_FOUND rather than INVALID_ARGUMENT: the
        // ID was well-formed, there is simply nothing under it here, which
        // is what a new leader says of a transaction an earlier one held.
        DatabaseError::UnknownTransaction(id) => {
            return status_with_reason(
                Code::NotFound,
                rendered,
                Reason::UnknownTransaction,
                [("transaction", id.to_string())],
            );
        }
        // ALREADY_EXISTS: the start names an ID that is taken, and nothing ran.
        DatabaseError::TransactionIdInUse(id) => {
            return status_with_reason(
                Code::AlreadyExists,
                rendered,
                Reason::TransactionIdInUse,
                [("transaction", id.to_string())],
            );
        }
        // ABORTED like a conflict: nothing of it was applied and the retry is
        // the whole transaction, under a new ID.
        DatabaseError::TransactionAborted { id, end } => {
            use coordinode_embed::TransactionEnd as End;
            let end = match end {
                End::StatementFailed => "STATEMENT_FAILED",
                End::IdleExpired => "IDLE_EXPIRED",
                End::IdleCommitted => "IDLE_COMMITTED",
                End::IdleCommitRefused => "IDLE_COMMIT_REFUSED",
                End::IdleCommitUnknown => "IDLE_COMMIT_UNKNOWN",
                End::RolledBack => "ROLLED_BACK",
            };
            return status_with_reason(
                Code::Aborted,
                rendered,
                Reason::TransactionAborted,
                [("transaction", id.to_string()), ("end", end.to_owned())],
            );
        }
        // ABORTED as gRPC defines it for a concurrency conflict; unlike the
        // others the transaction stays open, so the retry is this command.
        DatabaseError::TransactionBusy(id) => {
            return status_with_reason(
                Code::Aborted,
                rendered,
                Reason::TransactionBusy,
                [("transaction", id.to_string())],
            );
        }
        // The start of a transaction that commits at idle expiry names no
        // operation its client could resolve that commit by.
        DatabaseError::OperationRequired(id) => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::OperationRequired,
                [("transaction", id.to_string())],
            );
        }
        DatabaseError::OperationDiffers(id) => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::OperationDiffers,
                [("transaction", id.to_string())],
            );
        }
        // FAILED_PRECONDITION: the transaction is gone because it committed
        // at idle expiry; its operation reports the commit timestamp.
        DatabaseError::TransactionCommittedOnTimeout(id) => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::TransactionCommittedOnTimeout,
                [("transaction", id.to_string())],
            );
        }
        // FAILED_PRECONDITION too: the transaction is gone, and only its
        // operation, never a rerun, tells whether its commit at idle expiry
        // applied.
        DatabaseError::TransactionOutcomeUnknown(id) => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::TransactionOutcomeUnknown,
                [("transaction", id.to_string())],
            );
        }
        // UNAVAILABLE, as for a lost routed answer: the write may have
        // committed, so it is neither a refusal nor an abort.
        DatabaseError::WriteOutcomeUnknown { cause, transaction } => {
            use coordinode_core::txn::proposal::UnknownOutcome;
            let (cause, code) = match cause {
                UnknownOutcome::LeadershipLost { .. } => ("LEADERSHIP_LOST", Code::Unavailable),
                UnknownOutcome::NotSeenCommitted { .. } => {
                    ("NOT_SEEN_COMMITTED", Code::Unavailable)
                }
                UnknownOutcome::WriteConcernTimeout { .. } => {
                    ("WRITE_CONCERN_TIMEOUT", Code::Unavailable)
                }
                // The statement's time ran out: DEADLINE_EXCEEDED, as any
                // statement past its time, with the reason saying the write
                // was handed over and its operation tells its outcome.
                UnknownOutcome::StatementDeadline { .. } => {
                    ("STATEMENT_DEADLINE", Code::DeadlineExceeded)
                }
            };
            let mut metadata = vec![("cause", cause.to_owned())];
            metadata.extend(transaction.map(|id| ("transaction", id.to_string())));
            return status_with_reason(code, rendered, Reason::WriteOutcomeUnknown, metadata);
        }
        // Nothing was applied, and the retry is the whole transaction, or
        // the statement outside one: ABORTED, naming the transaction when
        // there is one.
        DatabaseError::TransactionConflict { transaction, .. } => {
            return status_with_reason(
                Code::Aborted,
                rendered,
                Reason::TransactionConflict,
                transaction_metadata(transaction.as_ref()),
            );
        }
        // ABORTED like a conflict (the retry is the whole transaction), but
        // under its own reason, because the cause is a condition rather than
        // a contended key.
        DatabaseError::InvariantRefused { transaction, .. } => {
            return status_with_reason(
                Code::Aborted,
                rendered,
                Reason::InvariantRefused,
                transaction_metadata(transaction.as_ref()),
            );
        }
        // The versions travel in the metadata rather than only in the
        // message, because the caller's next move is computed from them:
        // retry against what is there, merge, or stop. An absent version is
        // absent from the metadata rather than rendered as a zero, which
        // would read as a real version.
        DatabaseError::RevisionMismatch {
            expected, current, ..
        } => {
            let mut metadata: Vec<(&str, String)> = Vec::with_capacity(2);
            if let Some(expected) = expected {
                metadata.push(("expected_version", expected.to_string()));
            }
            if let Some(current) = current {
                metadata.push(("current_version", current.to_string()));
            }
            return status_with_reason(Code::Aborted, rendered, Reason::RevisionMismatch, metadata);
        }
        // Not retryable as is: the record has no version to state until a
        // write replaces it.
        DatabaseError::RevisionUnavailable { partition } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::RevisionUnavailable,
                [("partition", partition.to_string())],
            );
        }
        DatabaseError::TransactionTooLarge {
            id,
            buffered,
            limit,
        } => {
            return status_with_reason(
                Code::ResourceExhausted,
                rendered,
                Reason::TransactionTooLarge,
                [
                    ("transaction", id.to_string()),
                    ("buffered_bytes", buffered.to_string()),
                    ("limit_bytes", limit.to_string()),
                ],
            );
        }
        // Retryable with a delay (RetryInfo), unlike a conflict: the server
        // is shedding writes until compaction catches up.
        DatabaseError::WriteBackpressure => {
            return status_with_reason(
                Code::ResourceExhausted,
                rendered,
                Reason::WriteBackpressure,
                [],
            );
        }
        // Nothing of the command ran: RESOURCE_EXHAUSTED with retry advice,
        // as for backpressure, because a slot frees when a command ends.
        DatabaseError::MemberBusy => {
            return status_with_reason(Code::ResourceExhausted, rendered, Reason::MemberBusy, []);
        }
        // A write that reached a node which is not the leader.
        // FAILED_PRECONDITION rather than UNAVAILABLE: the server is
        // perfectly available, it is the request that came to the wrong node,
        // and the leader id says where the right one is. Nothing was applied,
        // so the retry is the same write, not a repair.
        DatabaseError::NotLeader { leader_id } => {
            let metadata = leader_id
                .map(|id| vec![("leader_id", id.to_string())])
                .unwrap_or_default();
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::NotLeader,
                metadata,
            );
        }
        // A write to a member that does not run its group's version. Like a
        // write to a follower: the request is fine and the server available,
        // it came to a member that takes no writes, and the metadata names
        // where to send it and why this member refuses.
        DatabaseError::Mismatched(m) => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::MemberReadOnly,
                mismatch_metadata(m),
            );
        }
        // A time-travel read older than the retention horizon. OUT_OF_RANGE
        // rather than FAILED_PRECONDITION: the same read is valid at a later
        // timestamp, and the metadata says from which one, so a caller can
        // clamp instead of guessing.
        DatabaseError::OutsideRetention {
            oldest_readable, ..
        } => {
            return status_with_reason(
                Code::OutOfRange,
                rendered,
                Reason::OutsideRetention,
                [("oldest_readable_ts", oldest_readable.to_string())],
            );
        }
        // A time-travel read of history that was never retained. FAILED_
        // PRECONDITION: the request is well formed, the store does not hold
        // what it asks, and no later attempt at the same time changes that.
        DatabaseError::HistoryUncovered { .. } => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::HistoryUncovered,
                [] as [(&str, String); 0],
            );
        }
        // A read at a timestamp whose commits have not landed or are not
        // durable yet. UNAVAILABLE: the same read succeeds shortly, and the
        // server does not wait for it on the caller's behalf.
        DatabaseError::ReadNotReady {
            requested,
            ready_through,
        } => {
            let mut metadata = vec![("requested_ts", requested.to_string())];
            if let Some(ts) = ready_through {
                metadata.push(("ready_through_ts", ts.to_string()));
            }
            return status_with_reason(Code::Unavailable, rendered, Reason::ReadNotReady, metadata);
        }
        // A call or session that names no namespace: a fault in the request,
        // which must say where it works.
        DatabaseError::NamespaceRequired => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::NamespaceRequired,
                [(
                    "header",
                    crate::services::namespace::NAMESPACE_HEADER.to_owned(),
                )],
            );
        }
        // A namespace the deployment does not hold: the resource named is
        // absent, as a missing database is in another server.
        DatabaseError::UnknownNamespace(name) => {
            return status_with_reason(
                Code::NotFound,
                rendered,
                Reason::UnknownNamespace,
                [("namespace", name.clone())],
            );
        }
        // The catalog already holds a live namespace of the name.
        DatabaseError::NamespaceExists(name) => {
            return status_with_reason(
                Code::AlreadyExists,
                rendered,
                Reason::NamespaceExists,
                [("namespace", name.clone())],
            );
        }
        // A name no namespace may have: the request is malformed.
        DatabaseError::NamespaceRefused { name, .. } => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::NamespaceRefused,
                [("namespace", name.clone())],
            );
        }
        // The request is well formed, the session's state refuses it: it
        // works in the namespace it names for dropping.
        DatabaseError::NamespaceInUse(name) => {
            return status_with_reason(
                Code::FailedPrecondition,
                rendered,
                Reason::NamespaceInUse,
                [("namespace", name.clone())],
            );
        }
        // The caller is known and lacks the right: gRPC's own code for it.
        DatabaseError::AccessRefused(refusal) => {
            return super::access_refused_status(rendered, refusal);
        }
        // The principal and the session disagree on the namespace: the call
        // is malformed as sent.
        DatabaseError::NamespaceMismatch { principal, session } => {
            return status_with_reason(
                Code::InvalidArgument,
                rendered,
                Reason::NamespaceMismatch,
                [
                    ("principal_namespace", principal.clone()),
                    ("namespace", session.clone()),
                ],
            );
        }
        // A member still catching up with its group: the same call succeeds
        // shortly, or at once at a member that serves.
        DatabaseError::NotServing => {
            return status_with_reason(Code::Unavailable, rendered, Reason::NotServing, []);
        }
        // Settings that cannot be served together: the request is fine on
        // its own terms, the combination is not.
        DatabaseError::SettingsRefused(_) => return Status::failed_precondition(rendered),
        DatabaseError::ReadFence { kind, .. } => {
            return match kind {
                ReadFenceFailure::Role => Status::failed_precondition(rendered),
                ReadFenceFailure::Stale => Status::unavailable(rendered),
                ReadFenceFailure::Timeout => Status::deadline_exceeded(rendered),
                // A causal bound not met on this member yet: like a named
                // timestamp not ready, the same read succeeds shortly or on
                // another member.
                ReadFenceFailure::NotReady => status_with_reason(
                    Code::Unavailable,
                    rendered,
                    Reason::ReadNotReady,
                    std::iter::empty(),
                ),
            };
        }
        // Nothing ran at the member that had to run it: the same command
        // may be sent again. What the transport reported can name the
        // member's internal address, which a client is not told: it goes to
        // the log, the client gets the member's id.
        DatabaseError::PeerUnreachable { member, .. } => {
            tracing::warn!(error = %rendered, "a routed command did not reach its member");
            return status_with_reason(
                Code::Unavailable,
                format!("member {member} could not be reached; the command did not run"),
                Reason::MemberUnreachable,
                [("member", member.to_string())],
            );
        }
        // The answer was lost after the command was sent: UNAVAILABLE, never
        // ABORTED, and under a reason that says the outcome is open.
        DatabaseError::PeerOutcomeUnknown {
            member, failure, ..
        } => {
            tracing::warn!(error = %rendered, "the answer of a routed command was lost");
            return status_with_reason(
                Code::Unavailable,
                format!(
                    "the answer of member {member} was lost ({failure}); the command may have \
                     run: resolve a write by its operation"
                ),
                Reason::RoutedOutcomeUnknown,
                [
                    ("member", member.to_string()),
                    (
                        "failure",
                        match failure {
                            PeerFailure::Transport => "TRANSPORT",
                            PeerFailure::Deadline => "DEADLINE",
                            PeerFailure::Protocol => "PROTOCOL",
                        }
                        .to_owned(),
                    ),
                ],
            );
        }
        _ => {}
    }
    // Capacity and space refusals have a shared projection; everything else
    // stays INTERNAL, which is the honest answer for a failure the server
    // cannot attribute to the request.
    crate::services::db_err_to_status("Cypher", err)
}

/// The metadata naming the interactive transaction a refusal belongs to, when
/// it belongs to one.
fn transaction_metadata(transaction: Option<&TransactionId>) -> Vec<(&'static str, String)> {
    transaction
        .map(|id| vec![("transaction", id.to_string())])
        .unwrap_or_default()
}

/// The read concern level a request names in `field`: `None` for
/// UNSPECIFIED, which leaves it to the session and then the server's default.
/// A value this server does not know is refused rather than read as some
/// other level, which could serve a weaker read than the one asked for.
pub(crate) fn read_concern_level(
    field: &str,
    level: i32,
) -> Result<Option<ExecutorReadConcernLevel>, Status> {
    use replication::ReadConcernLevel as Wire;
    match Wire::try_from(level) {
        Ok(Wire::Unspecified) => Ok(None),
        Ok(Wire::Local) => Ok(Some(ExecutorReadConcernLevel::Local)),
        Ok(Wire::Majority) => Ok(Some(ExecutorReadConcernLevel::Majority)),
        Ok(Wire::Linearizable) => Ok(Some(ExecutorReadConcernLevel::Linearizable)),
        Ok(Wire::Snapshot) => Ok(Some(ExecutorReadConcernLevel::Snapshot)),
        Err(_) => Err(super::error_details::invalid_field(
            field,
            format!("read concern level {level} is not one this server knows"),
        )),
    }
}

/// The vector consistency a request names in `field`: `None` for
/// UNSPECIFIED, which leaves it to the session and then to the query's read
/// consistency. A value this server does not know is refused.
pub(crate) fn vector_consistency(
    field: &str,
    mode: i32,
) -> Result<Option<VectorConsistencyMode>, Status> {
    use replication::VectorConsistency as Wire;
    match Wire::try_from(mode) {
        Ok(Wire::Unspecified) => Ok(None),
        Ok(Wire::Current) => Ok(Some(VectorConsistencyMode::Current)),
        Ok(Wire::Snapshot) => Ok(Some(VectorConsistencyMode::Snapshot)),
        Ok(Wire::Exact) => Ok(Some(VectorConsistencyMode::Exact)),
        Err(_) => Err(super::error_details::invalid_field(
            field,
            format!("vector consistency {mode} is not one this server knows"),
        )),
    }
}

/// A vector consistency on the wire.
pub(crate) fn vector_consistency_to_proto(mode: VectorConsistencyMode) -> i32 {
    use replication::VectorConsistency as Wire;
    match mode {
        VectorConsistencyMode::Current => Wire::Current as i32,
        VectorConsistencyMode::Snapshot => Wire::Snapshot as i32,
        VectorConsistencyMode::Exact => Wire::Exact as i32,
    }
}

/// A build-wait bound in milliseconds on the wire, as the engine takes it.
pub(crate) fn build_wait(ms: Option<u32>) -> Option<std::time::Duration> {
    ms.map(|ms| std::time::Duration::from_millis(u64::from(ms)))
}

/// A build-wait bound in whole milliseconds for the wire. A bound beyond
/// what the field holds (about 49 days) is sent as the largest it holds,
/// which waits as long in practice.
pub(crate) fn build_wait_ms(wait: std::time::Duration) -> u32 {
    u32::try_from(wait.as_millis()).unwrap_or(u32::MAX)
}

/// The read preference a request names in `field`: `None` for UNSPECIFIED,
/// which leaves it to the session and then the server's default. A value this
/// server does not know is refused rather than read as PRIMARY.
pub(crate) fn read_preference(
    field: &str,
    preference: i32,
) -> Result<Option<ReadPreference>, Status> {
    use replication::ReadPreference as Wire;
    match Wire::try_from(preference) {
        Ok(Wire::Unspecified) => Ok(None),
        Ok(_) => Ok(Some(ReadPreference::from_proto(preference))),
        Err(_) => Err(super::error_details::invalid_field(
            field,
            format!("read preference {preference} is not one this server knows"),
        )),
    }
}

/// Translate a wire `WriteConcern` to the executor's.
///
/// `w` unset is majority and `journal` unset is journaled, the same defaults
/// the embedded library uses: an acknowledged write survives the loss of a
/// minority unless the caller explicitly asked for less. A value this build
/// does not know, or a combination the engine cannot honour, is refused
/// rather than mapped to something weaker or stronger than what was asked.
pub(crate) fn write_concern_from_proto(
    wc: &replication::WriteConcern,
) -> Result<WriteConcern, Status> {
    use coordinode_core::txn::write_concern::WriteConcernError;
    use replication::write_concern::W;
    use tonic::Code;
    use tonic_types::{ErrorDetails, StatusExt};

    use crate::services::error_details::{ERROR_DOMAIN, Reason};

    // The reason says what kind of failure this is; the BadRequest violation
    // says which field to look at.
    let refuse = |field: &str, message: String| {
        let mut details = ErrorDetails::with_error_info(
            Reason::InvalidWriteConcern.as_str(),
            ERROR_DOMAIN,
            HashMap::new(),
        );
        details.add_bad_request_violation(field, message.clone());
        Status::with_error_details(Code::InvalidArgument, message, details)
    };

    let w = match wc.w {
        None => WriteAck::Majority,
        Some(W::Acks(n)) => WriteAck::Acks(n),
        Some(W::Mode(mode)) => match replication::WriteConcernMode::try_from(mode) {
            Ok(replication::WriteConcernMode::Majority) => WriteAck::Majority,
            Ok(replication::WriteConcernMode::Unspecified) | Err(_) => {
                return Err(refuse(
                    "write_concern.mode",
                    format!(
                        "write_concern.mode {mode} is not a mode this server knows; \
                         leave `w` unset for MAJORITY or name a member count with `acks`"
                    ),
                ));
            }
        },
    };
    let journal = match replication::Journal::try_from(wc.journal) {
        Ok(replication::Journal::Unspecified) | Ok(replication::Journal::Journal) => {
            Journal::Journal
        }
        Ok(replication::Journal::Cache) => Journal::Cache,
        Ok(replication::Journal::Memory) => Journal::Memory,
        Err(_) => {
            return Err(refuse(
                "write_concern.journal",
                format!(
                    "write_concern.journal {} is not a journal level this server knows",
                    wc.journal
                ),
            ));
        }
    };
    let concern = WriteConcern {
        w,
        journal,
        timeout_ms: wc.timeout_ms,
    };
    concern.validate(None).map_err(|e| {
        let field = match e {
            WriteConcernError::TooManyAcks { .. } => "write_concern.acks",
            WriteConcernError::VolatileReplication(_) => "write_concern.journal",
        };
        refuse(field, e.to_string())
    })?;
    Ok(concern)
}

/// Render an executor `WriteConcern` on the wire, so a setting is confirmed
/// by what is in effect rather than by what was asked for.
pub(crate) fn write_concern_to_proto(wc: &WriteConcern) -> replication::WriteConcern {
    use replication::write_concern::W;

    replication::WriteConcern {
        w: Some(match wc.w {
            WriteAck::Acks(n) => W::Acks(n),
            WriteAck::Majority => W::Mode(replication::WriteConcernMode::Majority as i32),
        }),
        journal: match wc.journal {
            Journal::Journal => replication::Journal::Journal,
            Journal::Cache => replication::Journal::Cache,
            Journal::Memory => replication::Journal::Memory,
        } as i32,
        timeout_ms: wc.timeout_ms,
    }
}

pub struct CypherServiceImpl {
    /// The path every statement takes: settings, fence, forwarding,
    /// execution and the advisor, shared with the session.
    executor: StatementExecutor,
    /// Places on the blocking pool left by statements given up before a
    /// thread reached them, for the next statements to take.
    vacant: VacantPlaces,
}

impl CypherServiceImpl {
    pub fn new(database: Arc<RwLock<Database>>) -> Self {
        Self::from_executor(StatementExecutor::new(database))
    }

    /// Serve statements through `executor`, the one the session shares.
    pub fn from_executor(executor: StatementExecutor) -> Self {
        Self {
            executor,
            vacant: VacantPlaces::default(),
        }
    }

    /// Fence a request that names no read concern or preference with these
    /// instead of the built-in ones.
    pub fn with_statement_defaults(mut self, defaults: StatementDefaults) -> Self {
        self.executor = self.executor.with_statement_defaults(defaults);
        self
    }

    /// Attach a Raft node for read fence enforcement (cluster mode).
    pub fn with_raft_node(mut self, raft_node: Arc<RaftNode>) -> Self {
        self.executor = self.executor.with_raft_node(raft_node);
        self
    }

    /// The database a call naming no namespace works in, for tests that
    /// inspect it.
    #[cfg(test)]
    fn database(&self) -> &Arc<RwLock<Database>> {
        self.executor.database()
    }

    /// The executor bound to the namespace `request` names, acting as the
    /// principal the request proves (or with explicitly chosen full trust).
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required; the namespace name is unreadable, unknown, or missing where
    /// the deployment holds several namespaces.
    fn bound<T>(&self, request: &Request<T>) -> Result<StatementExecutor, Status> {
        let authenticated = self.executor.authenticate(request)?;
        let namespace = super::namespace::required(request.metadata())?;
        self.executor
            .bound_as(&namespace, &authenticated)
            .map_err(db_error_to_status)
    }
}

/// Run the autonomous statement `req` at `leader` with the settings this
/// member resolved, in `executor`'s namespace, and answer with what the
/// leader answered.
async fn run_at(
    executor: &StatementExecutor,
    leader: u64,
    req: query::ExecuteCypherRequest,
    requested: &Requested,
    source: Option<SourceContext>,
    start: std::time::Instant,
) -> Result<Response<query::ExecuteCypherResponse>, Status> {
    let statement = RoutedStatement {
        namespace: executor.namespace(),
        actor: executor.actor()?.clone(),
        params: convert_params(&req.parameters)?,
        query: req.query,
        settings: routed_settings(requested),
        transaction: None,
        operation: requested.operation,
        deadline: time_left(requested.deadline),
        source,
        start: None,
        for_update: false,
    };
    let answer = executor
        .route(leader, statement)
        .await
        .map_err(db_error_to_status)?;
    Ok(routed_response(answer, start, executor.history()))
}

/// The statement of `req` as a read this member is behind for sends it to
/// `forward.to`: with its preference and what is left of its wait and
/// deadline, one budget through the hop.
fn forwarded_read(
    executor: &StatementExecutor,
    req: &query::ExecuteCypherRequest,
    requested: &Requested,
    forward: &ReadForward,
    source: Option<SourceContext>,
) -> Result<RoutedStatement, Status> {
    Ok(RoutedStatement {
        namespace: executor.namespace(),
        actor: executor.actor()?.clone(),
        params: convert_params(&req.parameters)?,
        query: req.query.clone(),
        settings: coordinode_embed::replication::executor::forwarded_read_settings(
            requested, forward,
        ),
        transaction: None,
        operation: requested.operation,
        deadline: time_left(requested.deadline),
        source,
        start: None,
        for_update: false,
    })
}

/// What is left until `deadline`, zero once it passed; `None` without one.
fn time_left(deadline: Option<std::time::Instant>) -> Option<Duration> {
    deadline.map(|d| d.saturating_duration_since(std::time::Instant::now()))
}

/// A routed statement's answer as this member's response: the leader ran it,
/// which a statement is only ever routed to, in this member's own history.
/// The receipt is built as on the local path.
fn routed_response(
    answer: RoutedAnswer,
    start: std::time::Instant,
    history: Option<coordinode_core::txn::read_concern::HistoryId>,
) -> Response<query::ExecuteCypherResponse> {
    let stats = answer.stats;
    let receipt = super::causal::receipt(
        (stats.commit_ts > 0).then_some(stats.commit_ts),
        (stats.applied_index > 0).then_some(stats.applied_index),
        (stats.read_ts > 0).then_some(stats.read_ts),
        history,
    );
    let mut response = Response::new(query::ExecuteCypherResponse {
        columns: answer.columns,
        rows: answer
            .rows
            .iter()
            .map(|row| query::Row {
                values: row.iter().map(value_to_proto).collect(),
            })
            .collect(),
        stats: Some(query::QueryStats {
            nodes_created: stats.nodes_created,
            nodes_deleted: stats.nodes_deleted,
            edges_created: stats.edges_created,
            edges_deleted: stats.edges_deleted,
            properties_set: stats.properties_set,
            execution_time_ms: start.elapsed().as_millis() as i64,
            receipt: Some(super::causal::receipt_to_proto(receipt)),
            // As the executing member reports it: a read forwarded to a
            // follower is not the leader's.
            served_by_leader: stats.served_by_leader,
            commit_ts: stats.commit_ts,
            read_as_of_ts: stats.read_as_of_ts,
        }),
    });
    response.metadata_mut().insert(
        HOPS_HEADER,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    response
}

/// When a call carrying `metadata` must have finished: its `grpc-timeout`
/// from now, or `None` without one. The header is the gRPC over HTTP/2
/// format, at most eight ASCII digits and a unit (`H`, `M`, `S`, `m`, `u`,
/// `n`); a malformed one sets no deadline, as tonic itself treats it.
pub(crate) fn grpc_deadline(metadata: &tonic::metadata::MetadataMap) -> Option<std::time::Instant> {
    let text = metadata.get("grpc-timeout")?.to_str().ok()?;
    let (digits, unit) = text.split_at(text.len().checked_sub(1)?);
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value: u64 = digits.parse().ok()?;
    let timeout = match unit {
        "H" => Duration::from_secs(value.checked_mul(3600)?),
        "M" => Duration::from_secs(value.checked_mul(60)?),
        "S" => Duration::from_secs(value),
        "m" => Duration::from_millis(value),
        "u" => Duration::from_micros(value),
        "n" => Duration::from_nanos(value),
        _ => return None,
    };
    std::time::Instant::now().checked_add(timeout)
}

/// The memory limit a request names in MiB, as bytes within the ceiling.
pub(crate) fn memory_limit_from_proto(mib: Option<u32>) -> Result<Option<u64>, Status> {
    let Some(mib) = mib else {
        return Ok(None);
    };
    coordinode_embed::db::checked_query_memory_limit(u64::from(mib) << 20)
        .map(Some)
        .map_err(|refused| {
            super::error_details::invalid_field("query_memory_limit_mb", refused.to_string())
        })
}

/// Throws the statement's cancel switch when dropped: when the call's future
/// is dropped because the client cancelled or went away, the statement still
/// running (on the blocking pool or on its own task) stops at its next check. Dropped after the
/// statement finished, it changes nothing.
pub(super) struct CancelOnDrop(pub(super) coordinode_core::budget::CancelFlag);

/// What a unary statement's stage timing carries to the pool: its marks and
/// when it was handed over.
#[cfg(feature = "stage-timing")]
type PoolTiming = (
    coordinode_storage::stage_timing::slow::Marks,
    std::time::Instant,
);
#[cfg(not(feature = "stage-timing"))]
type PoolTiming = ();

/// Everything an admitted unary statement runs with on the blocking pool or
/// on its own task, its command slot included.
type Carried = (
    coordinode_session::CommandSlot,
    StatementExecutor,
    query::ExecuteCypherRequest,
    Work,
    Option<SourceContext>,
    Box<Admitted>,
    PoolTiming,
);

/// What of an admitted unary statement is left to run.
enum Work {
    /// The statement, with its parameters.
    Statement(Option<HashMap<String, Value>>),
    /// The rest of a read whose first step stopped in place.
    Rest(Box<coordinode_embed::db::StatementRest>),
    /// Nothing: what there was has run.
    Spent,
}

/// A statement that ran: its result, and the box it came in, with its
/// parameters back there when it must be admitted again.
type Finished = (
    Result<AdmittedRun<coordinode_embed::db::CypherResult>, DatabaseError>,
    Box<Carried>,
);

/// What a pool task answers: the statement it ran, or `None` when it found
/// its place empty.
type Ran = Option<Finished>;

/// A place in the blocking pool's queue: what its task finds when a thread
/// reaches it.
enum PoolStart {
    /// A statement waits here with everything it runs with.
    Waiting(Box<Carried>),
    /// Its statement was given up before a thread reached it; the next
    /// statement may take the place.
    Vacant,
    /// A thread reached it: whatever it found there runs or nothing does,
    /// and the place is never handed out again.
    Taken,
}

/// One task on the blocking pool and the place it serves.
struct PoolPlace {
    start: Arc<parking_lot::Mutex<PoolStart>>,
    task: tokio::task::JoinHandle<Ran>,
}

/// The places of the pool's queue whose statements were given up before a
/// thread reached them. A statement handed to the pool takes one instead of
/// queueing a task of its own, so however many give up, the tasks this
/// service keeps queued are bounded by its command slots: a vacant place
/// outlives the statement that left it (with nothing waiting, one emptied
/// task may still be queued), but it is queued only because a statement
/// holding a slot once needed it. The count keeps the usual path, with
/// nothing vacant, off the lock.
#[derive(Default)]
struct VacantPlaces {
    count: std::sync::atomic::AtomicUsize,
    places: parking_lot::Mutex<Vec<PoolPlace>>,
}

impl VacantPlaces {
    /// Hand `carried` to the pool: to a vacant place still queued, or to a
    /// task of its own when none is.
    fn hand(&self, carried: Box<Carried>) -> PoolPlace {
        while self.count.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let Some(place) = self.take() else {
                break;
            };
            let mut start = place.start.lock();
            if matches!(*start, PoolStart::Vacant) {
                *start = PoolStart::Waiting(carried);
                drop(start);
                return place;
            }
            // A thread reached it first: its task ends with nothing, and the
            // place goes with it.
        }
        #[cfg(test)]
        carried
            .1
            .pool_spawned()
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let start = Arc::new(parking_lot::Mutex::new(PoolStart::Waiting(carried)));
        let claim = Arc::clone(&start);
        let task = tokio::task::spawn_blocking(move || run_pool_place(&claim));
        PoolPlace { start, task }
    }

    /// Run `carried` on the blocking pool and take it back with its result.
    /// Once started it keeps its slot until it has run there, even when the
    /// client leaves first. Whichever comes first decides: the pool starting
    /// the statement, or, while it still waits for a thread, its `deadline`
    /// passing or its client leaving, which drops this wait. What the
    /// statement carries waits in its place, not in the queued task, so a
    /// statement given up lets go of it and its slot at once, and its place,
    /// still queued, serves the next statement.
    async fn run(
        &self,
        carried: Box<Carried>,
        deadline: Option<std::time::Instant>,
    ) -> Result<Finished, Status> {
        #[cfg(test)]
        let queued = carried.1.pool_queued();
        let place = self.hand(carried);
        #[cfg(test)]
        if let Some(queued) = &queued
            && queued.send(()).is_err()
        {
            tracing::trace!("nobody listens for queued statements");
        }
        let mut waiting = GiveUpOnDrop {
            vacant: self,
            place: Some(place),
        };
        let in_time = match deadline {
            Some(at) => {
                tokio::time::timeout_at(tokio::time::Instant::from_std(at), waiting.join()).await
            }
            None => Ok(waiting.join().await),
        };
        let joined = match in_time {
            Ok(joined) => joined,
            // Not started: it never runs, and what it carried and its slot are
            // free now.
            Err(_elapsed) if waiting.give_up() => {
                return Err(db_error_to_status(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Deadline,
                )));
            }
            // Started: it ends at its own deadline, and how it ended is the
            // answer.
            Err(_elapsed) => waiting.join().await,
        };
        waiting.disarm();
        joined
            .map_err(|e| Status::internal(format!("the statement's call was lost: {e}")))?
            .ok_or_else(|| Status::internal("a statement given up before it started ran"))
    }

    /// The count changes under the same lock as the places, so a place kept
    /// before a statement is handed over is always seen by it.
    fn keep(&self, place: PoolPlace) {
        let mut places = self.places.lock();
        places.push(place);
        self.count
            .store(places.len(), std::sync::atomic::Ordering::Release);
    }

    fn take(&self) -> Option<PoolPlace> {
        let mut places = self.places.lock();
        let place = places.pop();
        self.count
            .store(places.len(), std::sync::atomic::Ordering::Release);
        place
    }
}

/// A pool task: run the statement waiting in its place, if one is.
fn run_pool_place(claim: &parking_lot::Mutex<PoolStart>) -> Ran {
    let mut carried = match std::mem::replace(&mut *claim.lock(), PoolStart::Taken) {
        PoolStart::Waiting(carried) => carried,
        PoolStart::Vacant | PoolStart::Taken => return None,
    };
    // How long the pool took to start the call.
    #[cfg(feature = "stage-timing")]
    {
        coordinode_storage::stage_timing::record("grpc.handoff", carried.6.1);
        carried.6.0.mark("handed");
    }
    // The same box goes back with the result beside it: only the work,
    // which running consumes, is taken out.
    let work = std::mem::replace(&mut carried.3, Work::Spent);
    let (_, executor, req, _, source_ctx, admitted, _) = &*carried;
    let result = match work {
        Work::Statement(params) => {
            executor.execute(&req.query, params, source_ctx.as_ref(), admitted)
        }
        Work::Rest(rest) => executor
            .run_rest(&req.query, *rest, admitted)
            .map(AdmittedRun::Done),
        Work::Spent => Err(DatabaseError::Other(
            "a statement already run was handed to the pool".to_owned(),
        )),
    };
    let result = result.map(|ran| match ran {
        AdmittedRun::Done(result) => AdmittedRun::Done(result),
        AdmittedRun::AdmitAgain(params) => {
            carried.3 = Work::Statement(params);
            AdmittedRun::AdmitAgain(())
        }
    });
    Some((result, carried))
}

/// A read's own task on the runtime: run its first step in place, and give
/// back the same box with the step's outcome beside it.
fn run_in_place(
    mut carried: Box<Carried>,
) -> (
    Result<coordinode_embed::db::FirstStep, DatabaseError>,
    Box<Carried>,
) {
    let params = match std::mem::replace(&mut carried.3, Work::Spent) {
        Work::Statement(params) => params,
        Work::Rest(_) | Work::Spent => None,
    };
    let (_, executor, req, _, source_ctx, admitted, _) = &*carried;
    let result = executor.execute_in_place(&req.query, params, source_ctx.as_ref(), admitted);
    (result, carried)
}

/// Held by the call while its statement waits on the pool: dropped with the
/// call's future when the client leaves, it gives a statement still waiting
/// up, which frees what it carried and its slot at once and leaves its place
/// vacant for the next statement. A statement already running is left to its
/// cancel and keeps its slot until it stops. Disarmed once the task has
/// joined: nothing waits any more.
struct GiveUpOnDrop<'a> {
    vacant: &'a VacantPlaces,
    place: Option<PoolPlace>,
}

impl GiveUpOnDrop<'_> {
    /// Wait for the task the statement was handed to; a statement already
    /// given up has nothing to wait for and ran nowhere.
    async fn join(&mut self) -> Result<Ran, tokio::task::JoinError> {
        match self.place.as_mut() {
            Some(place) => (&mut place.task).await,
            None => Ok(None),
        }
    }

    /// Give the statement up if it still waits for a thread: its place goes
    /// back as vacant first, then what it carried and its slot are freed,
    /// outside the lock. `false` when the pool already started it.
    fn give_up(&mut self) -> bool {
        let Some(place) = self.place.take() else {
            return false;
        };
        let carried = {
            let mut start = place.start.lock();
            match std::mem::replace(&mut *start, PoolStart::Vacant) {
                PoolStart::Waiting(carried) => carried,
                other => {
                    *start = other;
                    drop(start);
                    self.place = Some(place);
                    return false;
                }
            }
        };
        self.vacant.keep(place);
        drop(carried);
        true
    }

    /// The task has joined: nothing waits.
    fn disarm(&mut self) {
        self.place = None;
    }
}

impl Drop for GiveUpOnDrop<'_> {
    fn drop(&mut self) {
        self.give_up();
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// The settings a unary request names, as the executor takes them. A level,
/// preference or concern left unspecified is `None`: the server's default.
fn requested_from_proto(
    req: &query::ExecuteCypherRequest,
    deadline: Option<std::time::Instant>,
    cancel: &coordinode_core::budget::CancelFlag,
) -> Result<Requested, Status> {
    let rc = req.read_concern.as_ref();
    Ok(Requested {
        read_concern: match rc {
            Some(rc) => read_concern_level("read_concern.level", rc.level)?,
            None => None,
        },
        after_ts: rc.map_or(0, |rc| rc.after_ts),
        after_position: super::causal::position_from_proto(
            "read_concern.after_position",
            rc.and_then(|rc| rc.after_position.as_ref()),
        )?,
        readiness: super::causal::readiness_from_proto(rc.map_or(0, |rc| rc.readiness))?
            .unwrap_or_default(),
        at_timestamp: rc.map_or(0, |rc| rc.at_timestamp),
        read_preference: read_preference("read_preference", req.read_preference)?,
        write_concern: req
            .write_concern
            .as_ref()
            .map(write_concern_from_proto)
            .transpose()?,
        vector_consistency: vector_consistency("vector_consistency", req.vector_consistency)?,
        vector_build_wait: build_wait(req.vector_build_wait_ms),
        query_memory_limit: memory_limit_from_proto(req.query_memory_limit_mb)?,
        deadline,
        // The deadline already holds the statement's timeout or the
        // server's, counted from its receipt.
        statement_timeout: Some(coordinode_core::txn::command::StatementTimeout::Unlimited),
        cancel: Some(cancel.clone()),
        operation: super::operation::optional_descriptor("operation", req.operation.as_ref())?,
    })
}

#[tonic::async_trait]
impl query::cypher_service_server::CypherService for CypherServiceImpl {
    async fn execute_cypher(
        &self,
        request: Request<query::ExecuteCypherRequest>,
    ) -> Result<Response<query::ExecuteCypherResponse>, Status> {
        // The statement's time counts from here, its wait for a slot included.
        let received = std::time::Instant::now();
        #[cfg(feature = "stage-timing")]
        let mut marks = coordinode_storage::stage_timing::slow::Marks::from(received);
        let transport_deadline = grpc_deadline(request.metadata());
        let deadline = self.executor.statement_deadline(
            received,
            request
                .get_ref()
                .statement_timeout_ms
                .map(coordinode_core::txn::command::StatementTimeout::from_millis),
            transport_deadline,
        );
        // Held until the call ends, a causal wait and a statement passed to
        // the leader included. With none free the call waits for one within
        // its time, holding no thread, and gives its place up if the client
        // goes away; one past the waiting places too did not run.
        let mut slot = self
            .executor
            .command_slots()
            .claim()
            .ok_or_else(|| db_error_to_status(DatabaseError::MemberBusy))?
            .slot(deadline)
            .await
            .map_err(|failed| {
                db_error_to_status(match failed.end() {
                    coordinode_session::SlotWaitEnd::TimedOut => {
                        DatabaseError::Budget(coordinode_core::budget::BudgetStop::Deadline)
                    }
                    coordinode_session::SlotWaitEnd::Stopped => {
                        DatabaseError::Budget(coordinode_core::budget::BudgetStop::Cancelled)
                    }
                    coordinode_session::SlotWaitEnd::Closed => DatabaseError::MemberBusy,
                })
            })?;
        let mut source_ctx = extract_source_context(&request);
        // The call works in the namespace it names, and only there.
        let mut executor = self.bound(&request)?;
        let cancel = coordinode_core::budget::CancelFlag::new();
        let _cancel_on_drop = CancelOnDrop(cancel.clone());
        let mut req = request.into_inner();
        // The deadline, slot and namespace binding, apart from what the
        // transport did before the handler ran.
        #[cfg(feature = "stage-timing")]
        {
            coordinode_storage::stage_timing::record("grpc.prepare", received);
            marks.mark("prepared");
        }

        let start = std::time::Instant::now();

        // Resolve and check the settings, fence the read and wait for the
        // causal position. A statement that needs the leader runs there.
        // One handed back by its run is admitted again, in its slot and time.
        let mut requested = requested_from_proto(&req, deadline, &cancel)?;
        let mut handed_back = None;
        let (exec_result, admitted) = loop {
            #[cfg(feature = "stage-timing")]
            let admitting = std::time::Instant::now();
            let admission = executor
                .admit(
                    Submitted::new(&req.query, &|name| submitted_value(&req, name)),
                    &requested,
                    false,
                )
                .await
                .map_err(db_error_to_status)?;
            #[cfg(feature = "stage-timing")]
            {
                coordinode_storage::stage_timing::record("grpc.admit", admitting);
                marks.mark("admitted");
            }
            let admitted = match admission {
                Admission::Run(admitted) => admitted,
                Admission::Forward(leader_id) => {
                    return run_at(&executor, leader_id, req, &requested, source_ctx, start).await;
                }
                Admission::ForwardRead(forward) => {
                    let statement =
                        forwarded_read(&executor, &req, &requested, &forward, source_ctx.clone())?;
                    match executor.route(forward.to, statement).await {
                        Ok(answer) => {
                            return Ok(routed_response(answer, start, executor.history()));
                        }
                        // Proven not run there (unreachable, or no room for it):
                        // served here after all, with what is left of its wait,
                        // and never routed on.
                        Err(DatabaseError::PeerUnreachable { .. } | DatabaseError::MemberBusy) => {
                            let admitted = executor
                                .admit_unsent(
                                    Submitted::new(&req.query, &|name| submitted_value(&req, name)),
                                    &requested,
                                    &forward,
                                )
                                .await
                                .map_err(db_error_to_status)?;
                            requested.readiness = forward.readiness;
                            admitted
                        }
                        // The target's refusal, as far as one hop took it.
                        Err(e) => {
                            let mut status = db_error_to_status(e);
                            status.metadata_mut().insert(
                                HOPS_HEADER,
                                tonic::metadata::MetadataValue::from_static("1"),
                            );
                            return Err(status);
                        }
                    }
                }
            };

            #[cfg(feature = "stage-timing")]
            let executing = std::time::Instant::now();
            // The command slot goes with the statement and comes back with its
            // result, held to the end of the call.
            let work = match handed_back.take() {
                Some(work) => work,
                None if req.parameters.is_empty() => Work::Statement(None),
                None => Work::Statement(Some(convert_params(&req.parameters)?)),
            };
            #[cfg(feature = "stage-timing")]
            let timing = (marks, std::time::Instant::now());
            #[cfg(not(feature = "stage-timing"))]
            let timing = ();
            let in_place = executor.runs_in_place(&admitted);
            let carried = Box::new((slot, executor, req, work, source_ctx, admitted, timing));
            let to_pool = if in_place {
                // A read shaped as an exact index read takes its first step in
                // place on a task of its own: no thread is handed over, and
                // where it would block it steps aside, keeping its snapshot,
                // cancel switch and deadline. The call waits on it, so the client
                // leaving drops the call and throws the switch while the read
                // runs; the read keeps its slot until it has stopped, and one
                // cancelled before it starts does not start. A step that stops
                // before work it does not bound hands its rest, once, to the pool
                // below: the worker is free while the rest waits there.
                let (stepped, mut carried) = tokio::spawn(async move { run_in_place(carried) })
                    .await
                    .map_err(|e| Status::internal(format!("the statement's call was lost: {e}")))?;
                match stepped {
                    Ok(coordinode_embed::db::FirstStep::Rest(rest)) => {
                        carried.3 = Work::Rest(rest);
                        Err(carried)
                    }
                    Ok(coordinode_embed::db::FirstStep::Done(result)) => {
                        Ok((Ok(AdmittedRun::Done(result)), carried))
                    }
                    Err(e) => Ok((Err(e), carried)),
                }
            } else {
                Err(carried)
            };
            let (result, carried) = match to_pool {
                Ok(done) => done,
                // The admitted statement, or the rest of a read that stopped in
                // place, runs on the blocking pool, as a Session's does.
                Err(carried) => self.vacant.run(carried, deadline).await?,
            };
            // The slot is back with the rest and held to the end of the call,
            // through a run at the leader too.
            let work_back;
            let admitted;
            let timing_back;
            (
                slot,
                executor,
                req,
                work_back,
                source_ctx,
                admitted,
                timing_back,
            ) = *carried;
            #[cfg(feature = "stage-timing")]
            {
                marks = timing_back.0;
                coordinode_storage::stage_timing::record("grpc.execute", executing);
                marks.mark("executed");
            }
            #[cfg(not(feature = "stage-timing"))]
            let () = timing_back;
            match result {
                Ok(AdmittedRun::Done(result)) => break (result, admitted),
                Ok(AdmittedRun::AdmitAgain(())) => handed_back = Some(work_back),
                // The write came to a node that cannot replicate it. If we know
                // who leads, it runs there and its answer is ours: the client
                // never learns that leadership moved. Nothing was applied here,
                // so running it there is its first run, not a repeat.
                Err(e) => match leader_hint(&e) {
                    Some(leader_id) => {
                        return run_at(&executor, leader_id, req, &requested, source_ctx, start)
                            .await;
                    }
                    None => return Err(db_error_to_status(e)),
                },
            }
        };
        let _slot = slot;
        #[cfg(feature = "stage-timing")]
        let responding = std::time::Instant::now();
        let result_rows = exec_result.rows;
        let write_stats = exec_result.write_stats;
        let Admitted {
            served_by_leader,
            read_as_of_ts,
            history,
            ..
        } = *admitted;
        // A write reports its own entry, never the index the read fence
        // sampled, which does not cover it, and its own commit or the later
        // one that put in force a definition it answers with; a read what its
        // view saw.
        let receipt = super::causal::receipt(
            write_stats.commit_ts,
            write_stats.applied_index,
            write_stats.read_ts,
            history,
        );

        let duration_ms = start.elapsed().as_millis() as u64;

        // Convert executor rows → proto rows.
        // Determine columns from the first row (all rows share the same keys).
        let columns: Vec<String> = result_rows
            .first()
            .map(|r| r.keys().cloned().collect())
            .unwrap_or_default();

        let proto_rows: Vec<query::Row> = result_rows
            .iter()
            .map(|row| {
                let values = columns
                    .iter()
                    .map(|col| {
                        row.get(col)
                            .map(value_to_proto)
                            .unwrap_or(common::PropertyValue { value: None })
                    })
                    .collect();
                query::Row { values }
            })
            .collect();
        #[cfg(feature = "stage-timing")]
        {
            coordinode_storage::stage_timing::record("grpc.respond", responding);
            coordinode_storage::stage_timing::record("grpc.handler", start);
            marks.mark("responded");
        }

        #[cfg_attr(not(feature = "stage-timing"), expect(unused_mut))]
        let mut response = Response::new(query::ExecuteCypherResponse {
            columns,
            rows: proto_rows,
            stats: Some(query::QueryStats {
                nodes_created: write_stats.nodes_created as i64,
                nodes_deleted: write_stats.nodes_deleted as i64,
                edges_created: write_stats.edges_created as i64,
                edges_deleted: write_stats.edges_deleted as i64,
                properties_set: write_stats.properties_set as i64,
                execution_time_ms: duration_ms as i64,
                receipt: Some(super::causal::receipt_to_proto(receipt)),
                served_by_leader,
                // The version of what this statement wrote; zero for a read.
                commit_ts: write_stats.commit_ts.unwrap_or(0),
                read_as_of_ts,
            }),
        });
        // The handler's stages, for the transport layer to print with its
        // own interval when the call is slow.
        #[cfg(feature = "stage-timing")]
        response.extensions_mut().insert(marks);
        Ok(response)
    }

    async fn explain_cypher(
        &self,
        request: Request<query::ExplainCypherRequest>,
    ) -> Result<Response<query::ExplainCypherResponse>, Status> {
        let executor = self.bound(&request)?;
        let req = request.into_inner();

        // The plan ExecuteCypher would run, index selection and push-down
        // included, so what is explained is what executes.
        let (plan, suggest_result, stats) = super::blocking(|| {
            let db = executor.database().read();
            let stats = db.compute_stats();
            let plan = db.explain_plan(&req.query, stats.as_ref())?;
            let suggest = db.suggest_for(&plan, stats.as_ref());
            Ok::<_, coordinode_embed::DatabaseError>((plan, suggest, stats))
        })
        .map_err(db_error_to_status)?;
        let stats_ref = stats
            .as_ref()
            .map(|s| s as &dyn coordinode_core::graph::stats::StorageStats);

        let cost = coordinode_query::planner::estimate_cost_with_stats(&plan, stats_ref);

        let mut details = std::collections::HashMap::new();
        details.insert("explain".to_string(), suggest_result.explain);
        details.insert("cost".to_string(), format!("{:.0}", cost.cost));
        details.insert(
            "estimated_time_ms".to_string(),
            format!("{:.1}", cost.estimated_time_ms),
        );
        if !cost.hints.is_empty() {
            details.insert("hints".to_string(), cost.hints.join("; "));
        }

        // Include suggestions in response details
        if !suggest_result.suggestions.is_empty() {
            let suggestions_text: Vec<String> = suggest_result
                .suggestions
                .iter()
                .map(|s| s.to_string())
                .collect();
            details.insert("suggestions".to_string(), suggestions_text.join("\n"));
            details.insert(
                "suggestion_count".to_string(),
                suggest_result.suggestions.len().to_string(),
            );
        }

        Ok(Response::new(query::ExplainCypherResponse {
            plan: Some(query::QueryPlan {
                operator: "LogicalPlan".to_string(),
                details,
                children: vec![],
                estimated_rows: cost.estimated_rows,
            }),
        }))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub(crate) mod tests;
