//! Client operation identity on the wire: the reference a write carries, the
//! outcomes a client resolves, and `OperationService`, which enrolls issuers
//! and resolves, acknowledges and retires their operations.
//!
//! A call that changes operation records is decided by the group's log; one
//! reaching a member that does not lead is passed to the leader, as a Cypher
//! write is, so a client never has to know which member that is.

use coordinode_core::group::DeploymentId;
use coordinode_embed::DatabaseError;
use coordinode_embed::operation::{
    IssuerId, OperationDescriptor, OperationId, OperationOutcome, Resolve,
};
use tonic::{Code, Request, Response, Status};

use coordinode_core::txn::command::ActingContext;
use coordinode_embed::replication::routing::{RoutedOperationAnswer, RoutedOperationCall};

use super::cypher::db_error_to_status;
use super::error_details::{Reason, invalid_field, status_with_reason};
use super::statement::{StatementExecutor, leader_hint};
use crate::proto::operation as wire;
use coordinode_embed::replication::executor::run_operation;

/// The descriptor `reference` names, refusing a malformed one. `field` is the
/// request path of the reference, for the refusal.
pub(crate) fn descriptor_from_proto(
    field: &str,
    reference: &wire::OperationRef,
) -> Result<OperationDescriptor, Status> {
    Ok(OperationDescriptor {
        op: OperationId {
            issuer: issuer_from_proto(&format!("{field}.issuer"), &reference.issuer)?,
            incarnation: reference.incarnation,
            sequence: reference.sequence,
        },
        deployment: deployment_from_proto(&format!("{field}.deployment"), &reference.deployment)?,
    })
}

/// The descriptor of an optional reference.
pub(crate) fn optional_descriptor(
    field: &str,
    reference: Option<&wire::OperationRef>,
) -> Result<Option<OperationDescriptor>, Status> {
    reference
        .map(|reference| descriptor_from_proto(field, reference))
        .transpose()
}

/// The wire form of `descriptor`, as a client sends it.
#[cfg(test)]
pub(crate) fn descriptor_to_proto(descriptor: &OperationDescriptor) -> wire::OperationRef {
    wire::OperationRef {
        issuer: descriptor.op.issuer.0.to_vec(),
        incarnation: descriptor.op.incarnation,
        sequence: descriptor.op.sequence,
        deployment: descriptor.deployment.as_bytes().to_vec(),
    }
}

fn issuer_from_proto(field: &str, bytes: &[u8]) -> Result<IssuerId, Status> {
    <[u8; 16]>::try_from(bytes)
        .map(IssuerId)
        .map_err(|_| invalid_field(field, "an issuer is 16 bytes"))
}

fn deployment_from_proto(field: &str, bytes: &[u8]) -> Result<DeploymentId, Status> {
    DeploymentId::from_slice(bytes).ok_or_else(|| {
        invalid_field(
            field,
            "a deployment is 16 bytes: the one that enrolled the incarnation",
        )
    })
}

/// The wire state of `outcome`, and the commit timestamp of a committed one.
pub(crate) fn outcome_to_proto(outcome: OperationOutcome) -> (wire::OperationState, u64) {
    match outcome {
        OperationOutcome::Committed { commit_ts, .. } => {
            (wire::OperationState::Committed, commit_ts)
        }
        OperationOutcome::Aborted => (wire::OperationState::Aborted, 0),
        OperationOutcome::Unknown => (wire::OperationState::Unknown, 0),
        OperationOutcome::Retired => (wire::OperationState::Retired, 0),
    }
}

/// The status of a write refused because its operation is settled.
pub(crate) fn settled_status(
    message: String,
    outcome: OperationOutcome,
    intent_differs: bool,
) -> Status {
    settled_status_naming(message, outcome, intent_differs, Vec::new())
}

/// [`settled_status`] with `named` added to its metadata: what the settled
/// operation produced, for a client that lost the answer naming it.
pub(crate) fn settled_status_naming(
    message: String,
    outcome: OperationOutcome,
    intent_differs: bool,
    named: Vec<(&'static str, String)>,
) -> Status {
    let (state, commit_ts) = outcome_to_proto(outcome);
    let name = state
        .as_str_name()
        .trim_start_matches("OPERATION_STATE_")
        .to_string();
    let mut metadata = vec![
        ("outcome", name),
        ("intent_differs", intent_differs.to_string()),
    ];
    if state == wire::OperationState::Committed {
        metadata.push(("commit_ts", commit_ts.to_string()));
    }
    metadata.extend(named);
    status_with_reason(
        Code::FailedPrecondition,
        message,
        Reason::OperationSettled,
        metadata,
    )
}

/// The status of a reference naming another deployment.
pub(crate) fn foreign_status(message: String, deployment: DeploymentId) -> Status {
    status_with_reason(
        Code::InvalidArgument,
        message,
        Reason::ForeignOperation,
        [("deployment", deployment.to_string())],
    )
}

/// Enrolls issuers and resolves, acknowledges and retires their operations.
pub struct OperationServiceImpl {
    executor: StatementExecutor,
}

impl OperationServiceImpl {
    /// Serve over the database and consensus node `executor` runs statements
    /// against, so a call needing the leader goes where its statements go.
    pub fn new(executor: StatementExecutor) -> Self {
        Self { executor }
    }

    /// Who `request` acts as on the deployment's operation records: the
    /// verified principal, whose subject and trust scope own the issuer it
    /// enrolls or controls, checked on every operation control; or full
    /// trust where the deployment chose it explicitly. The namespace the
    /// request names, if any, is carried along and never opened.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required; `INVALID_ARGUMENT` for an unreadable namespace name.
    fn actor<T>(&self, request: &Request<T>) -> Result<ActingContext, Status> {
        let authenticated = self.executor.authenticate(request)?;
        // Operation records belong to the deployment: an issuer is owned by
        // the principal's subject and trust scope, and an outcome stays
        // resolvable by its descriptor after the namespace it wrote in is
        // dropped. No live namespace is needed or opened.
        let namespace = super::namespace::from_metadata(request.metadata())?;
        Ok(authenticated.acting_on_deployment(namespace.as_deref()))
    }

    /// Carry out `call` as `actor` here; one this member refuses because it
    /// does not lead goes to the leader over the routing service between
    /// members, acting for the same caller.
    async fn decided(
        &self,
        actor: &ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, Status> {
        // A copy for the leader: the local attempt consumes the call.
        let onward = call.clone();
        match super::blocking(|| run_operation(&self.executor.database().read(), actor, call)) {
            Ok(answer) => Ok(answer),
            Err(e) => match leader_hint(&e) {
                Some(leader) => {
                    let routed = match self.executor.router(leader) {
                        Ok(router) => router.operation(actor, onward).await,
                        Err(e) => Err(e),
                    };
                    routed.map_err(db_error_to_status)
                }
                None => Err(db_error_to_status(e)),
            },
        }
    }
}

/// An answer of a kind the call does not produce: a defect of the member
/// that sent it.
fn unexpected(answer: RoutedOperationAnswer) -> Status {
    Status::internal(format!(
        "unexpected answer to an operation call: {answer:?}"
    ))
}

#[tonic::async_trait]
impl wire::operation_service_server::OperationService for OperationServiceImpl {
    async fn enroll_issuer(
        &self,
        request: Request<wire::EnrollIssuerRequest>,
    ) -> Result<Response<wire::EnrollIssuerResponse>, Status> {
        let actor = self.actor(&request)?;
        let issuer = issuer_from_proto("issuer", &request.into_inner().issuer)?;
        match self
            .decided(&actor, RoutedOperationCall::Enroll(issuer))
            .await?
        {
            RoutedOperationAnswer::Enrolled {
                incarnation,
                next_sequence,
                deployment,
            } => Ok(Response::new(wire::EnrollIssuerResponse {
                incarnation,
                next_sequence,
                deployment: deployment.as_bytes().to_vec(),
            })),
            other => Err(unexpected(other)),
        }
    }

    async fn resume_issuer(
        &self,
        request: Request<wire::ResumeIssuerRequest>,
    ) -> Result<Response<wire::ResumeIssuerResponse>, Status> {
        let actor = self.actor(&request)?;
        let req = request.into_inner();
        let issuer = issuer_from_proto("issuer", &req.issuer)?;
        // Resumed by its owner only: a reissued credential of the same
        // principal resumes it, another principal cannot.
        let resumed = super::blocking(|| {
            self.executor.database().read().resume_issuer_as(
                &actor,
                issuer,
                req.incarnation,
                req.next_sequence,
            )
        })
        .map_err(|e| match e {
            // Closed or never enrolled: the client enrolls a new incarnation.
            DatabaseError::Other(message) => Status::failed_precondition(message),
            other => db_error_to_status(other),
        })?;
        Ok(Response::new(wire::ResumeIssuerResponse {
            next_sequence: resumed.next_sequence(),
            deployment: resumed.deployment().as_bytes().to_vec(),
        }))
    }

    async fn resolve_operation(
        &self,
        request: Request<wire::ResolveOperationRequest>,
    ) -> Result<Response<wire::ResolveOperationResponse>, Status> {
        let actor = self.actor(&request)?;
        let req = request.into_inner();
        let reference = req
            .operation
            .as_ref()
            .ok_or_else(|| invalid_field("operation", "the operation to resolve is required"))?;
        let descriptor = descriptor_from_proto("operation", reference)?;
        let resolve = if req.exclude {
            Resolve::Exclude
        } else {
            Resolve::Lookup
        };
        match self
            .decided(&actor, RoutedOperationCall::Resolve(descriptor, resolve))
            .await?
        {
            RoutedOperationAnswer::Outcome(outcome) => {
                let (state, commit_ts) = outcome_to_proto(outcome);
                Ok(Response::new(wire::ResolveOperationResponse {
                    state: state.into(),
                    commit_ts,
                }))
            }
            other => Err(unexpected(other)),
        }
    }

    async fn acknowledge_operations(
        &self,
        request: Request<wire::AcknowledgeOperationsRequest>,
    ) -> Result<Response<wire::AcknowledgeOperationsResponse>, Status> {
        let actor = self.actor(&request)?;
        let req = request.into_inner();
        let issuer = issuer_from_proto("issuer", &req.issuer)?;
        let deployment = deployment_from_proto("deployment", &req.deployment)?;
        let descriptors: Vec<OperationDescriptor> = req
            .sequences
            .iter()
            .map(|&sequence| OperationDescriptor {
                op: OperationId {
                    issuer,
                    incarnation: req.incarnation,
                    sequence,
                },
                deployment,
            })
            .collect();
        match self
            .decided(&actor, RoutedOperationCall::Acknowledge(descriptors))
            .await?
        {
            RoutedOperationAnswer::Done => {
                Ok(Response::new(wire::AcknowledgeOperationsResponse {}))
            }
            other => Err(unexpected(other)),
        }
    }

    async fn retire_operations(
        &self,
        request: Request<wire::RetireOperationsRequest>,
    ) -> Result<Response<wire::RetireOperationsResponse>, Status> {
        let actor = self.actor(&request)?;
        let req = request.into_inner();
        let bound = OperationDescriptor {
            op: OperationId {
                issuer: issuer_from_proto("issuer", &req.issuer)?,
                incarnation: req.incarnation,
                sequence: req.below,
            },
            deployment: deployment_from_proto("deployment", &req.deployment)?,
        };
        match self
            .decided(&actor, RoutedOperationCall::Retire(bound))
            .await?
        {
            RoutedOperationAnswer::Done => Ok(Response::new(wire::RetireOperationsResponse {})),
            other => Err(unexpected(other)),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
