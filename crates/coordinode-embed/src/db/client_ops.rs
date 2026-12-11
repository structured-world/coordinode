//! The host's surface of client operation identity: enrollment, lookup,
//! exclusion and retirement. See [`crate::operation`].

use coordinode_core::access::{AccessRefusal, MissingRight, PrincipalId};
use coordinode_core::group::DeploymentId;
use coordinode_core::txn::command::ActingContext;
use coordinode_core::txn::operation::{
    IntentDigest, IssuerId, OperationCommand, OperationDescriptor, OperationOutcome,
};
use coordinode_core::txn::proposal::{MetadataCommand, Mutation, ProposalError, RaftProposal};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::operations as records;

use super::{Database, DatabaseError};
use crate::operation::{OperationIssuer, Resolve};

/// Enrollments lost to another enrollment of the same issuer before one is
/// given up: each loss means another process enrolled it meanwhile.
const MAX_ENROLL_ATTEMPTS: u32 = 8;

impl Database {
    /// Enroll a new incarnation of `issuer`, closing every earlier one: a
    /// closed incarnation admits no new operation, and what it admitted
    /// stays resolvable. The returned issuer numbers this incarnation's
    /// writes from its first number.
    ///
    /// A host enrolls when it starts a logical client for the first time or
    /// cannot restore its allocation; a host that persisted it resumes with
    /// [`Self::resume_issuer`] instead, so its in-flight operations stay
    /// admissible.
    ///
    /// # Errors
    ///
    /// The enrollment could not be committed (not the leader, no quorum, a
    /// storage failure), or other enrollments of the same issuer won every
    /// attempt.
    pub fn enroll_issuer(&self, issuer: IssuerId) -> Result<OperationIssuer, DatabaseError> {
        self.enroll_issuer_as(&ActingContext::Trusted, issuer)
    }

    /// [`Self::enroll_issuer`] acting for `actor`: a principal's enrollment
    /// that creates the issuer makes it the principal's, and only its owner
    /// enrolls it again.
    ///
    /// # Errors
    ///
    /// As [`Self::enroll_issuer`]; [`DatabaseError::AccessRefused`] for an
    /// issuer another principal or the trusted host enrolled, with nothing
    /// changed and nothing told of whose it is.
    pub fn enroll_issuer_as(
        &self,
        actor: &ActingContext,
        issuer: IssuerId,
    ) -> Result<OperationIssuer, DatabaseError> {
        let principal = Self::acting_principal(actor)?;
        let deployment = self.found_deployment()?;
        for _ in 0..MAX_ENROLL_ATTEMPTS {
            let latest = records::incarnations(&self.engine, &issuer)?
                .last()
                .map_or(0, |(number, _)| *number);
            let incarnation = latest.checked_add(1).ok_or_else(|| {
                DatabaseError::Other("the issuer has used every incarnation".into())
            })?;
            self.propose_operation_as(
                principal.clone(),
                OperationCommand::Enroll {
                    issuer,
                    incarnation,
                    window: self.operation_admission_window.get(),
                },
            )?;
            if let Some(record) = records::incarnation_record(&self.engine, &issuer, incarnation)?
                && record.open
            {
                return Ok(OperationIssuer::new(
                    issuer,
                    incarnation,
                    record.retired_below,
                    deployment,
                ));
            }
        }
        Err(DatabaseError::Other(format!(
            "other enrollments of the issuer won {MAX_ENROLL_ATTEMPTS} attempts"
        )))
    }

    /// Resume `issuer`'s `incarnation` after a restart, numbering from
    /// `next_sequence` (what [`OperationIssuer::next_sequence`] returned
    /// before), or from the incarnation's retired prefix when that is
    /// higher.
    ///
    /// # Errors
    ///
    /// The incarnation was never enrolled here, or a later one closed it:
    /// it admits nothing new, and the host enrolls a new one.
    pub fn resume_issuer(
        &self,
        issuer: IssuerId,
        incarnation: u64,
        next_sequence: u64,
    ) -> Result<OperationIssuer, DatabaseError> {
        self.resume_issuer_as(&ActingContext::Trusted, issuer, incarnation, next_sequence)
    }

    /// [`Self::resume_issuer`] acting for `actor`, which resumes only an
    /// issuer it owns.
    ///
    /// # Errors
    ///
    /// As [`Self::resume_issuer`]; [`DatabaseError::AccessRefused`] for an
    /// issuer the principal does not own, whether it exists or not.
    pub fn resume_issuer_as(
        &self,
        actor: &ActingContext,
        issuer: IssuerId,
        incarnation: u64,
        next_sequence: u64,
    ) -> Result<OperationIssuer, DatabaseError> {
        let principal = Self::acting_principal(actor)?;
        self.check_owner(principal.as_ref(), &issuer)?;
        // A database that founded no domain issued no incarnation.
        let Some(deployment) = self.deployment()? else {
            return Err(DatabaseError::Other(format!(
                "incarnation {incarnation} of the issuer was never enrolled here"
            )));
        };
        match records::incarnation_record(&self.engine, &issuer, incarnation)? {
            Some(record) if record.open => Ok(OperationIssuer::new(
                issuer,
                incarnation,
                next_sequence.max(record.retired_below),
                deployment,
            )),
            Some(_) => Err(DatabaseError::Other(format!(
                "incarnation {incarnation} of the issuer is closed; enroll a new one"
            ))),
            None => Err(DatabaseError::Other(format!(
                "incarnation {incarnation} of the issuer was never enrolled here"
            ))),
        }
    }

    /// How the operation `descriptor` names stands. With
    /// [`Resolve::Exclude`], an operation nothing is recorded of is excluded
    /// through the log first, so the answer is final: committed, or aborted
    /// and never taking effect.
    ///
    /// A lookup reports what this member applied, which under a volatile
    /// write concern can still be lost with the unsynced end of the journal.
    /// [`Resolve::Exclude`] is decided by the group's log, refused on a
    /// member that is not the leader, and answers only once the outcome it
    /// reports, with the effects it travels with, is durable.
    ///
    /// # Errors
    ///
    /// The descriptor names another deployment, the exclusion could not be
    /// committed, or the journal could not be synced.
    pub fn resolve_operation(
        &self,
        descriptor: &OperationDescriptor,
        resolve: Resolve,
    ) -> Result<OperationOutcome, DatabaseError> {
        self.resolve_operation_as(&ActingContext::Trusted, descriptor, resolve)
    }

    /// [`Self::resolve_operation`] acting for `actor`, which resolves only
    /// an operation of an issuer it owns: nothing of another's outcome is
    /// told, and an exclusion of another's operation changes nothing.
    ///
    /// # Errors
    ///
    /// As [`Self::resolve_operation`]; [`DatabaseError::AccessRefused`] for
    /// an issuer the principal does not own.
    pub fn resolve_operation_as(
        &self,
        actor: &ActingContext,
        descriptor: &OperationDescriptor,
        resolve: Resolve,
    ) -> Result<OperationOutcome, DatabaseError> {
        let principal = Self::acting_principal(actor)?;
        self.check_deployment(descriptor)?;
        let op = descriptor.op;
        // Checked before anything is read out: the outcome is the owner's.
        self.check_owner(principal.as_ref(), &op.issuer)?;
        let outcome = records::operation_outcome(&self.engine, &op)?;
        if resolve == Resolve::Lookup {
            return Ok(outcome);
        }
        if outcome == OperationOutcome::Unknown {
            // A journaled commit: it syncs every entry before it as well.
            self.propose_operation_as(principal, OperationCommand::Exclude(op))?;
            return Ok(records::operation_outcome(&self.engine, &op)?);
        }
        // Recorded under a volatile concern, the outcome may not be durable
        // yet; the sync covers it and its effects, which share its entry.
        self.engine.sync_applied()?;
        Ok(outcome)
    }

    /// Release the records of the operations of `below`'s incarnation
    /// numbered below it, once the host no longer needs their outcomes: a
    /// later lookup of one reports it retired, and no attempt of one takes
    /// effect, numbers never used included.
    ///
    /// # Errors
    ///
    /// The descriptor names another deployment, or the retirement could not
    /// be committed.
    pub fn retire_operations(&self, below: &OperationDescriptor) -> Result<(), DatabaseError> {
        self.retire_operations_as(&ActingContext::Trusted, below)
    }

    /// [`Self::retire_operations`] acting for `actor`, which retires only
    /// operations of an issuer it owns.
    ///
    /// # Errors
    ///
    /// As [`Self::retire_operations`]; [`DatabaseError::AccessRefused`] for
    /// an issuer the principal does not own, with nothing retired.
    pub fn retire_operations_as(
        &self,
        actor: &ActingContext,
        below: &OperationDescriptor,
    ) -> Result<(), DatabaseError> {
        let principal = Self::acting_principal(actor)?;
        self.check_deployment(below)?;
        self.propose_operation_as(
            principal,
            OperationCommand::Retire {
                issuer: below.op.issuer,
                incarnation: below.op.incarnation,
                below: below.op.sequence,
            },
        )
    }

    /// Release the outcome of the operation `descriptor` names, once the host
    /// no longer needs it, without waiting for the numbers below it: a later
    /// lookup reports it retired, and no attempt of it takes effect. Only a
    /// settled operation (committed or aborted) is released; one nothing is
    /// recorded of stays as it is.
    ///
    /// # Errors
    ///
    /// The descriptor names another deployment, or the release could not be
    /// committed.
    pub fn acknowledge_operation(
        &self,
        descriptor: &OperationDescriptor,
    ) -> Result<(), DatabaseError> {
        self.acknowledge_operation_as(&ActingContext::Trusted, descriptor)
    }

    /// [`Self::acknowledge_operation`] acting for `actor`, which releases
    /// only an outcome of an issuer it owns.
    ///
    /// # Errors
    ///
    /// As [`Self::acknowledge_operation`]; [`DatabaseError::AccessRefused`]
    /// for an issuer the principal does not own, with nothing released.
    pub fn acknowledge_operation_as(
        &self,
        actor: &ActingContext,
        descriptor: &OperationDescriptor,
    ) -> Result<(), DatabaseError> {
        let principal = Self::acting_principal(actor)?;
        self.check_deployment(descriptor)?;
        self.propose_operation_as(principal, OperationCommand::Release(descriptor.op))
    }

    /// Refuse a principal that does not own `issuer`: one another principal
    /// enrolled, one the trusted host enrolled, and one that does not exist
    /// are refused alike. Nothing is refused to the trusted host. A read
    /// answers with this before it tells anything; a change is decided again
    /// where it applies.
    pub(crate) fn check_owner(
        &self,
        principal: Option<&PrincipalId>,
        issuer: &IssuerId,
    ) -> Result<(), DatabaseError> {
        let Some(principal) = principal else {
            return Ok(());
        };
        // Without `tenancy` no issuer has an owner, and no principal gets
        // this far.
        #[cfg(feature = "tenancy")]
        if records::issuer_owner(&self.engine, issuer)?.as_ref() == Some(principal) {
            return Ok(());
        }
        Err(DatabaseError::AccessRefused(AccessRefusal {
            principal: principal.clone(),
            missing: MissingRight::Issuer(*issuer),
        }))
    }

    /// Refuse a write carrying out `descriptor` that should not run: an
    /// attempt of it took effect already, it was excluded or retired, or it
    /// cannot be admitted now, or `principal` does not own its issuer. The
    /// binding decides again where the write applies; this answers a retry
    /// without running it.
    pub(crate) fn admit_operation(
        &self,
        principal: Option<&PrincipalId>,
        descriptor: &OperationDescriptor,
        intent: &IntentDigest,
    ) -> Result<(), DatabaseError> {
        self.check_deployment(descriptor)?;
        // Before the outcome is told: it is the issuer owner's.
        self.check_owner(principal, &descriptor.op.issuer)?;
        let op = descriptor.op;
        let incarnation = records::incarnation_record(&self.engine, &op.issuer, op.incarnation)?;
        let record = records::operation_record(&self.engine, &op)?;
        let outcome =
            coordinode_core::txn::operation::outcome_of(&op, incarnation.as_ref(), record.as_ref());
        let admissible = incarnation.is_some_and(|inc| {
            inc.open
                && op.sequence >= inc.retired_below
                && op.sequence - inc.retired_below < inc.window
        });
        if outcome == OperationOutcome::Unknown && admissible {
            return Ok(());
        }
        Err(DatabaseError::OperationSettled {
            op,
            outcome,
            intent_differs: record.is_some_and(|r| r.intent_differs(intent)),
        })
    }

    /// The deployment this database's operation records belong to, when it
    /// has one.
    pub(crate) fn deployment(
        &self,
    ) -> Result<Option<coordinode_core::group::DeploymentId>, DatabaseError> {
        Ok(coordinode_storage::engine::metadata::bound_deployment(
            &self.engine,
        )?)
    }

    /// Give the database its deployment identity before it issues its first
    /// descriptor, unless it has one: descriptors then name the domain they
    /// were issued in, and another database refuses them. A group formed
    /// around this store later keeps the identity, so its descriptors stay
    /// valid.
    pub(crate) fn found_deployment(&self) -> Result<DeploymentId, DatabaseError> {
        if let Some(id) = self.deployment()? {
            return Ok(id);
        }
        // The first recorded identity stands: a concurrent founding (another
        // descriptor, or a first temporal commit) loses, and all read back
        // the one recorded.
        self.propose_mutation(Mutation::Command(MetadataCommand::RecordDeployment {
            id: coordinode_storage::engine::metadata::founding_candidate(&self.engine)?,
        }))?;
        self.deployment()?
            .ok_or_else(|| DatabaseError::Other("the deployment identity was not recorded".into()))
    }

    /// Refuse a descriptor that does not name this database's domain. A
    /// database that founded none issued no descriptor, so it refuses every
    /// one.
    fn check_deployment(&self, descriptor: &OperationDescriptor) -> Result<(), DatabaseError> {
        if self.deployment()? == Some(descriptor.deployment) {
            return Ok(());
        }
        Err(DatabaseError::ForeignOperation {
            descriptor: descriptor.deployment,
        })
    }

    /// Commit `command` through the write pipeline on its own, acting for
    /// `principal` when one is named: its issuer's ownership is decided where
    /// it applies.
    fn propose_operation_as(
        &self,
        principal: Option<PrincipalId>,
        command: OperationCommand,
    ) -> Result<(), DatabaseError> {
        let mut mutations = Vec::with_capacity(2);
        if let Some(principal) = principal {
            mutations.push(Mutation::Actor(principal));
        }
        mutations.push(Mutation::Operation(command));
        self.propose_mutations(mutations)
    }

    /// Commit the command `mutation` through the write pipeline on its own.
    pub(super) fn propose_mutation(&self, mutation: Mutation) -> Result<(), DatabaseError> {
        self.propose_mutations(vec![mutation])
    }

    /// Commit `mutations` as one unit through the write pipeline.
    ///
    /// A change of the mutable catalog that names no existing namespace (a
    /// creation, a principal's deployment rights) and that the log left out
    /// for being ordered below a later change applied nothing: it is proposed
    /// again at a fresh timestamp, as a new proposal, and decided again with
    /// its principal's rights where it then applies. Each such refusal means
    /// another catalog change was accepted meanwhile. A change acting on
    /// named namespaces is refused as a conflict instead: proposing it again
    /// by name could reach a namespace created under the name since.
    pub(super) fn propose_mutations(&self, mutations: Vec<Mutation>) -> Result<(), DatabaseError> {
        let mut proposal = RaftProposal {
            id: self.proposal_id_gen.next(),
            mutations,
            commit_ts: Timestamp::from_raw(0),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: true,
        };
        loop {
            match self.propose_once(&mut proposal) {
                Err(ProposalError::CatalogBehind) => {
                    let renamed = proposal.mutations.iter().any(
                        |m| matches!(m, Mutation::Command(c) if !c.target_namespaces().is_empty()),
                    );
                    if renamed {
                        return Err(DatabaseError::TransactionConflict {
                            transaction: None,
                            message: ProposalError::CatalogBehind.to_string(),
                        });
                    }
                    // A new proposal: the log's deduplication keeps the
                    // skipped one's answer under its id.
                    proposal.id = self.proposal_id_gen.next();
                }
                other => {
                    return other.map_err(|e| match e {
                        ProposalError::NotLeader { leader_id } => {
                            DatabaseError::NotLeader { leader_id }
                        }
                        ProposalError::Mismatched(m) => DatabaseError::Mismatched(m),
                        ProposalError::AccessRefused(refusal) => {
                            DatabaseError::AccessRefused(refusal)
                        }
                        ProposalError::NamespaceDropped(namespace) => {
                            DatabaseError::UnknownNamespace(format!("#{}", namespace.as_raw()))
                        }
                        other => DatabaseError::Other(format!("operation record: {other}")),
                    });
                }
            }
        }
    }

    /// Hand `proposal` to the pipeline at a fresh commit timestamp and wait
    /// for its answer.
    fn propose_once(&self, proposal: &mut RaftProposal) -> Result<(), ProposalError> {
        // Held as not yet logged until the entry is handed over, so no
        // closed bound passes over it meanwhile.
        let (commit_ts, held) = self
            .engine
            .pending_commits()
            .obligate(|| self.oracle.next().as_raw());
        proposal.commit_ts = Timestamp::from_raw(commit_ts);
        // The proposal carries the whole command.
        held.seal(proposal.id);
        self.pipeline.propose_and_wait(proposal).map(drop)
    }
}

// Issuer ownership by principals: only built with `tenancy`.
#[cfg(all(test, feature = "tenancy"))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
