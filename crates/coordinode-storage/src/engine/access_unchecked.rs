//! A store built without `tenancy` decides access by who can open its files:
//! it holds no grant catalog and checks no principal. A unit naming one, as
//! a store written by a build with the feature may carry in its log, applies
//! as any other; a grant-catalog command applies nothing.

use coordinode_core::access::{AccessRefusal, Grantee, PrincipalId};
use coordinode_core::txn::operation::LogPosition;
use coordinode_core::txn::proposal::{
    AccessChange, GranteeName, MetadataCommand, Mutation, RoleTarget,
};

use crate::engine::core::Deployment;
use crate::error::StorageResult;

/// What applying a unit decided: here always to apply it.
#[derive(Debug)]
pub(crate) enum Checked<'m> {
    /// The unit's operations, its principal left out.
    Unchecked(&'m [Mutation]),
}

impl<'m> Checked<'m> {
    /// The operations that apply, acting for no principal.
    pub(crate) fn applying(
        self,
    ) -> Result<(Option<&'m PrincipalId>, &'m [Mutation]), AccessRefusal> {
        match self {
            Self::Unchecked(m) => Ok((None, m)),
        }
    }
}

/// `mutations` with the principal it names, if any, left out.
///
/// # Errors
///
/// Never; the signature is the checked build's.
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn check_unit<'m>(
    _engine: &Deployment,
    mutations: &'m [Mutation],
) -> StorageResult<Checked<'m>> {
    Ok(Checked::Unchecked(match mutations.split_first() {
        Some((Mutation::Actor(_), rest)) => rest,
        _ => mutations,
    }))
}

/// Why the unit at `at` was applied as a refusal for its principal's
/// grants: never, as no principal is checked.
///
/// # Errors
///
/// Never; the signature is the checked build's.
#[allow(clippy::unnecessary_wraps)]
pub fn unit_refusal(
    _engine: &Deployment,
    _at: LogPosition,
) -> StorageResult<Option<AccessRefusal>> {
    Ok(None)
}

/// `change` as the catalog command that commits it, its namespaces resolved
/// by name now. This build keeps no roles, so a role resolves to none; the
/// command applies nothing either way.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn resolve_change(engine: &Deployment, change: AccessChange) -> StorageResult<MetadataCommand> {
    let namespace = |name: &str| crate::engine::metadata::namespace_by_name(engine, name);
    let grantee = |grantee: GranteeName| match grantee {
        GranteeName::Principal(principal) => Some(Grantee::Principal(principal)),
        GranteeName::Role { .. } => None,
    };
    let role = |home: &str| -> StorageResult<RoleTarget> {
        Ok(RoleTarget {
            home: namespace(home)?,
            role: None,
        })
    };
    Ok(match change {
        AccessChange::Grant {
            namespace: name,
            grantee: who,
            role,
        } => MetadataCommand::GrantAccess {
            namespace: namespace(&name)?,
            grantee: grantee(who),
            role,
        },
        AccessChange::Revoke {
            namespaces,
            grantee: who,
        } => MetadataCommand::RevokeAccess {
            namespaces: namespaces
                .iter()
                .map(|name| namespace(name))
                .collect::<StorageResult<_>>()?,
            grantee: grantee(who),
        },
        AccessChange::RevokeGrant {
            namespace: name,
            grantee: who,
            role,
        } => MetadataCommand::RevokeGrant {
            namespace: namespace(&name)?,
            grantee: grantee(who),
            role,
        },
        AccessChange::Transfer {
            namespace: name,
            role,
            from,
            to,
        } => MetadataCommand::TransferAccess {
            namespace: namespace(&name)?,
            role,
            from,
            to,
        },
        AccessChange::DeploymentRights {
            principal,
            create_namespace,
            admin,
        } => MetadataCommand::SetDeploymentRights {
            principal,
            create_namespace,
            admin,
        },
        AccessChange::CreateRole {
            home,
            name,
            eligible,
            holder,
        } => MetadataCommand::CreateRole {
            home: namespace(&home)?,
            name,
            eligible,
            holder,
        },
        AccessChange::DropRole { home, .. } => MetadataCommand::DropRole { role: role(&home)? },
        AccessChange::RoleEligible { home, eligible, .. } => MetadataCommand::SetRoleEligible {
            role: role(&home)?,
            eligible,
        },
        AccessChange::GrantRole { home, to, .. } => MetadataCommand::GrantRole {
            role: role(&home)?,
            to,
        },
        AccessChange::RevokeRole { home, from, .. } => MetadataCommand::RevokeRole {
            role: role(&home)?,
            from,
        },
        AccessChange::TransferRole { home, from, to, .. } => MetadataCommand::TransferRole {
            role: role(&home)?,
            from,
            to,
        },
    })
}

/// A grant-catalog command applies nothing; `None` for any other command.
///
/// # Errors
///
/// Never; the signature is the checked build's.
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn decide(
    _engine: &Deployment,
    command: &MetadataCommand,
    _commit_ts: u64,
) -> StorageResult<Option<Vec<Mutation>>> {
    Ok(matches!(
        command,
        MetadataCommand::GrantAccess { .. }
            | MetadataCommand::RevokeAccess { .. }
            | MetadataCommand::RevokeGrant { .. }
            | MetadataCommand::TransferAccess { .. }
            | MetadataCommand::SetDeploymentRights { .. }
            | MetadataCommand::CreateRole { .. }
            | MetadataCommand::DropRole { .. }
            | MetadataCommand::SetRoleEligible { .. }
            | MetadataCommand::GrantRole { .. }
            | MetadataCommand::RevokeRole { .. }
            | MetadataCommand::TransferRole { .. }
    )
    .then(Vec::new))
}
