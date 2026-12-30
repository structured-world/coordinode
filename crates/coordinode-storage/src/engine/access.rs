//! The grants a unit's principal holds, read where the unit applies.
//!
//! A unit that names an acting principal is checked against the grant
//! catalog the log has produced up to that unit, as one step with applying
//! it: every member applies the same log, so every member reaches the same
//! verdict. A unit whose principal lacks a right it needs applies as a
//! refusal that changes nothing. A unit with no principal is the store's own
//! work or a write of an explicitly trusted caller and is not checked here.

use coordinode_core::access::{
    AccessRefusal, DEPLOYMENT_RIGHTS_PREFIX, DeploymentRights, GrantRecord, Grantee, MissingRight,
    NamespaceRole, PRINCIPAL_GRANT_PREFIX, PrincipalId, ROLE_ALLOCATOR_KEY, ROLE_GRANT_PREFIX,
    RoleId, RoleRecord, decode_deployment_rights_key, decode_grant_key, decode_held_role_key,
    decode_role_holder_key, deployment_rights_key, grant_key, held_role_key, held_roles_prefix,
    namespace_grants_prefix, role_holder_key, role_holders_prefix, role_name_key, role_record_key,
};
use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::operation::LogPosition;
use coordinode_core::txn::proposal::{
    AccessChange, GranteeName, MetadataCommand, Mutation, PartitionId, RoleTarget,
};

use crate::engine::core::Deployment;
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

/// What checking a unit's principal decided.
#[derive(Debug)]
pub(crate) enum Checked<'m> {
    /// The unit names no principal: it applies as it is.
    Unchecked(&'m [Mutation]),
    /// The principal holds every right the unit needs: these operations,
    /// the principal left out, apply, decided on its behalf.
    Granted {
        /// The principal the unit acts for.
        principal: &'m PrincipalId,
        /// The unit's other operations.
        rest: &'m [Mutation],
    },
    /// The principal lacks a right: nothing of the unit applies.
    Refused(AccessRefusal),
}

impl<'m> Checked<'m> {
    /// The operations that apply and the principal they act for, or the
    /// refusal.
    pub(crate) fn applying(
        self,
    ) -> Result<(Option<&'m PrincipalId>, &'m [Mutation]), AccessRefusal> {
        match self {
            Self::Unchecked(m) => Ok((None, m)),
            Self::Granted { principal, rest } => Ok((Some(principal), rest)),
            Self::Refused(refusal) => Err(refusal),
        }
    }
}

/// Check `mutations` against the grants `engine` holds now.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub(crate) fn check_unit<'m>(
    engine: &Deployment,
    mutations: &'m [Mutation],
) -> StorageResult<Checked<'m>> {
    let Some((Mutation::Actor(principal), rest)) = mutations.split_first() else {
        return Ok(Checked::Unchecked(mutations));
    };
    let rights = deployment_rights(engine, principal)?;
    if rights.admin {
        return Ok(Checked::Granted { principal, rest });
    }
    for need in needs(engine, principal, rest)? {
        let held = match &need {
            MissingRight::Namespace { namespace, role } => {
                effective_role(engine, principal, *namespace)?.is_some_and(|held| held >= *role)
            }
            MissingRight::CreateNamespace => rights.create_namespace,
            MissingRight::DeploymentAdmin => false,
            // Never a namespace need: an issuer's ownership is decided with
            // the unit's operation command, apart from its rights.
            MissingRight::Issuer(_) => true,
        };
        if !held {
            return Ok(Checked::Refused(AccessRefusal {
                principal: principal.clone(),
                missing: need,
            }));
        }
    }
    Ok(Checked::Granted { principal, rest })
}

/// The rights `mutations`, acting for `principal`, need: each namespace once
/// at the highest role any of its operations needs, in the order first
/// needed.
fn needs(
    engine: &Deployment,
    principal: &PrincipalId,
    mutations: &[Mutation],
) -> StorageResult<Vec<MissingRight>> {
    let mut out: Vec<MissingRight> = Vec::new();
    let mut add = |need: MissingRight| match (&need, out.iter_mut().find(|n| same_scope(n, &need)))
    {
        (
            MissingRight::Namespace { role, .. },
            Some(MissingRight::Namespace { role: held, .. }),
        ) => {
            *held = (*held).max(*role);
        }
        (_, Some(_)) => {}
        (_, None) => out.push(need),
    };
    let mut namespace: Option<NamespaceId> = None;
    // A write of a namespace's data names the namespace before it; one with
    // no marker before it is refused by the apply as unscoped.
    let on = |namespace: Option<NamespaceId>, role| {
        namespace.map_or(MissingRight::DeploymentAdmin, |namespace| {
            MissingRight::Namespace { namespace, role }
        })
    };
    for mutation in mutations {
        match mutation {
            Mutation::Namespace(id) => namespace = Some(*id),
            Mutation::Put { partition, .. }
            | Mutation::Delete { partition, .. }
            | Mutation::Merge { partition, .. }
            | Mutation::RemoveRange { partition, .. } => add(match partition {
                // The deployment's own records are no tenant's to write.
                p if p.is_deployment() => MissingRight::DeploymentAdmin,
                // Label, index and constraint definitions.
                PartitionId::Schema => on(namespace, NamespaceRole::Admin),
                _ => on(namespace, NamespaceRole::Writer),
            }),
            Mutation::Command(command) => {
                for need in command_needs(engine, principal, command, namespace)? {
                    add(need);
                }
            }
            // A table's row is data like a node's. Index maintenance and the
            // meaning of the unit's rows go with the rows a writer writes.
            Mutation::TableRow { .. } | Mutation::Derive(_) | Mutation::Effects(_) => {
                add(on(namespace, NamespaceRole::Writer));
            }
            // Ownership of the operation is the issuer's, checked apart.
            Mutation::Operation(_) | Mutation::Actor(_) => {}
        }
    }
    Ok(out)
}

/// Whether two needs are of the same scope: the same namespace, or the same
/// deployment right.
fn same_scope(a: &MissingRight, b: &MissingRight) -> bool {
    match (a, b) {
        (
            MissingRight::Namespace { namespace: x, .. },
            MissingRight::Namespace { namespace: y, .. },
        ) => x == y,
        _ => a == b,
    }
}

/// The rights a metadata command acting for `principal` needs, under the
/// namespace marker `namespace`.
fn command_needs(
    engine: &Deployment,
    principal: &PrincipalId,
    command: &MetadataCommand,
    namespace: Option<NamespaceId>,
) -> StorageResult<Vec<MissingRight>> {
    let on = |role| {
        namespace.map_or(MissingRight::DeploymentAdmin, |namespace| {
            MissingRight::Namespace { namespace, role }
        })
    };
    // A namespace the command acts on: its admin while it is live, or the
    // deployment's admin otherwise, so a refusal does not tell a caller
    // without rights whether it exists.
    let admin_of = |namespace: Option<NamespaceId>| -> StorageResult<MissingRight> {
        Ok(match live(engine, namespace)? {
            Some(namespace) => MissingRight::Namespace {
                namespace,
                role: NamespaceRole::Admin,
            },
            None => MissingRight::DeploymentAdmin,
        })
    };
    Ok(match command {
        // Names a write introduces: its properties', labels' and types'.
        MetadataCommand::RegisterFields { .. }
        | MetadataCommand::AdoptFields { .. }
        | MetadataCommand::RegisterNames { .. } => vec![on(NamespaceRole::Writer)],
        MetadataCommand::CreateNamespace { .. } => vec![MissingRight::CreateNamespace],
        MetadataCommand::DropNamespace { namespace }
        | MetadataCommand::SetNamespaceStorage { namespace, .. } => {
            vec![admin_of(Some(*namespace))?]
        }
        // A role's grant on a namespace is that namespace's admin's to give;
        // it gives no say over who holds the role.
        MetadataCommand::TransferAccess { namespace, .. }
        | MetadataCommand::GrantAccess { namespace, .. }
        | MetadataCommand::RevokeGrant { namespace, .. } => vec![admin_of(*namespace)?],
        MetadataCommand::RevokeAccess { namespaces, .. } => namespaces
            .iter()
            .map(|namespace| admin_of(*namespace))
            .collect::<StorageResult<_>>()?,
        MetadataCommand::SetDeploymentRights { .. } => vec![MissingRight::DeploymentAdmin],
        // Who may hold a role is its home namespace's admin's alone.
        MetadataCommand::CreateRole { home, .. } => vec![admin_of(*home)?],
        MetadataCommand::DropRole { role }
        | MetadataCommand::SetRoleEligible { role, .. }
        | MetadataCommand::GrantRole { role, .. } => vec![admin_of(role.home)?],
        // A holder gives its role up without anyone's leave.
        MetadataCommand::RevokeRole { role, from } => {
            if from == principal {
                Vec::new()
            } else {
                vec![admin_of(role.home)?]
            }
        }
        // A principal of an exclusive role's eligible set takes the role for
        // itself; whether the holder it names still holds it is decided as
        // the transfer applies. Anyone else needs the home's admin.
        MetadataCommand::TransferRole { role, to, .. } => {
            let eligible_self = to == principal
                && live_role(engine, role)?.is_some_and(|(_, record)| {
                    record
                        .eligible
                        .as_ref()
                        .is_some_and(|eligible| eligible.contains(principal))
                });
            if eligible_self {
                Vec::new()
            } else {
                vec![admin_of(role.home)?]
            }
        }
        // The store's own bookkeeping: proposed by the store, with no
        // principal.
        MetadataCommand::GrantNodeLease { .. }
        | MetadataCommand::RecordGroupPair { .. }
        | MetadataCommand::RecordDeployment { .. }
        | MetadataCommand::ConditionalRegistryWrite { .. } => vec![MissingRight::DeploymentAdmin],
    })
}

/// The live role called `name` in the live namespace called `home`, with
/// its record.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn role_by_name(
    engine: &Deployment,
    home: &str,
    name: &str,
) -> StorageResult<Option<(RoleId, RoleRecord)>> {
    let Some(home) = crate::engine::metadata::namespace_by_name(engine, home)? else {
        return Ok(None);
    };
    let Some(id) = role_in(engine, home, name)? else {
        return Ok(None);
    };
    let record = role_record(engine, id)?.ok_or_else(|| {
        StorageError::Serialization(format!("role {name:?} is named without a record"))
    })?;
    Ok(Some((id, record)))
}

/// The catalog's record of `role`, if it has one.
///
/// # Errors
///
/// The record does not decode.
pub fn role_record(engine: &Deployment, role: RoleId) -> StorageResult<Option<RoleRecord>> {
    engine
        .system_get(Partition::Deployment, &role_record_key(role))?
        .map(|bytes| {
            RoleRecord::decode(&bytes).ok_or_else(|| {
                StorageError::Serialization(format!(
                    "the record of role {} does not decode",
                    role.as_raw()
                ))
            })
        })
        .transpose()
}

/// Every principal holding `role`, in key order.
///
/// # Errors
///
/// A holder record does not decode.
pub fn role_holders(engine: &Deployment, role: RoleId) -> StorageResult<Vec<PrincipalId>> {
    let mut out = Vec::new();
    for guard in engine.system_prefix_scan(Partition::Deployment, &role_holders_prefix(role))? {
        let (key, _) = guard.into_inner()?;
        let (_, principal) = decode_role_holder_key(&key).ok_or_else(|| {
            StorageError::Serialization("a role holder record does not decode".into())
        })?;
        out.push(principal);
    }
    Ok(out)
}

/// The highest role `principal` holds on `namespace`: its own grant, or the
/// grant of a role it holds. `None` when it holds none.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn effective_role(
    engine: &Deployment,
    principal: &PrincipalId,
    namespace: NamespaceId,
) -> StorageResult<Option<NamespaceRole>> {
    let mut best =
        grant(engine, namespace, &Grantee::Principal(principal.clone()))?.map(|grant| grant.role);
    if best == Some(NamespaceRole::Admin) {
        return Ok(best);
    }
    for guard in engine.system_prefix_scan(Partition::Deployment, &held_roles_prefix(principal))? {
        let (key, _) = guard.into_inner()?;
        let role = decode_held_role_key(principal, &key).ok_or_else(|| {
            StorageError::Serialization("a held-role record of the catalog does not decode".into())
        })?;
        if let Some(grant) = grant(engine, namespace, &Grantee::Role(role))? {
            best = best.max(Some(grant.role));
        }
    }
    Ok(best)
}

/// Every grant on `namespace`: principals' and roles', each with its
/// record, principals first.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn namespace_grants(
    engine: &Deployment,
    namespace: NamespaceId,
) -> StorageResult<Vec<(Grantee, GrantRecord)>> {
    let mut out = Vec::new();
    for kind in [PRINCIPAL_GRANT_PREFIX, ROLE_GRANT_PREFIX] {
        let prefix = namespace_grants_prefix(kind, namespace);
        for guard in engine.system_prefix_scan(Partition::Deployment, &prefix)? {
            let (key, value) = guard.into_inner()?;
            let (_, grantee) = decode_grant_key(&key).ok_or_else(|| {
                StorageError::Serialization("a grant key of the catalog does not decode".into())
            })?;
            let record = GrantRecord::decode(&value).ok_or_else(|| {
                StorageError::Serialization(format!("the grant of {grantee:?} does not decode"))
            })?;
            out.push((grantee, record));
        }
    }
    Ok(out)
}

/// Every principal holding the whole-deployment admin right, with its
/// record: empty when none is issued.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn deployment_admins(
    engine: &Deployment,
) -> StorageResult<Vec<(PrincipalId, DeploymentRights)>> {
    let mut out = Vec::new();
    for guard in engine.system_prefix_scan(Partition::Deployment, DEPLOYMENT_RIGHTS_PREFIX)? {
        let (key, value) = guard.into_inner()?;
        let principal = decode_deployment_rights_key(&key).ok_or_else(|| {
            StorageError::Serialization("a deployment-rights key does not decode".into())
        })?;
        let rights = DeploymentRights::decode(&value).ok_or_else(|| {
            StorageError::Serialization(format!(
                "the deployment rights of {principal:?} do not decode"
            ))
        })?;
        if rights.admin {
            out.push((principal, rights));
        }
    }
    Ok(out)
}

/// Whether `principal` may read `namespace` by the catalog `engine` holds
/// now: a deployment admin, or a principal holding at least reader there.
/// The refusal names the reader role it lacks.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn may_read(
    engine: &Deployment,
    principal: &PrincipalId,
    namespace: NamespaceId,
) -> StorageResult<Result<(), AccessRefusal>> {
    if deployment_rights(engine, principal)?.admin
        || effective_role(engine, principal, namespace)?.is_some()
    {
        return Ok(Ok(()));
    }
    Ok(Err(AccessRefusal {
        principal: principal.clone(),
        missing: MissingRight::Namespace {
            namespace,
            role: NamespaceRole::Reader,
        },
    }))
}

/// `grantee`'s grant on `namespace`, if it holds one.
///
/// # Errors
///
/// The record does not decode.
pub fn grant(
    engine: &Deployment,
    namespace: NamespaceId,
    grantee: &Grantee,
) -> StorageResult<Option<GrantRecord>> {
    engine
        .system_get(Partition::Deployment, &grant_key(namespace, grantee))?
        .map(|bytes| {
            GrantRecord::decode(&bytes).ok_or_else(|| {
                StorageError::Serialization(format!(
                    "the grant of {grantee:?} on {namespace} does not decode"
                ))
            })
        })
        .transpose()
}

/// `principal`'s rights over the whole deployment; none when it holds no
/// record.
///
/// # Errors
///
/// The record does not decode.
pub fn deployment_rights(
    engine: &Deployment,
    principal: &PrincipalId,
) -> StorageResult<DeploymentRights> {
    match engine.system_get(Partition::Deployment, &deployment_rights_key(principal))? {
        None => Ok(DeploymentRights::default()),
        Some(bytes) => DeploymentRights::decode(&bytes).ok_or_else(|| {
            StorageError::Serialization(format!(
                "the deployment rights of {principal:?} do not decode"
            ))
        }),
    }
}

fn put(key: Vec<u8>, value: Vec<u8>) -> Mutation {
    Mutation::Put {
        partition: PartitionId::Deployment,
        key,
        value,
    }
}

fn delete(key: Vec<u8>) -> Mutation {
    Mutation::Delete {
        partition: PartitionId::Deployment,
        key,
    }
}

/// The grantee a statement names, resolved against the catalog now: `None`
/// for a role that is not live.
fn resolve_grantee(engine: &Deployment, grantee: GranteeName) -> StorageResult<Option<Grantee>> {
    Ok(match grantee {
        GranteeName::Principal(principal) => Some(Grantee::Principal(principal)),
        GranteeName::Role { home, name } => {
            role_by_name(engine, &home, &name)?.map(|(id, _)| Grantee::Role(id))
        }
    })
}

/// The role a statement names by its home's name and its own, resolved
/// against the catalog now.
fn resolve_role(engine: &Deployment, home: &str, name: &str) -> StorageResult<RoleTarget> {
    let home = crate::engine::metadata::namespace_by_name(engine, home)?;
    let role = match home {
        Some(home) => role_in(engine, home, name)?,
        None => None,
    };
    Ok(RoleTarget { home, role })
}

/// The role called `name` in namespace `home`, live or not.
fn role_in(engine: &Deployment, home: NamespaceId, name: &str) -> StorageResult<Option<RoleId>> {
    engine
        .system_get(Partition::Deployment, &role_name_key(home, name))?
        .map(|bytes| {
            <[u8; 8]>::try_from(bytes.as_ref())
                .map(|raw| RoleId::from_raw(u64::from_be_bytes(raw)))
                .map_err(|_| {
                    StorageError::Serialization(format!(
                        "the role entry of {name:?} does not decode"
                    ))
                })
        })
        .transpose()
}

/// `change` as the catalog command that commits it, its names resolved to
/// the namespaces and roles live under them in the catalog `engine` holds
/// now: the command acts on those, and on nothing created under the same
/// names later. A name nothing live holds resolves to none, and the command
/// is refused where it applies, as for a target that is no longer live.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub fn resolve_change(engine: &Deployment, change: AccessChange) -> StorageResult<MetadataCommand> {
    let namespace = |name: &str| crate::engine::metadata::namespace_by_name(engine, name);
    Ok(match change {
        AccessChange::Grant {
            namespace: name,
            grantee,
            role,
        } => MetadataCommand::GrantAccess {
            namespace: namespace(&name)?,
            grantee: resolve_grantee(engine, grantee)?,
            role,
        },
        AccessChange::Revoke {
            namespaces,
            grantee,
        } => MetadataCommand::RevokeAccess {
            namespaces: namespaces
                .iter()
                .map(|name| namespace(name))
                .collect::<StorageResult<_>>()?,
            grantee: resolve_grantee(engine, grantee)?,
        },
        AccessChange::RevokeGrant {
            namespace: name,
            grantee,
            role,
        } => MetadataCommand::RevokeGrant {
            namespace: namespace(&name)?,
            grantee: resolve_grantee(engine, grantee)?,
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
        AccessChange::DropRole { home, name } => MetadataCommand::DropRole {
            role: resolve_role(engine, &home, &name)?,
        },
        AccessChange::RoleEligible {
            home,
            name,
            eligible,
        } => MetadataCommand::SetRoleEligible {
            role: resolve_role(engine, &home, &name)?,
            eligible,
        },
        AccessChange::GrantRole { home, name, to } => MetadataCommand::GrantRole {
            role: resolve_role(engine, &home, &name)?,
            to,
        },
        AccessChange::RevokeRole { home, name, from } => MetadataCommand::RevokeRole {
            role: resolve_role(engine, &home, &name)?,
            from,
        },
        AccessChange::TransferRole {
            home,
            name,
            from,
            to,
        } => MetadataCommand::TransferRole {
            role: resolve_role(engine, &home, &name)?,
            from,
            to,
        },
    })
}

/// `namespace` while it is live.
fn live(engine: &Deployment, namespace: Option<NamespaceId>) -> StorageResult<Option<NamespaceId>> {
    let Some(namespace) = namespace else {
        return Ok(None);
    };
    Ok(crate::engine::metadata::live_record(engine, namespace)?.map(|_| namespace))
}

/// The role `target` names, with its record, while it and its home are
/// live.
fn live_role(
    engine: &Deployment,
    target: &RoleTarget,
) -> StorageResult<Option<(RoleId, RoleRecord)>> {
    let Some(role) = target.role else {
        return Ok(None);
    };
    let Some(record) = role_record(engine, role)? else {
        return Ok(None);
    };
    Ok(live(engine, Some(record.home))?.map(|_| (role, record)))
}

/// `grantee` while it can hold a grant: a principal, or a live role.
fn live_grantee(engine: &Deployment, grantee: Option<&Grantee>) -> StorageResult<Option<Grantee>> {
    Ok(match grantee {
        None => None,
        Some(Grantee::Principal(principal)) => Some(Grantee::Principal(principal.clone())),
        Some(Grantee::Role(role)) => {
            let target = RoleTarget {
                home: None,
                role: Some(*role),
            };
            live_role(engine, &target)?.map(|(role, _)| Grantee::Role(role))
        }
    })
}

/// The effects of the grant-catalog command `command`, committing at
/// `commit_ts`, against the catalog `engine` holds now. An empty result is a
/// refusal: the command writes nothing. `None` for a command that is not a
/// grant-catalog command.
///
/// # Errors
///
/// A catalog record cannot be read or does not decode.
pub(crate) fn decide(
    engine: &Deployment,
    command: &MetadataCommand,
    commit_ts: u64,
) -> StorageResult<Option<Vec<Mutation>>> {
    let live = |namespace: &Option<NamespaceId>| live(engine, *namespace);
    let grantee_of = |grantee: &Option<Grantee>| live_grantee(engine, grantee.as_ref());
    Ok(Some(match command {
        MetadataCommand::GrantAccess {
            namespace,
            grantee,
            role,
        } => {
            let (Some(namespace), Some(grantee)) = (live(namespace)?, grantee_of(grantee)?) else {
                return Ok(Some(Vec::new()));
            };
            // Granting what is held already changes nothing: the grant keeps
            // the timestamp of the change that made it.
            if grant(engine, namespace, &grantee)?.is_some_and(|held| held.role == *role) {
                return Ok(Some(Vec::new()));
            }
            vec![put(
                grant_key(namespace, &grantee),
                GrantRecord {
                    role: *role,
                    changed_ts: commit_ts,
                }
                .encode(),
            )]
        }
        MetadataCommand::RevokeAccess {
            namespaces,
            grantee,
        } => decide_access_revocation(engine, namespaces, grantee.as_ref())?,
        MetadataCommand::RevokeGrant {
            namespace,
            grantee,
            role,
        } => {
            let (Some(namespace), Some(grantee)) = (live(namespace)?, grantee_of(grantee)?) else {
                return Ok(Some(Vec::new()));
            };
            // The level named is matched here, where the change applies: a
            // grant an earlier change already replaced with another level is
            // not the one this revocation names, and survives it.
            if !grant(engine, namespace, &grantee)?.is_some_and(|held| held.role == *role) {
                return Ok(Some(Vec::new()));
            }
            vec![delete(grant_key(namespace, &grantee))]
        }
        MetadataCommand::TransferAccess {
            namespace,
            role,
            from,
            to,
        } => {
            let Some(namespace) = live(namespace)? else {
                return Ok(Some(Vec::new()));
            };
            let from = Grantee::Principal(from.clone());
            if !grant(engine, namespace, &from)?.is_some_and(|held| held.role == *role) {
                return Ok(Some(Vec::new()));
            }
            let to = Grantee::Principal(to.clone());
            let received =
                grant(engine, namespace, &to)?.map_or(*role, |held| held.role.max(*role));
            vec![
                delete(grant_key(namespace, &from)),
                put(
                    grant_key(namespace, &to),
                    GrantRecord {
                        role: received,
                        changed_ts: commit_ts,
                    }
                    .encode(),
                ),
            ]
        }
        MetadataCommand::SetDeploymentRights {
            principal,
            create_namespace,
            admin,
        } => {
            let held = deployment_rights(engine, principal)?;
            let rights = DeploymentRights {
                create_namespace: create_namespace.unwrap_or(held.create_namespace),
                admin: admin.unwrap_or(held.admin),
                changed_ts: commit_ts,
            };
            if (rights.create_namespace, rights.admin) == (held.create_namespace, held.admin) {
                return Ok(Some(Vec::new()));
            }
            let key = deployment_rights_key(principal);
            if !rights.create_namespace && !rights.admin {
                vec![delete(key)]
            } else {
                vec![put(key, rights.encode())]
            }
        }
        MetadataCommand::CreateRole {
            home,
            name,
            eligible,
            holder,
        } => decide_role_creation(
            engine,
            *home,
            name,
            eligible.as_deref(),
            holder.as_ref(),
            commit_ts,
        )?,
        MetadataCommand::DropRole { role } => decide_role_drop(engine, role)?,
        MetadataCommand::SetRoleEligible { role, eligible } => {
            decide_role_eligible(engine, role, eligible, commit_ts)?
        }
        MetadataCommand::GrantRole { role, to } => decide_role_grant(engine, role, to, commit_ts)?,
        MetadataCommand::RevokeRole { role, from } => {
            decide_role_revocation(engine, role, from, commit_ts)?
        }
        MetadataCommand::TransferRole { role, from, to } => {
            decide_role_transfer(engine, role, from, to, commit_ts)?
        }
        _ => return Ok(None),
    }))
}

/// The effects of revoking every grant `grantee` holds in `namespaces`.
/// One namespace not live refuses the whole revocation: its rights go
/// together or not at all.
fn decide_access_revocation(
    engine: &Deployment,
    namespaces: &[Option<NamespaceId>],
    grantee: Option<&Grantee>,
) -> StorageResult<Vec<Mutation>> {
    let Some(grantee) = live_grantee(engine, grantee)? else {
        return Ok(Vec::new());
    };
    let mut effects = Vec::with_capacity(namespaces.len());
    for namespace in namespaces {
        let Some(namespace) = live(engine, *namespace)? else {
            return Ok(Vec::new());
        };
        if grant(engine, namespace, &grantee)?.is_some() {
            effects.push(delete(grant_key(namespace, &grantee)));
        }
    }
    Ok(effects)
}

/// The effects of dropping `target`: its record and name, its holders and
/// the grants it holds.
fn decide_role_drop(engine: &Deployment, target: &RoleTarget) -> StorageResult<Vec<Mutation>> {
    let Some((role, record)) = live_role(engine, target)? else {
        return Ok(Vec::new());
    };
    let mut effects = vec![
        delete(role_record_key(role)),
        delete(role_name_key(record.home, &record.name)),
    ];
    for holder in role_holders(engine, role)? {
        effects.push(delete(role_holder_key(role, &holder)));
        effects.push(delete(held_role_key(&holder, role)));
    }
    for guard in engine.system_prefix_scan(Partition::Deployment, ROLE_GRANT_PREFIX)? {
        let (key, _) = guard.into_inner()?;
        if matches!(decode_grant_key(&key), Some((_, Grantee::Role(r))) if r == role) {
            effects.push(delete(key.to_vec()));
        }
    }
    Ok(effects)
}

/// The effects of setting who is eligible to hold `target`, a role that
/// names its eligible principals: holders no longer eligible let go of it.
fn decide_role_eligible(
    engine: &Deployment,
    target: &RoleTarget,
    eligible: &[PrincipalId],
    commit_ts: u64,
) -> StorageResult<Vec<Mutation>> {
    let Some((role, record)) = live_role(engine, target)? else {
        return Ok(Vec::new());
    };
    if record.eligible.is_none() {
        return Ok(Vec::new());
    }
    let mut eligible = eligible.to_vec();
    eligible.sort();
    eligible.dedup();
    let mut effects = Vec::new();
    for holder in role_holders(engine, role)? {
        if !eligible.contains(&holder) {
            effects.push(delete(role_holder_key(role, &holder)));
            effects.push(delete(held_role_key(&holder, role)));
        }
    }
    effects.push(put(
        role_record_key(role),
        RoleRecord {
            eligible: Some(eligible),
            changed_ts: commit_ts,
            ..record
        }
        .encode(),
    ));
    Ok(effects)
}

/// The effects of granting `target` to `to`: refused when `to` holds it
/// already, or when the role names its eligible principals and is held or
/// `to` is not among them.
fn decide_role_grant(
    engine: &Deployment,
    target: &RoleTarget,
    to: &PrincipalId,
    commit_ts: u64,
) -> StorageResult<Vec<Mutation>> {
    let Some((role, record)) = live_role(engine, target)? else {
        return Ok(Vec::new());
    };
    let holders = role_holders(engine, role)?;
    if holders.contains(to) {
        return Ok(Vec::new());
    }
    if let Some(eligible) = &record.eligible
        && (!holders.is_empty() || !eligible.contains(to))
    {
        return Ok(Vec::new());
    }
    Ok(hold(role, record, to, commit_ts))
}

/// The effects of revoking `target` from its holder `from`.
fn decide_role_revocation(
    engine: &Deployment,
    target: &RoleTarget,
    from: &PrincipalId,
    commit_ts: u64,
) -> StorageResult<Vec<Mutation>> {
    let Some((role, record)) = live_role(engine, target)? else {
        return Ok(Vec::new());
    };
    if !role_holders(engine, role)?.contains(from) {
        return Ok(Vec::new());
    }
    Ok(vec![
        delete(role_holder_key(role, from)),
        delete(held_role_key(from, role)),
        put(
            role_record_key(role),
            RoleRecord {
                changed_ts: commit_ts,
                ..record
            }
            .encode(),
        ),
    ])
}

/// The effects of handing `target` from its holder `from` to `to`.
fn decide_role_transfer(
    engine: &Deployment,
    target: &RoleTarget,
    from: &PrincipalId,
    to: &PrincipalId,
    commit_ts: u64,
) -> StorageResult<Vec<Mutation>> {
    let Some((role, record)) = live_role(engine, target)? else {
        return Ok(Vec::new());
    };
    let holders = role_holders(engine, role)?;
    // A transfer to the holder it names is not a change: a repeat after an
    // uncertain outcome finds itself the holder already.
    if from == to
        || !holders.contains(from)
        || holders.contains(to)
        || record
            .eligible
            .as_ref()
            .is_some_and(|eligible| !eligible.contains(to))
    {
        return Ok(Vec::new());
    }
    let mut effects = vec![
        delete(role_holder_key(role, from)),
        delete(held_role_key(from, role)),
    ];
    effects.extend(hold(role, record, to, commit_ts));
    Ok(effects)
}

/// The records making `to` a holder of `role` at `commit_ts`.
fn hold(role: RoleId, record: RoleRecord, to: &PrincipalId, commit_ts: u64) -> Vec<Mutation> {
    let since = commit_ts.to_be_bytes().to_vec();
    vec![
        put(role_holder_key(role, to), since.clone()),
        put(held_role_key(to, role), since),
        put(
            role_record_key(role),
            RoleRecord {
                changed_ts: commit_ts,
                ..record
            }
            .encode(),
        ),
    ]
}

/// The records creating the role `name` in `home`, while `home` is live.
fn decide_role_creation(
    engine: &Deployment,
    home: Option<NamespaceId>,
    name: &str,
    eligible: Option<&[PrincipalId]>,
    holder: Option<&PrincipalId>,
    commit_ts: u64,
) -> StorageResult<Vec<Mutation>> {
    let Some(home_id) = live(engine, home)? else {
        return Ok(Vec::new());
    };
    if coordinode_core::namespace::validate_namespace_name(name).is_err()
        || role_in(engine, home_id, name)?.is_some()
    {
        return Ok(Vec::new());
    }
    let eligible = eligible.map(|eligible| {
        let mut eligible = eligible.to_vec();
        eligible.sort();
        eligible.dedup();
        eligible
    });
    // An exclusive role has exactly one holder, out of its eligible set.
    if let Some(eligible) = &eligible
        && !holder.is_some_and(|holder| eligible.contains(holder))
    {
        return Ok(Vec::new());
    }
    let next = match engine.system_get(Partition::Deployment, ROLE_ALLOCATOR_KEY)? {
        None => 1,
        Some(bytes) => <[u8; 8]>::try_from(bytes.as_ref())
            .map(u64::from_be_bytes)
            .map_err(|_| {
                StorageError::Serialization("the role allocator does not decode".into())
            })?,
    };
    let Some(after) = next.checked_add(1) else {
        tracing::warn!(name, "role creation refused: the ids are exhausted");
        return Ok(Vec::new());
    };
    let role = RoleId::from_raw(next);
    let record = RoleRecord {
        name: name.to_owned(),
        home: home_id,
        eligible,
        changed_ts: commit_ts,
    };
    let mut effects = vec![
        put(ROLE_ALLOCATOR_KEY.to_vec(), after.to_be_bytes().to_vec()),
        put(role_name_key(home_id, name), next.to_be_bytes().to_vec()),
    ];
    match holder {
        Some(holder) => effects.extend(hold(role, record, holder, commit_ts)),
        None => effects.push(put(role_record_key(role), record.encode())),
    }
    Ok(effects)
}

/// The admin grant a namespace's creator receives on it, in the same change
/// that creates it.
pub(crate) fn creator_grant(
    namespace: NamespaceId,
    creator: &PrincipalId,
    commit_ts: u64,
) -> Mutation {
    put(
        grant_key(namespace, &Grantee::Principal(creator.clone())),
        GrantRecord {
            role: NamespaceRole::Admin,
            changed_ts: commit_ts,
        }
        .encode(),
    )
}

/// Why the unit at log position `at` was applied as a refusal for its
/// principal's grants, if it was.
///
/// # Errors
///
/// The mark cannot be read, or holds bytes no refusal encodes.
pub fn unit_refusal(engine: &Deployment, at: LogPosition) -> StorageResult<Option<AccessRefusal>> {
    match engine.system_get(
        Partition::Deployment,
        &crate::engine::operations::skipped_unit_key(at),
    )? {
        // An empty mark is an operation binding's refusal; a skip's mark
        // records a dropped namespace or the catalog's order, no right.
        Some(bytes)
            if !bytes.is_empty() && crate::engine::operations::decode_skip(&bytes).is_none() =>
        {
            AccessRefusal::decode(&bytes).map(Some).ok_or_else(|| {
                StorageError::Serialization(format!("the refusal of unit {at:?} does not decode"))
            })
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
