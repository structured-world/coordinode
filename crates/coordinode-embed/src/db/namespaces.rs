//! The deployment's namespace catalog: creating, dropping and listing the
//! namespaces a deployment holds.
//!
//! A catalog change is a command of the deployment, not of the namespace the
//! handle works in: it commits through the same write path as every other
//! write, so a member of a group changes the catalog through the group's log
//! and every member applies it in the same order.

#[cfg(feature = "tenancy")]
use coordinode_core::access::PrincipalId;
#[cfg(feature = "tenancy")]
use coordinode_core::budget::QueryBudget;
#[cfg(feature = "tenancy")]
use coordinode_core::namespace::validate_namespace_name;
use coordinode_core::namespace::{NamespaceState, NamespaceStorage};
#[cfg(feature = "tenancy")]
use coordinode_core::txn::proposal::MetadataCommand;
#[cfg(feature = "tenancy")]
use coordinode_query::executor::namespaces::{CatalogFailure, CatalogOutcome, NamespaceEntry};
use coordinode_storage::engine::metadata;

use super::{Database, DatabaseError};

/// A namespace of the deployment's catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceInfo {
    /// The namespace's name, as sessions name it.
    pub name: String,
    /// Whether it is live, or being dropped: a dropping namespace is named
    /// by no session, and its name is free again.
    pub dropping: bool,
    /// Its data-block storage settings; unset ones inherit the deployment's.
    pub storage: NamespaceStorage,
}

impl Database {
    /// Open the store `config` describes, bound to its namespace called
    /// `name`: what a host serving several namespaces opens one of, and what
    /// a restore into a named namespace writes. With `create`, a namespace
    /// of the name is created when the catalog holds none.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::UnknownNamespace`] when the catalog holds no such
    /// namespace and `create` is off; [`DatabaseError::NamespaceRefused`]
    /// for a name no namespace may have; what opening the store refuses.
    #[cfg(feature = "tenancy")]
    pub fn open_namespace(
        config: coordinode_storage::engine::config::StorageConfig,
        name: &str,
        create: bool,
    ) -> Result<Self, DatabaseError> {
        use coordinode_storage::error::StorageError;
        let path = config.data_dir().to_path_buf();
        let oracle = std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
        let deployment = coordinode_storage::engine::core::Deployment::open_embedded(
            &config,
            std::sync::Arc::clone(&oracle),
        )?;
        let engine = match deployment.engine_named(name) {
            Ok(engine) => engine,
            Err(StorageError::NoSuchNamespace { .. } | StorageError::UnknownNamespace { .. })
                if create =>
            {
                validate_namespace_name(name).map_err(|e| DatabaseError::NamespaceRefused {
                    name: name.to_owned(),
                    reason: e.to_string(),
                })?;
                deployment.engine(deployment.create_namespace(name)?)?
            }
            Err(StorageError::NoSuchNamespace { .. } | StorageError::UnknownNamespace { .. }) => {
                return Err(DatabaseError::UnknownNamespace(name.to_owned()));
            }
            Err(e) => return Err(e.into()),
        };
        let engine = std::sync::Arc::new(engine);
        let pipeline: std::sync::Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
            std::sync::Arc::new(
                coordinode_storage::engine::local_pipeline::OwnedLocalProposalPipeline::new(
                    &engine,
                ),
            );
        Self::finish_open(&path, oracle, engine, pipeline, false, None, None)
    }

    /// Create the namespace `name` in the deployment's catalog. It holds no
    /// data; a session naming it works in it from here on.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NamespaceRefused`] for a name no namespace may have;
    /// [`DatabaseError::NamespaceExists`] when a live namespace holds it,
    /// including one a concurrent creation took first; the write path's
    /// errors (a follower answers [`DatabaseError::NotLeader`]).
    #[cfg(feature = "tenancy")]
    pub fn create_namespace(&self, name: &str) -> Result<(), DatabaseError> {
        self.create_namespace_with(name, NamespaceStorage::default())
    }

    /// [`Self::create_namespace`] with the data-block storage settings
    /// `storage`: the codec of its hot and cold levels and whether it uses
    /// the per-label dictionaries. Each unset one inherits the deployment's.
    ///
    /// # Errors
    ///
    /// As [`Self::create_namespace`].
    #[cfg(feature = "tenancy")]
    pub fn create_namespace_with(
        &self,
        name: &str,
        storage: NamespaceStorage,
    ) -> Result<(), DatabaseError> {
        self.create_namespace_as(None, name, storage, None)
    }

    /// [`Self::create_namespace_with`] acting for `actor`, within `budget`
    /// when the caller has one: a principal creates only with the right to
    /// create namespaces, and becomes admin of what it created in the same
    /// change.
    #[cfg(feature = "tenancy")]
    pub(super) fn create_namespace_as(
        &self,
        actor: Option<PrincipalId>,
        name: &str,
        storage: NamespaceStorage,
        budget: Option<&QueryBudget>,
    ) -> Result<(), DatabaseError> {
        validate_namespace_name(name).map_err(|e| DatabaseError::NamespaceRefused {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        let deployment = self.engine.deployment();
        // A principal without the right learns nothing of which names are
        // taken: refused here as the apply would refuse it. The apply still
        // decides; this only answers early.
        if let Some(principal) = &actor {
            let rights =
                coordinode_storage::engine::access::deployment_rights(deployment, principal)?;
            if !(rights.create_namespace || rights.admin) {
                return Err(DatabaseError::AccessRefused(
                    coordinode_core::access::AccessRefusal {
                        principal: principal.clone(),
                        missing: coordinode_core::access::MissingRight::CreateNamespace,
                    },
                ));
            }
        }
        if metadata::namespace_by_name(deployment, name)?.is_some() {
            return Err(DatabaseError::NamespaceExists(name.to_owned()));
        }
        // The token tells this creation's record from a concurrent one of
        // the same name, which the log orders first and this one then loses.
        let token = metadata::namespace_token();
        self.propose_command_as(
            actor,
            MetadataCommand::CreateNamespace {
                name: name.to_owned(),
                token,
                storage,
            },
            budget,
        )?;
        let id = metadata::namespace_by_name(deployment, name)?
            .ok_or_else(|| DatabaseError::NamespaceExists(name.to_owned()))?;
        match metadata::namespace_record(deployment, id)? {
            Some(record) if record.token == token => Ok(()),
            _ => Err(DatabaseError::NamespaceExists(name.to_owned())),
        }
    }

    /// Drop the live namespace `name` from the deployment's catalog: from
    /// here on no session names it, and its data goes with it.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::UnknownNamespace`] when no live namespace has the
    /// name; [`DatabaseError::NamespaceInUse`] for the namespace this handle
    /// works in, which is dropped from another; the write path's errors.
    #[cfg(feature = "tenancy")]
    pub fn drop_namespace(&self, name: &str) -> Result<(), DatabaseError> {
        self.drop_namespace_as(None, name, None)
    }

    /// [`Self::drop_namespace`] acting for `actor`, which needs admin on the
    /// namespace, within `budget` when the caller has one.
    #[cfg(feature = "tenancy")]
    pub(super) fn drop_namespace_as(
        &self,
        actor: Option<PrincipalId>,
        name: &str,
        budget: Option<&QueryBudget>,
    ) -> Result<(), DatabaseError> {
        let found = metadata::namespace_by_name(self.engine.deployment(), name)?;
        self.refuse_unless_admin(actor.as_ref(), found)?;
        let Some(id) = found else {
            return Err(DatabaseError::UnknownNamespace(name.to_owned()));
        };
        // PostgreSQL refuses to drop the database a connection is open on
        // (DROP DATABASE: "cannot drop the currently open database").
        if id == self.engine.namespace() {
            return Err(DatabaseError::NamespaceInUse(name.to_owned()));
        }
        // The drop names the namespace found here: one created under the
        // name after it is not the one dropped.
        self.propose_command_as(
            actor,
            MetadataCommand::DropNamespace { namespace: id },
            budget,
        )?;
        // A concurrent drop of the same namespace the log ordered first
        // leaves the same outcome: the namespace is gone.
        Ok(())
    }

    /// Change the storage settings `change` names of the live namespace
    /// `name`, keeping the others: its trees write with them from their next
    /// flush or compaction, on every member; nothing already written is
    /// rewritten for it.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::UnknownNamespace`] when no live namespace has the
    /// name; the write path's errors.
    #[cfg(feature = "tenancy")]
    pub fn set_namespace_storage(
        &self,
        name: &str,
        change: NamespaceStorage,
    ) -> Result<(), DatabaseError> {
        self.set_namespace_storage_as(None, name, change, None)
    }

    /// [`Self::set_namespace_storage`] acting for `actor`, which needs admin
    /// on the namespace, within `budget` when the caller has one.
    #[cfg(feature = "tenancy")]
    fn set_namespace_storage_as(
        &self,
        actor: Option<PrincipalId>,
        name: &str,
        change: NamespaceStorage,
        budget: Option<&QueryBudget>,
    ) -> Result<(), DatabaseError> {
        let found = metadata::namespace_by_name(self.engine.deployment(), name)?;
        self.refuse_unless_admin(actor.as_ref(), found)?;
        let Some(namespace) = found else {
            return Err(DatabaseError::UnknownNamespace(name.to_owned()));
        };
        self.propose_command_as(
            actor,
            MetadataCommand::SetNamespaceStorage { namespace, change },
            budget,
        )
    }

    /// Refuse `actor` a change to the namespace `found` unless it is admin
    /// there: a principal without admin learns nothing of whether the name
    /// exists, as a missing one is refused like a foreign one. The apply
    /// still decides; this only answers early. The trusted host passes.
    #[cfg(feature = "tenancy")]
    fn refuse_unless_admin(
        &self,
        actor: Option<&PrincipalId>,
        found: Option<coordinode_core::namespace::NamespaceId>,
    ) -> Result<(), DatabaseError> {
        use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole};
        use coordinode_storage::engine::access;
        let Some(principal) = actor else {
            return Ok(());
        };
        let deployment = self.engine.deployment();
        let held = match found {
            Some(namespace) if !access::deployment_rights(deployment, principal)?.admin => {
                access::effective_role(deployment, principal, namespace)?
                    .map(|role| (namespace, role))
            }
            Some(_) => return Ok(()),
            None => None,
        };
        // Only a principal already holding a role on the namespace is told
        // which right it lacks there; to any other, an existing namespace
        // and a missing one look the same.
        let missing = match held {
            Some((_, NamespaceRole::Admin)) => return Ok(()),
            Some((namespace, _)) => MissingRight::Namespace {
                namespace,
                role: NamespaceRole::Admin,
            },
            None => MissingRight::DeploymentAdmin,
        };
        Err(DatabaseError::AccessRefused(AccessRefusal {
            principal: principal.clone(),
            missing,
        }))
    }

    /// The deployment's namespaces as `actor` may list them: the trusted
    /// host, a deployment admin, or a holder of the right to create
    /// namespaces; any other principal is refused.
    #[cfg(feature = "tenancy")]
    pub(super) fn namespaces_as(
        &self,
        actor: Option<&PrincipalId>,
    ) -> Result<Vec<super::NamespaceInfo>, DatabaseError> {
        if let Some(principal) = actor {
            let rights = coordinode_storage::engine::access::deployment_rights(
                self.engine.deployment(),
                principal,
            )?;
            if !(rights.create_namespace || rights.admin) {
                return Err(DatabaseError::AccessRefused(
                    coordinode_core::access::AccessRefusal {
                        principal: principal.clone(),
                        missing: coordinode_core::access::MissingRight::CreateNamespace,
                    },
                ));
            }
        }
        self.namespaces()
    }

    /// Close the trees of every namespace of the deployment that no handle
    /// holds and nothing reached since the previous call, flushing them
    /// first; each opens again from disk on its next use. A replicated
    /// member runs this itself, on its session idle bound; a host keeping
    /// sessions of its own calls it as often as it wants namespaces closed.
    /// The number closed.
    ///
    /// # Errors
    ///
    /// A flush failure; the namespace it struck stays open.
    pub fn close_idle_namespaces(&self) -> Result<usize, DatabaseError> {
        Ok(self.engine.deployment().close_idle_namespaces()?)
    }

    /// The namespaces of the deployment's catalog, in creation order.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn namespaces(&self) -> Result<Vec<NamespaceInfo>, DatabaseError> {
        Ok(metadata::namespaces(self.engine.deployment())?
            .into_iter()
            .map(|(_, record)| NamespaceInfo {
                name: record.name,
                dropping: record.state == NamespaceState::Dropping,
                storage: record.storage,
            })
            .collect())
    }
}

/// The statements' path to the catalog is the embedded API's: one way a
/// namespace is created or dropped, whichever surface asks.
#[cfg(feature = "tenancy")]
impl coordinode_query::executor::namespaces::NamespaceCatalog for Database {
    fn create_namespace(
        &self,
        actor: Option<&PrincipalId>,
        name: &str,
        storage: NamespaceStorage,
        budget: &QueryBudget,
    ) -> Result<CatalogOutcome, CatalogFailure> {
        match self.create_namespace_as(actor.cloned(), name, storage, Some(budget)) {
            Ok(()) => Ok(CatalogOutcome::Changed),
            Err(DatabaseError::NamespaceExists(_)) => Ok(CatalogOutcome::AlreadySo),
            Err(e) => Err(Box::new(e)),
        }
    }

    fn set_namespace_storage(
        &self,
        actor: Option<&PrincipalId>,
        name: &str,
        change: NamespaceStorage,
        budget: &QueryBudget,
    ) -> Result<(), CatalogFailure> {
        Ok(self.set_namespace_storage_as(actor.cloned(), name, change, Some(budget))?)
    }

    fn drop_namespace(
        &self,
        actor: Option<&PrincipalId>,
        name: &str,
        budget: &QueryBudget,
    ) -> Result<CatalogOutcome, CatalogFailure> {
        match self.drop_namespace_as(actor.cloned(), name, Some(budget)) {
            Ok(()) => Ok(CatalogOutcome::Changed),
            Err(DatabaseError::UnknownNamespace(_)) => Ok(CatalogOutcome::AlreadySo),
            Err(e) => Err(Box::new(e)),
        }
    }

    fn namespaces(
        &self,
        actor: Option<&PrincipalId>,
    ) -> Result<Vec<NamespaceEntry>, CatalogFailure> {
        Ok(self
            .namespaces_as(actor)?
            .into_iter()
            .map(|n| NamespaceEntry {
                name: n.name,
                dropping: n.dropping,
                storage: n.storage,
            })
            .collect())
    }

    fn introspection_scope(
        &self,
        actor: Option<&PrincipalId>,
    ) -> Result<coordinode_core::operations::IntrospectionScope, CatalogFailure> {
        use coordinode_core::operations::IntrospectionScope;
        let Some(principal) = actor else {
            return Ok(IntrospectionScope::everything());
        };
        let deployment = self.engine.deployment();
        if coordinode_storage::engine::access::deployment_rights(deployment, principal)?.admin {
            return Ok(IntrospectionScope::everything());
        }
        let admin = coordinode_storage::engine::access::effective_role(
            deployment,
            principal,
            self.engine.namespace(),
        )? == Some(coordinode_core::access::NamespaceRole::Admin);
        Ok(IntrospectionScope {
            namespace: Some(self.namespace().to_owned()),
            identities: admin,
        })
    }
}

#[cfg(all(test, feature = "tenancy"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
