//! Which namespace a client's call or session works in.
//!
//! A gRPC client names it in the `x-coordinode-namespace` metadata of the
//! call, or of the session stream when it opens; a session keeps the
//! namespace it opened with. Naming one selects it and nothing more: whether
//! the caller may work in it is decided by its grants.

use tonic::Status;
use tonic::metadata::MetadataMap;

/// The metadata key a client names its namespace under.
pub const NAMESPACE_HEADER: &str = "x-coordinode-namespace";

/// The namespace `metadata` names, which a tenant-data call must name.
///
/// # Errors
///
/// `INVALID_ARGUMENT` (`NAMESPACE_REQUIRED`) when it names none, or as
/// [`from_metadata`] for an unreadable name.
pub fn required(metadata: &MetadataMap) -> Result<String, Status> {
    from_metadata(metadata)?.ok_or_else(|| {
        crate::services::cypher::db_error_to_status(
            coordinode_embed::DatabaseError::NamespaceRequired,
        )
    })
}

/// The namespace `metadata` names, `None` when it names none.
///
/// # Errors
///
/// `INVALID_ARGUMENT` for a value that is not a non-empty text: a name that
/// cannot be read selects nothing, rather than the deployment's default.
pub fn from_metadata(metadata: &MetadataMap) -> Result<Option<String>, Status> {
    let Some(value) = metadata.get(NAMESPACE_HEADER) else {
        return Ok(None);
    };
    match value.to_str() {
        Ok(name) if !name.is_empty() => Ok(Some(name.to_owned())),
        _ => Err(Status::invalid_argument(format!(
            "{NAMESPACE_HEADER} must name a namespace"
        ))),
    }
}

/// The databases a service answers from: the one of each namespace a call
/// names. Cheap to clone.
#[derive(Clone)]
pub struct Databases {
    served: coordinode_embed::replication::ServedDatabase,
    /// Who the client requests of these databases act as, chosen by the
    /// deployment.
    access: std::sync::Arc<crate::client_access::ClientAccess>,
    /// The consensus node whose log decides the writes; `None` outside a
    /// group.
    node: Option<std::sync::Arc<coordinode_raft::cluster::RaftNode>>,
}

impl Databases {
    /// The databases a member serves; client requests act as `access` says.
    pub(crate) fn serving(
        served: coordinode_embed::replication::ServedDatabase,
        access: std::sync::Arc<crate::client_access::ClientAccess>,
    ) -> Self {
        Self {
            served,
            access,
            node: None,
        }
    }

    /// The same databases, their writes decided by the log of `node`.
    #[must_use]
    pub(crate) fn with_node(
        mut self,
        node: std::sync::Arc<coordinode_raft::cluster::RaftNode>,
    ) -> Self {
        self.node = Some(node);
        self
    }

    /// Wait, holding no thread and no database, until this member may run a
    /// write; at once outside a group. A typed call that writes awaits this
    /// before it locks its database.
    ///
    /// # Errors
    ///
    /// `NotLeader` when this member does not lead, `Budget` once `deadline`
    /// passes: nothing ran.
    pub(crate) async fn await_write_authority(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> Result<(), coordinode_embed::DatabaseError> {
        match &self.node {
            Some(node) => {
                // The call's future is dropped with its client, which ends
                // the wait: no switch to watch.
                coordinode_embed::replication::admission::await_write_authority(
                    node, deadline, None,
                )
                .await
            }
            None => Ok(()),
        }
    }

    /// `database` alone, for one trust domain: a call naming its namespace
    /// reaches it, a call naming another namespace of its deployment reaches
    /// a session of it, every call with explicitly chosen full trust.
    pub fn of(database: std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>) -> Self {
        let served = coordinode_embed::replication::ServedDatabase::default();
        // A fresh registry serves nothing yet: the set cannot fail.
        let _ = served.set(database);
        Self {
            served,
            access: std::sync::Arc::new(crate::client_access::ClientAccess::Trusted),
            node: None,
        }
    }

    /// The database of the namespace `request` names and who the request
    /// acts as there: the verified caller every read and write of the call
    /// carries, so the database decides what it may disclose or change.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required; `INVALID_ARGUMENT` (`NAMESPACE_REQUIRED`) when the call names
    /// no namespace, `NOT_FOUND` (`UNKNOWN_NAMESPACE`) for one the deployment
    /// does not hold, `UNAVAILABLE` before the member serves.
    pub(crate) fn bound<T>(
        &self,
        request: &tonic::Request<T>,
    ) -> Result<
        (
            std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>,
            coordinode_core::txn::command::ActingContext,
        ),
        Status,
    > {
        let (namespace, actor) = self.acting_in(request)?;
        Ok((self.database_of(&namespace)?, actor))
    }

    /// The namespace `request` names and who it acts as there, from its
    /// verified caller, opening nothing: a call another member decides
    /// carries both on without this member's view of the namespace.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required; `INVALID_ARGUMENT` (`NAMESPACE_REQUIRED`) when it names no
    /// namespace.
    pub(crate) fn acting_in<T>(
        &self,
        request: &tonic::Request<T>,
    ) -> Result<(String, coordinode_core::txn::command::ActingContext), Status> {
        let authenticated = self.access.authenticate_request(request)?;
        let namespace = required(request.metadata())?;
        let actor = authenticated.acting(&namespace);
        Ok((namespace, actor))
    }

    /// The database of `namespace` on this member.
    ///
    /// # Errors
    ///
    /// `NOT_FOUND` (`UNKNOWN_NAMESPACE`) for one the deployment does not
    /// hold here, `UNAVAILABLE` before the member serves.
    pub(crate) fn database_of(
        &self,
        namespace: &str,
    ) -> Result<std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>, Status> {
        self.served
            .in_namespace(namespace)
            .map_err(crate::services::cypher::db_error_to_status)
    }

    /// How the callers of these databases are authenticated.
    pub(crate) fn access(&self) -> &crate::client_access::ClientAccess {
        &self.access
    }

    /// [`Self::bound`] for a typed call: the database of the namespace
    /// `request` names and who the call acts as, once the verified caller is
    /// admitted there for `purpose` by the rights the catalog holds now. A
    /// call that changes anything carries the acting context on to its
    /// commit, where the log checks it again.
    ///
    /// # Errors
    ///
    /// As [`Self::bound`]; `PERMISSION_DENIED` (`ACCESS_REFUSED`) naming the
    /// right the caller lacks.
    pub(crate) fn admitted_acting<T>(
        &self,
        request: &tonic::Request<T>,
        purpose: coordinode_embed::CallPurpose,
    ) -> Result<
        (
            std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>,
            coordinode_core::txn::command::ActingContext,
        ),
        Status,
    > {
        let (database, actor) = self.bound(request)?;
        super::blocking(|| database.read().admit_call(&actor, purpose))
            .map_err(crate::services::cypher::db_error_to_status)?;
        Ok((database, actor))
    }

    /// [`Self::admitted_acting`] for a call that only reads, or whose change
    /// no log entry carries: the database alone.
    ///
    /// # Errors
    ///
    /// As [`Self::admitted_acting`].
    pub(crate) fn admitted<T>(
        &self,
        request: &tonic::Request<T>,
        purpose: coordinode_embed::CallPurpose,
    ) -> Result<std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>, Status> {
        self.admitted_acting(request, purpose)
            .map(|(database, _)| database)
    }

    /// The database of `namespace`, for a transport that names it its own
    /// way (a PostgreSQL connection's `database`).
    ///
    /// # Errors
    ///
    /// [`NamespaceRequired`](coordinode_embed::DatabaseError::NamespaceRequired)
    /// for `None`, `UnknownNamespace` for one the deployment does not hold,
    /// `NotServing` before the member serves.
    pub fn in_namespace(
        &self,
        namespace: Option<&str>,
    ) -> Result<
        std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>,
        coordinode_embed::DatabaseError,
    > {
        match namespace {
            Some(namespace) if !namespace.is_empty() => self.served.in_namespace(namespace),
            _ => Err(coordinode_embed::DatabaseError::NamespaceRequired),
        }
    }

    /// The database the member opened with, for work of the deployment
    /// rather than of one namespace.
    ///
    /// # Errors
    ///
    /// `UNAVAILABLE` before the member serves.
    pub fn own(
        &self,
    ) -> Result<std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>>, Status> {
        self.served.get().cloned().ok_or_else(|| {
            crate::services::cypher::db_error_to_status(coordinode_embed::DatabaseError::NotServing)
        })
    }
}

#[cfg(test)]
impl Databases {
    /// The database a service test built its service over.
    #[allow(clippy::expect_used)]
    pub(crate) fn served_primary(
        &self,
    ) -> &std::sync::Arc<parking_lot::RwLock<coordinode_embed::Database>> {
        self.served
            .get()
            .expect("a test's service serves its database")
    }
}

/// The calls of a service test module, each naming the namespace a fresh
/// store opens with: a test module imports it as `Request`, so every call it
/// builds names its namespace as every client does.
#[cfg(test)]
pub(crate) struct NamedRequest;

#[cfg(test)]
impl NamedRequest {
    /// `message` as a call naming the namespace ([`named`]). Named `new` so
    /// a test module importing this as `Request` builds its calls unchanged.
    #[allow(clippy::new_ret_no_self)]
    pub(crate) fn new<T>(message: T) -> tonic::Request<T> {
        named(message)
    }
}

/// `message` as a call naming the namespace a fresh store opens with, as a
/// client of a one-namespace server names it.
#[cfg(test)]
pub(crate) fn named<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    request.metadata_mut().insert(
        NAMESPACE_HEADER,
        tonic::metadata::MetadataValue::from_static(coordinode_core::namespace::DEFAULT_NAMESPACE),
    );
    request
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
