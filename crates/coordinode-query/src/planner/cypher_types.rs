//! Translate statement operands into engine types at the planning boundary.
use coordinode_core::{
    access::{NamespaceRole, PrincipalId},
    graph::{node_history::HistoryLayout, types::Value},
    namespace::{BlockCodec, NamespaceStorage},
    schema::definition::{ConstraintKind, PropertyType},
    txn::proposal::{AccessChange, GranteeName},
};
use coordinode_cypher::syntax;

pub(super) fn literal(value: &syntax::Value) -> Value {
    use syntax::Value as V;
    match value {
        V::Null => Value::Null,
        V::Int(n) => Value::Int(*n),
        V::Float(f) => Value::Float(*f),
        V::Bool(b) => Value::Bool(*b),
        V::String(s) => Value::String(s.clone()),
        V::Vector(v) => Value::Vector(v.clone()),
    }
}

pub(crate) fn history(layout: syntax::HistoryLayout) -> HistoryLayout {
    match layout {
        syntax::HistoryLayout::Entity => HistoryLayout::Entity,
        syntax::HistoryLayout::Time => HistoryLayout::Time,
        syntax::HistoryLayout::Both => HistoryLayout::Both,
    }
}

pub(crate) fn constraint(kind: syntax::ConstraintKind) -> ConstraintKind {
    use syntax::{ConstraintKind as C, PropertyType as P};
    match kind {
        C::Unique => ConstraintKind::Unique,
        C::NotNull => ConstraintKind::NotNull,
        C::NodeKey => ConstraintKind::NodeKey,
        C::Type(t) => ConstraintKind::Type(match t {
            P::Int => PropertyType::Int,
            P::Float => PropertyType::Float,
            P::String => PropertyType::String,
            P::Bool => PropertyType::Bool,
            P::Timestamp => PropertyType::Timestamp,
            P::Blob => PropertyType::Blob,
            P::Binary => PropertyType::Binary,
            P::Geo => PropertyType::Geo,
            P::Map => PropertyType::Map,
            P::Document => PropertyType::Document,
        }),
    }
}

pub(super) fn storage(s: syntax::NamespaceStorage) -> NamespaceStorage {
    let codec = |c| match c {
        syntax::BlockCodec::None => BlockCodec::None,
        syntax::BlockCodec::Lz4 => BlockCodec::Lz4,
        syntax::BlockCodec::Zstd(n) => BlockCodec::Zstd(n),
    };
    NamespaceStorage {
        compression: s.compression.map(codec),
        cold_compression: s.cold_compression.map(codec),
        dictionaries: s.dictionaries,
    }
}

fn principal(p: &syntax::PrincipalId) -> PrincipalId {
    PrincipalId {
        subject: p.subject.as_str().into(),
        trust_scope: p.trust_scope.as_str().into(),
    }
}
fn grantee(target: &syntax::GranteeName) -> GranteeName {
    match target {
        syntax::GranteeName::Principal(p) => GranteeName::Principal(principal(p)),
        syntax::GranteeName::Role { home, name } => GranteeName::Role {
            home: home.clone(),
            name: name.clone(),
        },
    }
}
fn level(role: syntax::NamespaceRole) -> NamespaceRole {
    match role {
        syntax::NamespaceRole::Reader => NamespaceRole::Reader,
        syntax::NamespaceRole::Writer => NamespaceRole::Writer,
        syntax::NamespaceRole::Admin => NamespaceRole::Admin,
    }
}
pub(super) fn access(change: &syntax::AccessChange) -> AccessChange {
    use syntax::AccessChange as C;
    match change {
        C::Grant {
            namespace,
            grantee: target,
            role,
        } => AccessChange::Grant {
            namespace: namespace.clone(),
            grantee: grantee(target),
            role: level(*role),
        },
        C::Revoke {
            namespaces,
            grantee: target,
        } => AccessChange::Revoke {
            namespaces: namespaces.clone(),
            grantee: grantee(target),
        },
        C::RevokeGrant {
            namespace,
            grantee: target,
            role,
        } => AccessChange::RevokeGrant {
            namespace: namespace.clone(),
            grantee: grantee(target),
            role: level(*role),
        },
        C::Transfer {
            namespace,
            role,
            from,
            to,
        } => AccessChange::Transfer {
            namespace: namespace.clone(),
            role: level(*role),
            from: principal(from),
            to: principal(to),
        },
        C::DeploymentRights {
            principal: p,
            create_namespace,
            admin,
        } => AccessChange::DeploymentRights {
            principal: principal(p),
            create_namespace: *create_namespace,
            admin: *admin,
        },
        C::CreateRole {
            home,
            name,
            eligible,
            holder,
        } => AccessChange::CreateRole {
            home: home.clone(),
            name: name.clone(),
            eligible: eligible
                .as_ref()
                .map(|list| list.iter().map(principal).collect()),
            holder: holder.as_ref().map(principal),
        },
        C::DropRole { home, name } => AccessChange::DropRole {
            home: home.clone(),
            name: name.clone(),
        },
        C::RoleEligible {
            home,
            name,
            eligible,
        } => AccessChange::RoleEligible {
            home: home.clone(),
            name: name.clone(),
            eligible: eligible.iter().map(principal).collect(),
        },
        C::GrantRole { home, name, to } => AccessChange::GrantRole {
            home: home.clone(),
            name: name.clone(),
            to: principal(to),
        },
        C::RevokeRole { home, name, from } => AccessChange::RevokeRole {
            home: home.clone(),
            name: name.clone(),
            from: principal(from),
        },
        C::TransferRole {
            home,
            name,
            from,
            to,
        } => AccessChange::TransferRole {
            home: home.clone(),
            name: name.clone(),
            from: principal(from),
            to: principal(to),
        },
    }
}
