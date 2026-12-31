//! Graph names: the labels and relationship types a namespace's catalog
//! knows, registered by one get-or-register operation.
//!
//! A name is registered on its first use by a write or a declaration, through
//! the ordered metadata path and outside the transaction that needs it, so
//! concurrent first uses converge instead of conflicting. A registered name
//! declares nothing and proves nothing about stored data: a transaction that
//! rolls back can leave one behind, and a definition can still be declared
//! under it. The two kinds are apart: one spelling can name a label and a
//! relationship type.

use crate::budget::QueryBudget;
use crate::graph::edge::edge_type_key_len;
use crate::graph::intern::{DictionaryError, validate_name_len, validate_registration};
use crate::schema::label_id::LabelId;

#[cfg(test)]
mod tests;

/// What a graph name names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GraphNameKind {
    /// A node label. Registering it binds it to an identity, which node
    /// records store in its place.
    Label,
    /// A relationship type. Relationship keys carry the name itself.
    RelationshipType,
}

/// Check that a registration or a declaration may carry the graph `names` of
/// `kind` at all. Asked before one is proposed and again where the log applies
/// it.
///
/// # Errors
///
/// As [`validate_registration`], and [`DictionaryError::EmptyGraphName`].
pub fn validate_graph_names(kind: GraphNameKind, names: &[&str]) -> Result<(), DictionaryError> {
    validate_registration(names)?;
    if names.iter().any(|name| name.is_empty()) {
        return Err(DictionaryError::EmptyGraphName);
    }
    match kind {
        GraphNameKind::Label => Ok(()),
        // Some of its bytes take two in the keys of its relationships.
        GraphNameKind::RelationshipType => names
            .iter()
            .try_for_each(|name| validate_name_len(edge_type_key_len(name))),
    }
}

/// The authority that registers the graph names a write uses for the first
/// time.
///
/// A database implements this over its ordered write path: a registration is
/// a proposal whose application decides it, outside the transaction that
/// needs it, so two transactions first using one name both commit. A name
/// registered for a write that later rolls back stays registered and unused,
/// as a field binding does.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot register graph names",
    label = "not a graph name registrar",
    note = "an embedded `Database` provides one beside its field registrar"
)]
pub trait GraphNameRegistrar: Send + Sync {
    /// The live identities of the labels `names`, in order, binding the ones
    /// that have none, on behalf of the statement whose budget is `stop` when
    /// one asks: its deadline or cancellation ends any wait for the binding.
    /// Every returned binding is applied when this returns.
    ///
    /// # Errors
    ///
    /// The batch is invalid, the identity space is exhausted, the binding
    /// could not be published, or the statement stopped.
    fn bind_labels(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<alloc::vec::Vec<LabelId>, DictionaryError>;

    /// Register the relationship types `names`, leaving the known ones as
    /// they are, on behalf of the statement whose budget is `stop` as in
    /// [`Self::bind_labels`]. Every name is known when this returns.
    ///
    /// # Errors
    ///
    /// The batch is invalid, the registration could not be published, or the
    /// statement stopped.
    fn register_relationship_types(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<(), DictionaryError>;
}
