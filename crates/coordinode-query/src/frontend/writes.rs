//! Classify statements using the procedure catalog of the executing database.
use crate::cypher::{Clause, Query};

/// Returns `true` if this query contains any write (mutating) clauses.
///
/// Write clauses: CREATE, MERGE, MERGE ALL, UPSERT, DELETE, SET, REMOVE,
/// and DDL operations (CREATE INDEX / DROP INDEX / ALTER LABEL / etc.).
///
/// A `CALL` is a write when `procedure_writes` says so for its procedure
/// (its mode is WRITE or SCHEMA); the catalog lives with the database,
/// not in the parse tree.
///
/// Used by the CypherService handler to enforce write-concern validation
/// in causal sessions: a write in a causal session requires
/// `writeConcern >= majority` to avoid dangling `operationTime` references
/// when the leader crashes before replicating.
pub(super) fn is_write(query: &Query, mut procedure_writes: impl FnMut(&str) -> bool) -> bool {
    fn clause_is_write(c: &Clause, procedure_writes: &mut impl FnMut(&str) -> bool) -> bool {
        match c {
            Clause::Create(_)
            | Clause::Merge(_)
            | Clause::MergeMany(_)
            | Clause::MergeNodes(_)
            | Clause::Upsert(_)
            | Clause::Delete(_)
            | Clause::Set(_, _)
            | Clause::Remove(_)
            | Clause::DetachDocument(_)
            | Clause::AttachDocument(_)
            | Clause::CloneNode(_)
            | Clause::RedirectEdges(_)
            | Clause::RetypeNode(_)
            | Clause::AlterLabel(_)
            | Clause::AlterLabelHistory(_)
            | Clause::AlterNodeTypeImplies(_)
            | Clause::CreateTextIndex(_)
            | Clause::DropTextIndex(_)
            | Clause::CreateEncryptedIndex(_)
            | Clause::DropEncryptedIndex(_)
            | Clause::CreateIndex(_)
            | Clause::DropIndex(_)
            | Clause::CreateConstraint(_)
            | Clause::DropConstraint(_)
            | Clause::AlterIndex(_)
            | Clause::Reindex(_)
            | Clause::AlterNamespaceIndexDefault(_)
            | Clause::CreateNamespace(_)
            | Clause::DropNamespace(_)
            | Clause::SetNamespaceStorage(_)
            | Clause::Access(_)
            | Clause::CreateVectorIndex(_)
            | Clause::DropVectorIndex(_)
            | Clause::CreateEdgeType(_)
            | Clause::CreateNodeType(_)
            | Clause::CreateTable(_)
            | Clause::DropTable(_)
            | Clause::CreateTrigger(_)
            | Clause::DropTrigger(_)
            | Clause::AlterTrigger(_)
            | Clause::Foreach(_) => true,
            // A subquery is a write iff its body contains a write clause.
            Clause::CallSubquery(cs) => {
                cs.body.iter().any(|c| clause_is_write(c, procedure_writes))
            }
            Clause::Call(cc) => procedure_writes(&cc.procedure),
            Clause::Match(_)
            | Clause::OptionalMatch(_)
            | Clause::Where(_)
            | Clause::Return(_)
            | Clause::With(_)
            | Clause::Unwind(_)
            | Clause::OrderBy(_)
            | Clause::Skip(_)
            | Clause::Limit(_)
            | Clause::AsOfTimestamp(_)
            | Clause::ShowNamespaces
            | Clause::ShowTriggers
            | Clause::ShowSessions
            | Clause::ShowTransactions
            | Clause::ShowChangeStreams => false,
        }
    }
    let mut branch_is_write = |clauses: &[Clause]| {
        clauses
            .iter()
            .any(|c| clause_is_write(c, &mut procedure_writes))
    };
    branch_is_write(&query.clauses) || query.unions.iter().any(|b| branch_is_write(&b.clauses))
}

#[cfg(test)]
mod tests;
