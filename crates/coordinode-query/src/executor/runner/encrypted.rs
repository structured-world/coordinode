//! `encrypted_match` answered by the encrypted indexes: for the rows of a
//! MATCH at once, and for one node wherever an expression asks.

use std::sync::Arc;

use coordinode_core::graph::types::Value;
use coordinode_modality::{EncryptedIndexStore as _, LocalEncryptedIndexStore};
use coordinode_search::encrypted::{EncryptedIndex, SearchToken, SseError};
use rustc_hash::FxHashSet;

use super::{ExecutionContext, ExecutionError, retain_rows};
use crate::executor::eval::EvalError;
use crate::executor::eval_neutral::{evaluate, search_token, variable_property};
use crate::executor::evaluated::Scope;
use crate::executor::row::{Row, table_bytes};
use crate::plan::expr::Expr;

/// Keep the rows whose node has the value `field` names and the token `token`
/// in the index of its own label. The entries of the token are read once for
/// each label met, rather than one for each row. `token` reads no row.
pub(super) fn execute_encrypted_filter(
    rows: Vec<Row>,
    field: &Expr,
    token: &Expr,
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    let (variable, property) = variable_property(field).ok_or(EvalError::EncryptedMatchShape)?;
    let no_row = Row::new();
    let token = search_token(evaluate(token, (&no_row).into(), &ctx.declared())?.as_value())?;
    let Some(token) = token else {
        return Ok(Vec::new());
    };
    let budget = Arc::clone(&ctx.budget);
    // Paid for while the rows are filtered.
    let mut held = budget.empty_charge();
    let mut found: Vec<(String, FxHashSet<u64>)> = Vec::new();
    retain_rows(rows, &budget, |row| {
        let scope = Scope::from(&*row);
        if evaluate(field, scope, &ctx.declared())?
            .as_value()
            .is_null()
        {
            return Ok(false);
        }
        let (label, node) = node_asked(variable, scope)?;
        let known = found.iter().position(|(known, _)| known == label);
        let nodes = match known {
            Some(at) => &found[at].1,
            None => {
                index_on((label, property), ctx)?;
                let nodes = EncryptedIndex::new(label, property)
                    .search_within(&ctx.txn, &token, &budget)
                    .map_err(refused)?;
                held.grow(table_bytes::<u64>(nodes.len()) + label.len() as u64)?;
                let nodes = (label.to_owned(), nodes.into_iter().collect());
                crate::executor::row::push_charged(&mut found, nodes, &mut held)?;
                &found[found.len() - 1].1
            }
        };
        Ok(nodes.contains(&node))
    })
}

/// Whether the index on `property` of the label of the node `variable` binds
/// in `scope` holds `token` for that node.
pub(super) fn holds_token(
    (variable, property): (&str, &str),
    token: &SearchToken,
    scope: Scope<'_>,
    ctx: &mut ExecutionContext<'_>,
) -> Result<bool, ExecutionError> {
    let (label, node) = node_asked(variable, scope)?;
    index_on((label, property), ctx)?;
    ctx.budget.work(1)?;
    EncryptedIndex::new(label, property)
        .contains(&ctx.txn, token, node)
        .map_err(refused)
}

/// The label and the id of the node `variable` binds in `scope`: only nodes
/// are in an encrypted index.
fn node_asked<'v>(variable: &str, scope: Scope<'v>) -> Result<(&'v str, u64), ExecutionError> {
    match (scope.get(variable), scope.column(variable, "__label__")) {
        (Some(Value::Int(id)), Some(Value::String(label))) => Ok((label, *id as u64)),
        _ => Err(EvalError::EncryptedMatchShape.into()),
    }
}

/// Refuse a label and a property no encrypted index is on: the index would
/// answer as if nothing had the value.
fn index_on(
    (label, property): (&str, &str),
    ctx: &mut ExecutionContext<'_>,
) -> Result<(), ExecutionError> {
    let (engine, txn, budget) = (ctx.engine, &ctx.txn, &ctx.budget);
    let indexed =
        ctx.label_schema_cache
            .has_encrypted_index((label, property), budget, |paid| {
                Ok(
                    LocalEncryptedIndexStore::new(engine)
                        .list_definitions_txn(txn, budget, paid)?,
                )
            })?;
    if indexed {
        return Ok(());
    }
    Err(ExecutionError::Unsupported(format!(
        "encrypted_match() requires an encrypted index on :{label}({property}); create one with \
         CREATE ENCRYPTED INDEX idx_name ON :{label}({property})"
    )))
}

fn refused(error: SseError) -> ExecutionError {
    match error {
        SseError::Budget(stop) => ExecutionError::Budget(stop),
        other => ExecutionError::Unsupported(format!("encrypted search error: {other}")),
    }
}
