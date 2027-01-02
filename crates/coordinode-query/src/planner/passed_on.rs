//! Which variables are read for the last time below the rows of an UNWIND.
//!
//! UNWIND makes a row for each element out of the one row it is given, so a
//! column nothing above reads would be copied once an element for nothing: a
//! document the list was taken from above all. Each UNWIND is told the names
//! its rows no longer need. A name ends at one operator, so all the UNWINDs of
//! a statement together hold each name it binds once, however many there are.

use rustc_hash::FxHashSet;

use super::builder::collect_op_variables;
use super::logical::LogicalOp;
use super::subquery_reads::{holds_subquery, names_read};
use crate::executor::eval::score_columns;
use crate::plan::expr::{Expr, ExprChildRef};

/// The variables the operators above read of the rows below them, but for
/// those bound in between; `None` when they may read any column.
type Live<'p> = Option<FxHashSet<&'p str>>;

/// Tells every UNWIND of `root`, a statement's plan that holds one, which
/// variables nothing above it reads. Done once, when the plan is built.
pub(super) fn tell_unread(root: &mut LogicalOp) {
    // Without a projection to end them, the rows are the statement's own.
    below(root, None);
}

/// `live` and what `exprs` read, with the names not among `live` before.
fn and<'p>(live: Live<'p>, exprs: impl IntoIterator<Item = &'p Expr>) -> (Live<'p>, Vec<&'p str>) {
    let Some(mut live) = live else {
        return (None, Vec::new());
    };
    let mut last = Vec::new();
    for expr in exprs {
        if holds_subquery(expr) || reads_unnamed(expr) {
            return (None, Vec::new());
        }
        for name in names_read(expr) {
            if live.insert(name) {
                last.push(name);
            }
        }
    }
    (Some(live), last)
}

/// Whether `expr` reads columns it does not name: every one, or a score.
fn reads_unnamed(expr: &Expr) -> bool {
    match expr {
        Expr::Star => return true,
        Expr::Call { name, .. } if !score_columns(name).is_empty() => return true,
        _ => {}
    }
    expr.try_for_each_child(&mut |child| match child {
        ExprChildRef::Expr(child) if !reads_unnamed(child) => Ok(()),
        _ => Err(()),
    })
    .is_err()
}

/// Walks `op`, of whose rows the operators above read `live`, and gives the
/// names its rows still carry that they do not.
fn below<'p>(op: &'p mut LogicalOp, live: Live<'p>) -> Vec<String> {
    match op {
        LogicalOp::Unwind {
            input,
            expr,
            variable,
            unread_above,
            ..
        } => {
            let variable = &*variable;
            let mut live = live;
            // Below, the name is another variable's.
            let unread = live
                .as_mut()
                .is_some_and(|live| !live.remove(variable.as_str()));
            let (live, last) = and(live, [&*expr]);
            let mut ended = below(input, live);
            ended.extend(last.into_iter().map(str::to_owned));
            *unread_above = ended;
            unread.then(|| variable.clone()).into_iter().collect()
        }
        LogicalOp::Filter { input, predicate } => passing(input, live, [&*predicate]),
        LogicalOp::Sort { input, items } => {
            passing(input, live, items.iter().map(|item| &item.expr))
        }
        LogicalOp::Limit { input, count } | LogicalOp::Skip { input, count } => {
            passing(input, live, [&*count])
        }
        // The rows end here: what is above reads those made of them.
        LogicalOp::Project { .. } => {
            let unread = unread_of(op, &live);
            if let LogicalOp::Project { input, items, .. } = op {
                let computed = items.iter().filter_map(|item| item.slot.as_deref());
                let (read, _) = and(
                    Some(computed.collect()),
                    items.iter().map(|item| &item.expr),
                );
                below(input, read);
            }
            unread
        }
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            ..
        } => {
            let keys = group_by.iter().map(|key| &key.expr);
            let given = aggregates.iter().flat_map(|aggregate| {
                // `count(*)` counts rows, whatever is in them.
                let arg = Some(&aggregate.arg).filter(|arg| !matches!(arg, Expr::Star));
                arg.into_iter().chain(&aggregate.percentile_expr)
            });
            let (read, _) = and(Some(FxHashSet::default()), keys.chain(given));
            below(input, read);
            Vec::new()
        }
        op => {
            let unread = unread_of(op, &live);
            op.for_each_input_mut(&mut |input| {
                below(input, None);
            });
            unread
        }
    }
}

/// [`below`] an operator that passes its rows on and reads `exprs` of them:
/// what it is the last to read ends above it.
fn passing<'p>(
    input: &'p mut LogicalOp,
    live: Live<'p>,
    exprs: impl IntoIterator<Item = &'p Expr>,
) -> Vec<String> {
    let (live, last) = and(live, exprs);
    let mut ended = below(input, live);
    ended.extend(last.into_iter().map(str::to_owned));
    ended
}

/// The variables the rows of `op` start with that are not among `live`.
fn unread_of(op: &LogicalOp, live: &Live<'_>) -> Vec<String> {
    let Some(live) = live else {
        return Vec::new();
    };
    let mut unread = collect_op_variables(op);
    unread.retain(|name| !live.contains(name.as_str()));
    unread
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
