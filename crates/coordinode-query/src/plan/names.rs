//! The names of variables in a plan.
//!
//! A row has the properties of a variable beside it, as the columns
//! `variable.property`. A name a statement quotes may have a dot too, and must
//! not be read as such a column: `x.__label__` is a variable of its own, not
//! the label of `x`. So a variable has no dot in a plan: one written with it is
//! kept as `@` and the name with each dot as a backtick, which no name can
//! hold as written. The columns a statement answers with have the names as
//! written from the projection that makes them.

use std::borrow::Cow;

use crate::plan::expr::{Expr, ExprChild, ExprChildRef};
use crate::plan::{MergeNodesConflictStrategy, RemoveItem, SetItem, TransferEdgesSpec};
use crate::planner::logical::LogicalOp;

const MARK: char = '@';
const DOT: char = '`';

/// The variable a statement names `written`.
pub(crate) fn of_variable(written: String) -> String {
    if !written.contains('.') {
        return written;
    }
    let mut name = String::with_capacity(written.len() + MARK.len_utf8());
    name.push(MARK);
    name.extend(written.chars().map(|c| if c == '.' { DOT } else { c }));
    name
}

/// Whether the variable `name` is written with a dot.
pub(crate) fn is_dotted(name: &str) -> bool {
    name.strip_prefix(MARK)
        .is_some_and(|rest| rest.contains(DOT))
}

/// The variable `name` as a statement writes it.
pub(crate) fn as_written(name: &str) -> Cow<'_, str> {
    match name.strip_prefix(MARK) {
        Some(rest) if rest.contains(DOT) => Cow::Owned(rest.replace(DOT, ".")),
        _ => Cow::Borrowed(name),
    }
}

/// Has the variable `name` spelled as a statement writes it.
pub(crate) fn spell(name: &mut String) {
    if let Cow::Owned(written) = as_written(name) {
        *name = written;
    }
}

/// `name` with an underscore before it, still the kind of name it was.
pub(crate) fn set_apart(name: &mut String) {
    let at = if is_dotted(name) { MARK.len_utf8() } else { 0 };
    name.insert(at, '_');
}

/// Whether `expr` reads or binds a variable written with a dot, in a subquery
/// of it too.
pub(crate) fn holds_dotted(expr: &Expr) -> bool {
    let own = match expr {
        Expr::Variable(name)
        | Expr::ListComprehension { var: name, .. }
        | Expr::ListQuantifier { var: name, .. } => is_dotted(name),
        Expr::Reduce { acc, var, .. } => is_dotted(acc) || is_dotted(var),
        _ => false,
    };
    let below = expr.try_for_each_child(&mut |child| {
        let found = match child {
            ExprChildRef::Expr(child) => holds_dotted(child),
            ExprChildRef::Plan(plan) => {
                let mut found = false;
                for_each_in_op(&mut plan.root.clone(), &mut |name| {
                    found |= is_dotted(name);
                });
                found
            }
        };
        if found { Err(()) } else { Ok(()) }
    });
    own || below.is_err()
}

/// Calls `f` on each name of a variable in `expr`: those it reads, those its
/// lists bind and those of its subqueries.
pub(crate) fn for_each_in_expr(expr: &mut Expr, f: &mut dyn FnMut(&mut String)) {
    match expr {
        Expr::Variable(name)
        | Expr::ListComprehension { var: name, .. }
        | Expr::ListQuantifier { var: name, .. } => f(name),
        Expr::Reduce { acc, var, .. } => {
            f(acc);
            f(var);
        }
        _ => {}
    }
    expr.for_each_child_mut(&mut |child| match child {
        ExprChild::Expr(child) => for_each_in_expr(child, f),
        ExprChild::Plan(plan) => for_each_in_op(&mut plan.root, f),
    });
}

/// Calls `f` on each name of a variable, and of a column made for one, in the
/// tree of `op`.
pub(crate) fn for_each_in_op(op: &mut LogicalOp, f: &mut dyn FnMut(&mut String)) {
    for_each_own(op, f);
    op.for_each_own_expr_mut(&mut |expr| for_each_in_expr(expr, f));
    op.for_each_input_mut(&mut |input| for_each_in_op(input, f));
}

/// Calls `f` on the names `op` itself has outside its expressions.
fn for_each_own(op: &mut LogicalOp, f: &mut dyn FnMut(&mut String)) {
    match op {
        LogicalOp::NodeScan { variable, .. }
        | LogicalOp::IndexScan { variable, .. }
        | LogicalOp::Unwind { variable, .. }
        | LogicalOp::Foreach { variable, .. }
        | LogicalOp::TextIndexScan {
            binding: variable, ..
        }
        | LogicalOp::NodeCountFromCounter {
            column: variable, ..
        }
        | LogicalOp::DocScore {
            doc_variable: variable,
            ..
        } => f(variable),
        LogicalOp::CreateNode { variable, .. } => variable.iter_mut().for_each(f),
        LogicalOp::HnswScan {
            binding,
            distance_alias,
            ..
        } => {
            f(binding);
            distance_alias.iter_mut().for_each(f);
        }
        LogicalOp::VectorTopK {
            distance_alias: alias,
            ..
        }
        | LogicalOp::MaxSimTopK {
            score_alias: alias, ..
        } => alias.iter_mut().for_each(f),
        LogicalOp::Traverse {
            source,
            target_variable,
            edge_variable,
            temporal_filter,
            path_variable,
            ..
        } => {
            f(source);
            f(target_variable);
            let bounded = temporal_filter.as_mut().map(|t| &mut t.edge_variable);
            edge_variable
                .iter_mut()
                .chain(path_variable)
                .chain(bounded)
                .for_each(f);
        }
        LogicalOp::EdgeVectorSearch {
            source_variable: source,
            target_variable: target,
            edge_variable: variable,
            ..
        }
        | LogicalOp::CreateEdge {
            source,
            target,
            variable,
            ..
        } => {
            f(source);
            f(target);
            variable.iter_mut().for_each(f);
        }
        LogicalOp::ShortestPath {
            source,
            target,
            path_variable,
            ..
        } => {
            f(source);
            f(target);
            f(path_variable);
        }
        LogicalOp::DetachDocument {
            source_variable,
            target_variable,
            edge_variable,
            transfer,
            ..
        } => {
            f(source_variable);
            f(target_variable);
            edge_variable.iter_mut().for_each(&mut *f);
            for_each_transfer(transfer, f);
        }
        LogicalOp::AttachDocument {
            source_variable,
            target_variable,
            transfer,
            ..
        } => {
            f(source_variable);
            f(target_variable);
            for_each_transfer(transfer, f);
        }
        LogicalOp::RedirectEdges { source, target, .. } => {
            f(source);
            f(target);
        }
        LogicalOp::Project { items, .. } => {
            for item in items {
                item.alias
                    .iter_mut()
                    .chain(&mut item.slot)
                    .for_each(&mut *f);
            }
        }
        LogicalOp::Aggregate {
            group_by,
            aggregates,
            ..
        } => {
            for key in group_by {
                key.column.iter_mut().for_each(&mut *f);
            }
            for aggregate in aggregates {
                aggregate.alias.iter_mut().for_each(&mut *f);
                if let Some(percentile) = &mut aggregate.percentile_expr {
                    for_each_in_expr(percentile, f);
                }
            }
        }
        LogicalOp::Update { items, .. } => for_each_set(items, f),
        LogicalOp::RemoveOp { items, .. } => for_each_removed(items, f),
        LogicalOp::Delete { variables, .. } => variables.iter_mut().for_each(f),
        LogicalOp::MergeNodes {
            source_a,
            source_b,
            target,
            conflict,
            transfer_edges,
            ..
        } => {
            f(source_a);
            f(source_b);
            f(target);
            if let MergeNodesConflictStrategy::SetExpressions(items) = conflict {
                for_each_set(items, f);
            }
            if let Some(ends) = transfer_edges {
                f(&mut ends.src);
                f(&mut ends.dst);
            }
        }
        LogicalOp::CloneNode {
            source,
            target,
            set_items,
            ..
        } => {
            f(source);
            f(target);
            for_each_set(set_items, f);
        }
        LogicalOp::RetypeNode {
            variable,
            set_items,
            remove_items,
            ..
        } => {
            f(variable);
            for_each_set(set_items, f);
            for_each_removed(remove_items, f);
        }
        LogicalOp::Merge {
            on_match,
            on_create,
            ..
        } => {
            for_each_set(on_match, f);
            for_each_set(on_create, f);
        }
        LogicalOp::Upsert {
            on_match,
            on_create,
            ..
        } => {
            for_each_set(on_match, f);
            for_each_below(on_create, f);
        }
        LogicalOp::ProcedureCall { yields, .. } => {
            for column in yields.iter_mut().flatten() {
                f(&mut column.variable);
            }
        }
        // The rest name no variable outside their expressions.
        _ => {}
    }
}

/// [`for_each_own`] over the whole tree of `op`.
fn for_each_below(op: &mut LogicalOp, f: &mut dyn FnMut(&mut String)) {
    for_each_own(op, f);
    op.for_each_input_mut(&mut |input| for_each_below(input, f));
}

fn for_each_transfer(transfer: &mut Option<TransferEdgesSpec>, f: &mut dyn FnMut(&mut String)) {
    if let Some(ends) = transfer {
        f(&mut ends.node_variable);
        f(&mut ends.target_variable);
    }
}

fn for_each_set(items: &mut [SetItem], f: &mut dyn FnMut(&mut String)) {
    for item in items {
        match item {
            SetItem::Property { variable, .. }
            | SetItem::PropertyPath { variable, .. }
            | SetItem::DocFunction { variable, .. }
            | SetItem::ReplaceProperties { variable, .. }
            | SetItem::MergeProperties { variable, .. }
            | SetItem::AddLabel { variable, .. } => f(variable),
        }
    }
}

fn for_each_removed(items: &mut [RemoveItem], f: &mut dyn FnMut(&mut String)) {
    for item in items {
        match item {
            RemoveItem::Property { variable, .. }
            | RemoveItem::PropertyPath { variable, .. }
            | RemoveItem::Label { variable, .. } => f(variable),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
