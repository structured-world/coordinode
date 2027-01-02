//! Which variables a subquery reads of the rows around it.
//!
//! A subquery is joined to the row it is evaluated for by the names both
//! bind, so its pattern reads a variable by naming it again:
//! `COUNT { MATCH (s)-->() }` reads `s`. Whether a name is one of the row's is
//! the caller's to tell.

use super::builder::op_children;
use super::logical::LogicalOp;
use crate::plan::expr::{Expr, ExprChildRef};

/// The names the subqueries in `op`, and in the operators it reads from, use.
pub(crate) fn names_in_subqueries(op: &LogicalOp) -> Vec<&str> {
    let mut reads = Reads::default();
    reads.operator(op, false);
    reads.names
}

/// The names `expr` uses, in its subqueries as outside them.
pub(crate) fn names_read(expr: &Expr) -> Vec<&str> {
    let mut reads = Reads::default();
    reads.expr(expr, true);
    reads.names
}

/// Whether `expr` holds a subquery.
pub(crate) fn holds_subquery(expr: &Expr) -> bool {
    expr.try_for_each_child(&mut |child| match child {
        ExprChildRef::Expr(child) if !holds_subquery(child) => Ok(()),
        _ => Err(()),
    })
    .is_err()
}

/// Whether `name`, one an expression reads, is `variable` or carries its
/// property: `n.age` reads `n`. A quoted variable may hold dots itself.
pub(crate) fn reads_variable(name: &str, variable: &str) -> bool {
    name.strip_prefix(variable)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

#[derive(Default)]
struct Reads<'e> {
    names: Vec<&'e str>,
    /// What the list expressions around bind: an element is not the row's.
    elements: Vec<&'e str>,
}

impl<'e> Reads<'e> {
    fn keep(&mut self, name: &'e str) {
        let element = self.elements.iter().any(|own| reads_variable(name, own));
        if !name.is_empty() && !element {
            self.names.push(name);
        }
    }

    /// Takes the names of `expr`, all of them or, not yet `inside` a subquery,
    /// those of its subqueries.
    fn expr(&mut self, expr: &'e Expr, inside: bool) {
        let enclosing = self.elements.len();
        match expr {
            Expr::Variable(name) if inside => self.keep(name),
            Expr::ListComprehension {
                var,
                list,
                filter,
                map,
                ..
            } => {
                self.expr(list, inside);
                self.elements.push(var);
                for of_element in [filter, map].into_iter().flatten() {
                    self.expr(of_element, inside);
                }
            }
            Expr::ListQuantifier {
                var,
                list,
                predicate,
                ..
            } => {
                self.expr(list, inside);
                self.elements.push(var);
                self.expr(predicate, inside);
            }
            Expr::Reduce {
                acc,
                init,
                var,
                list,
                step,
                ..
            } => {
                self.expr(init, inside);
                self.expr(list, inside);
                self.elements.extend([acc.as_str(), var.as_str()]);
                self.expr(step, inside);
            }
            other => {
                // What a subquery collects is evaluated over its own rows.
                let inside = inside
                    || matches!(
                        other,
                        Expr::CollectSubplan { .. } | Expr::PatternComprehension { .. }
                    );
                let Ok(()) = other.try_for_each_child(&mut |child| {
                    match child {
                        ExprChildRef::Expr(child) => self.expr(child, inside),
                        ExprChildRef::Plan(plan) => self.operator(&plan.root, true),
                    }
                    Ok::<_, core::convert::Infallible>(())
                });
            }
        }
        self.elements.truncate(enclosing);
    }

    /// Takes the names of the expressions of `op` as [`Self::expr`] does, and
    /// `inside` a subquery those its pattern binds.
    fn operator(&mut self, op: &'e LogicalOp, inside: bool) {
        if inside {
            self.bound_by(op);
        }
        match op {
            LogicalOp::NodeScan {
                property_filters, ..
            } => self.exprs(property_filters.iter().map(|(_, value)| value), inside),
            LogicalOp::Traverse {
                target_filters,
                edge_filters,
                ..
            } => {
                let filters = target_filters.iter().chain(edge_filters);
                self.exprs(filters.map(|(_, value)| value), inside);
            }
            LogicalOp::IndexScan { value_expr, .. } => self.expr(value_expr, inside),
            LogicalOp::Filter { predicate, .. } => self.expr(predicate, inside),
            LogicalOp::Unwind { expr, .. } => self.expr(expr, inside),
            LogicalOp::Project { items, .. } => {
                self.exprs(items.iter().map(|item| &item.expr), inside);
            }
            LogicalOp::ProcedureCall { args, filter, .. } => {
                self.exprs(args.iter().chain(filter), inside);
            }
            LogicalOp::TextFilter { text_expr, .. }
            | LogicalOp::TextPredicate { text_expr, .. } => {
                self.expr(text_expr, inside);
            }
            LogicalOp::VectorFilter {
                vector_expr: first,
                query_vector: second,
                ..
            }
            | LogicalOp::EdgeVectorSearch {
                vector_expr: first,
                query_vector: second,
                ..
            }
            | LogicalOp::EncryptedFilter {
                field_expr: first,
                token_expr: second,
                ..
            } => self.exprs([first, second], inside),
            _ => {}
        }
        for input in op_children(op) {
            self.operator(input, inside);
        }
    }

    fn exprs(&mut self, exprs: impl IntoIterator<Item = &'e Expr>, inside: bool) {
        for expr in exprs {
            self.expr(expr, inside);
        }
    }

    fn bound_by(&mut self, op: &'e LogicalOp) {
        match op {
            LogicalOp::NodeScan { variable, .. } | LogicalOp::IndexScan { variable, .. } => {
                self.keep(variable);
            }
            LogicalOp::HnswScan { binding, .. } | LogicalOp::TextIndexScan { binding, .. } => {
                self.keep(binding);
            }
            LogicalOp::Traverse {
                target_variable,
                edge_variable,
                path_variable,
                ..
            } => {
                self.keep(target_variable);
                for name in [edge_variable, path_variable].into_iter().flatten() {
                    self.keep(name);
                }
            }
            LogicalOp::ShortestPath { path_variable, .. } => self.keep(path_variable),
            _ => {}
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
