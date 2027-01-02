//! The names of variables in a statement, given the form a plan has them in.
//!
//! A statement keeps its names as written; a plan has no variable with a dot
//! ([`crate::plan::names`]). They are told apart here, before the planner
//! compares any name with a property beside its variable.

use std::borrow::Cow;

use crate::cypher::ast::{
    CallYield, Clause, Expr, MapProjectionItem, MatchClause, MergeNodesConflictStrategy, Pattern,
    PatternElement, Query, RemoveItem, ReturnItem, SetItem, TransferEdgesSpec,
};
use crate::plan::names::of_variable;

/// `query` with its variables named as a plan names them: itself, unless a
/// name in it is written with a dot.
pub(crate) fn as_planned(query: &Query) -> Cow<'_, Query> {
    let mut dotted = false;
    read::query(query, &mut |name| dotted |= name.contains('.'));
    if !dotted {
        return Cow::Borrowed(query);
    }
    let mut query = query.clone();
    write::query(&mut query, &mut |name| {
        *name = of_variable(core::mem::take(name));
    });
    Cow::Owned(query)
}

/// The walk over every name of a variable, once to read them and once to
/// change them: one text, so that neither passes over what the other sees.
macro_rules! walk {
    ($module:ident $(, $mutable:tt)?) => {
        mod $module {
            use super::*;

            type Names<'f> = &'f mut dyn FnMut(& $($mutable)? String);

            pub(super) fn query(query: & $($mutable)? Query, f: Names<'_>) {
                clauses(& $($mutable)? query.clauses, f);
                for branch in & $($mutable)? query.unions {
                    clauses(& $($mutable)? branch.clauses, f);
                }
            }

            fn clauses(clauses: & $($mutable)? [Clause], f: Names<'_>) {
                for each in clauses {
                    clause(each, f);
                }
            }

            fn clause(clause: & $($mutable)? Clause, f: Names<'_>) {
                match clause {
                    Clause::Match(c) | Clause::OptionalMatch(c) => match_clause(c, f),
                    Clause::Where(e) | Clause::Skip(e) | Clause::Limit(e)
                    | Clause::AsOfTimestamp(e) => expr(e, f),
                    Clause::Return(c) => return_items(& $($mutable)? c.items, f),
                    Clause::With(c) => {
                        return_items(& $($mutable)? c.items, f);
                        exprs(& $($mutable)? c.where_clause, f);
                    }
                    Clause::Unwind(c) => {
                        expr(& $($mutable)? c.expr, f);
                        f(& $($mutable)? c.variable);
                    }
                    Clause::OrderBy(items) => {
                        for item in items {
                            expr(& $($mutable)? item.expr, f);
                        }
                    }
                    Clause::Call(c) => {
                        exprs(& $($mutable)? c.args, f);
                        if let Some(CallYield::Items { items, filter }) = & $($mutable)? c.yields {
                            for item in items {
                                names(& $($mutable)? item.alias, f);
                            }
                            exprs(filter, f);
                        }
                    }
                    Clause::Create(c) => patterns(& $($mutable)? c.patterns, f),
                    Clause::Merge(c) | Clause::MergeMany(c) => {
                        pattern(& $($mutable)? c.pattern, f);
                        set_items(& $($mutable)? c.on_match, f);
                        set_items(& $($mutable)? c.on_create, f);
                    }
                    Clause::Upsert(c) => {
                        pattern(& $($mutable)? c.pattern, f);
                        set_items(& $($mutable)? c.on_match, f);
                        patterns(& $($mutable)? c.on_create, f);
                    }
                    Clause::Delete(c) => exprs(& $($mutable)? c.exprs, f),
                    Clause::DetachDocument(c) => {
                        f(& $($mutable)? c.source_variable);
                        f(& $($mutable)? c.target_variable);
                        names(& $($mutable)? c.edge_variable, f);
                        transfer(& $($mutable)? c.transfer, f);
                    }
                    Clause::AttachDocument(c) => {
                        f(& $($mutable)? c.source_variable);
                        f(& $($mutable)? c.target_variable);
                        f(& $($mutable)? c.target_property_variable);
                        names(& $($mutable)? c.edge_variable, f);
                        transfer(& $($mutable)? c.transfer, f);
                    }
                    Clause::MergeNodes(c) => {
                        f(& $($mutable)? c.source_a);
                        f(& $($mutable)? c.source_b);
                        f(& $($mutable)? c.target);
                        if let MergeNodesConflictStrategy::SetExpressions(items) =
                            & $($mutable)? c.conflict
                        {
                            set_items(items, f);
                        }
                        if let Some(ends) = & $($mutable)? c.transfer_edges {
                            f(& $($mutable)? ends.src);
                            f(& $($mutable)? ends.dst);
                        }
                    }
                    Clause::CloneNode(c) => {
                        f(& $($mutable)? c.source);
                        f(& $($mutable)? c.target);
                        set_items(& $($mutable)? c.set_items, f);
                        exprs(& $($mutable)? c.as_of, f);
                    }
                    Clause::RedirectEdges(c) => {
                        f(& $($mutable)? c.source);
                        f(& $($mutable)? c.target);
                    }
                    Clause::RetypeNode(c) => {
                        f(& $($mutable)? c.variable);
                        set_items(& $($mutable)? c.set_items, f);
                        remove_items(& $($mutable)? c.remove_items, f);
                    }
                    Clause::Set(items, _) => set_items(items, f),
                    Clause::Remove(items) => remove_items(items, f),
                    Clause::Foreach(c) => {
                        f(& $($mutable)? c.variable);
                        expr(& $($mutable)? c.list, f);
                        clauses(& $($mutable)? c.body, f);
                    }
                    Clause::CallSubquery(c) => clauses(& $($mutable)? c.body, f),
                    // Definitions, which bind nothing.
                    Clause::AlterLabel(_)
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
                    | Clause::ShowNamespaces
                    | Clause::Access(_)
                    | Clause::CreateVectorIndex(_)
                    | Clause::DropVectorIndex(_)
                    | Clause::CreateEdgeType(_)
                    | Clause::CreateNodeType(_)
                    | Clause::CreateTable(_)
                    | Clause::DropTable(_)
                    | Clause::CreateTrigger(_)
                    | Clause::DropTrigger(_)
                    | Clause::ShowTriggers
                    | Clause::ShowSessions
                    | Clause::ShowTransactions
                    | Clause::ShowChangeStreams
                    | Clause::AlterTrigger(_) => {}
                }
            }

            fn names(names: & $($mutable)? Option<String>, f: Names<'_>) {
                for name in names {
                    f(name);
                }
            }

            fn match_clause(clause: & $($mutable)? MatchClause, f: Names<'_>) {
                patterns(& $($mutable)? clause.patterns, f);
                exprs(& $($mutable)? clause.where_clause, f);
            }

            fn patterns(patterns: & $($mutable)? [Pattern], f: Names<'_>) {
                for each in patterns {
                    pattern(each, f);
                }
            }

            fn pattern(pattern: & $($mutable)? Pattern, f: Names<'_>) {
                names(& $($mutable)? pattern.path_variable, f);
                for element in & $($mutable)? pattern.elements {
                    let (variable, properties) = match element {
                        PatternElement::Node(n) => {
                            (& $($mutable)? n.variable, & $($mutable)? n.properties)
                        }
                        PatternElement::Relationship(r) => {
                            (& $($mutable)? r.variable, & $($mutable)? r.properties)
                        }
                    };
                    names(variable, f);
                    for (_, value) in properties {
                        expr(value, f);
                    }
                }
            }

            fn return_items(items: & $($mutable)? [ReturnItem], f: Names<'_>) {
                for item in items {
                    expr(& $($mutable)? item.expr, f);
                    names(& $($mutable)? item.alias, f);
                }
            }

            fn transfer(spec: & $($mutable)? Option<TransferEdgesSpec>, f: Names<'_>) {
                if let Some(spec) = spec {
                    f(& $($mutable)? spec.node_variable);
                    f(& $($mutable)? spec.target_variable);
                    expr(& $($mutable)? spec.predicate, f);
                }
            }

            fn set_items(items: & $($mutable)? [SetItem], f: Names<'_>) {
                for item in items {
                    match item {
                        SetItem::Property { variable, expr: value, .. }
                        | SetItem::PropertyPath { variable, expr: value, .. }
                        | SetItem::DocFunction { variable, value_expr: value, .. }
                        | SetItem::ReplaceProperties { variable, expr: value }
                        | SetItem::MergeProperties { variable, expr: value } => {
                            f(variable);
                            expr(value, f);
                        }
                        SetItem::AddLabel { variable, .. } => f(variable),
                    }
                }
            }

            fn remove_items(items: & $($mutable)? [RemoveItem], f: Names<'_>) {
                for item in items {
                    match item {
                        RemoveItem::Property { variable, .. }
                        | RemoveItem::PropertyPath { variable, .. }
                        | RemoveItem::Label { variable, .. } => f(variable),
                    }
                }
            }

            fn exprs<'e>(
                exprs: impl IntoIterator<Item = &'e $($mutable)? Expr>,
                f: Names<'_>,
            ) {
                for each in exprs {
                    expr(each, f);
                }
            }

            fn expr(of: & $($mutable)? Expr, f: Names<'_>) {
                match of {
                    Expr::Variable(name) => f(name),
                    Expr::Literal(_) | Expr::Parameter(_) | Expr::Star => {}
                    Expr::PropertyAccess { expr: e, .. }
                    | Expr::UnaryOp { expr: e, .. }
                    | Expr::IsNull { expr: e, .. }
                    | Expr::IsTyped { expr: e, .. } => expr(e, f),
                    Expr::BinaryOp { left: a, right: b, .. }
                    | Expr::In { expr: a, list: b }
                    | Expr::StringMatch { expr: a, pattern: b, .. }
                    | Expr::Subscript { expr: a, index: b } => {
                        expr(a, f);
                        expr(b, f);
                    }
                    Expr::FunctionCall { args: items, .. } | Expr::List(items) => exprs(items, f),
                    Expr::MapLiteral(entries) => {
                        for (_, value) in entries {
                            expr(value, f);
                        }
                    }
                    Expr::MapProjection { expr: e, items } => {
                        expr(e, f);
                        for item in items {
                            if let MapProjectionItem::Computed(_, value) = item {
                                expr(value, f);
                            }
                        }
                    }
                    Expr::Case { operand, when_clauses, else_clause } => {
                        for e in operand {
                            expr(e, f);
                        }
                        for (when, then) in when_clauses {
                            expr(when, f);
                            expr(then, f);
                        }
                        for e in else_clause {
                            expr(e, f);
                        }
                    }
                    Expr::Slice { expr: e, start, end } => {
                        expr(e, f);
                        for bound in [start, end].into_iter().flatten() {
                            expr(bound, f);
                        }
                    }
                    Expr::PatternPredicate(p) => pattern(p, f),
                    Expr::ExistsSubquery(c) | Expr::CountSubquery(c) => match_clause(c, f),
                    Expr::CollectSubquery { match_clause: c, expr: e } => {
                        match_clause(c, f);
                        expr(e, f);
                    }
                    Expr::PatternComprehension { pattern: p, where_clause, map } => {
                        pattern(p, f);
                        for e in where_clause {
                            expr(e, f);
                        }
                        expr(map, f);
                    }
                    Expr::ListComprehension { var, list, pred, map } => {
                        f(var);
                        expr(list, f);
                        for e in [pred, map].into_iter().flatten() {
                            expr(e, f);
                        }
                    }
                    Expr::ListPredicate { var, list, pred, .. } => {
                        f(var);
                        expr(list, f);
                        expr(pred, f);
                    }
                    Expr::Reduce { acc, init, var, list, expr: step } => {
                        f(acc);
                        f(var);
                        for e in [init, list, step] {
                            expr(e, f);
                        }
                    }
                }
            }
        }
    };
}

walk!(read);
walk!(write, mut);

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
