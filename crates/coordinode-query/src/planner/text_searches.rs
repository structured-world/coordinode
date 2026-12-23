//! Which text searches of a statement have to agree with each other.

use std::sync::Arc;

use super::builder::op_children;
use super::logical::{LogicalOp, LogicalPlan};
use crate::plan::expr::{BinOp, Expr};

/// The text searches a statement makes, when it makes more than one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedSearches {
    /// What is searched, each once.
    pub searched: Vec<SearchedText>,
    /// Whether some predicate names the valid-time instant a variable reads
    /// at, so that searches may run at other instants than the statement's.
    pub names_instants: bool,
}

/// A text property a statement searches.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SearchedText {
    /// The label the plan proves the searched nodes carry; `None` when only
    /// the rows that come tell it.
    pub label: Option<String>,
    /// The property.
    pub property: String,
}

/// The text searches of `plan`, in its operators and in their subqueries,
/// when it searches more than once; `None` when it searches once or not at
/// all, so no two answers can disagree. Asked once per statement text, not
/// per run. The plan is only read.
pub fn shared_text_searches(plan: &mut LogicalPlan) -> Option<Arc<SharedSearches>> {
    let mut found = Found::default();
    found.plan(&mut plan.root, false);
    if found.searches < 2 {
        return None;
    }
    found.searched.sort_unstable();
    found.searched.dedup();
    Some(Arc::new(SharedSearches {
        searched: found.searched,
        names_instants: found.names_instants,
    }))
}

/// The label every row of `input` proves for the node whose property `text`
/// is: that of the one operator binding its variable below, when its pattern
/// names exactly one and nothing in between may bind the name again or change
/// the node's labels.
pub(crate) fn proven_label<'p>(input: &'p LogicalOp, text: &Expr) -> Option<&'p str> {
    let Expr::Property { base, .. } = text else {
        return None;
    };
    let Expr::Variable(variable) = base.as_ref() else {
        return None;
    };
    match binding(input, variable) {
        Binding::Carries(label) => Some(label),
        Binding::None | Binding::Unknown => None,
    }
}

/// How the rows of an operator bind a variable.
enum Binding<'p> {
    /// Not at all.
    None,
    /// To a node carrying this label.
    Carries(&'p str),
    /// To something whose label the plan does not tell.
    Unknown,
}

fn binding<'p>(op: &'p LogicalOp, variable: &str) -> Binding<'p> {
    let of = |bound: &str, labels: &'p [String]| match labels {
        _ if bound != variable => Binding::None,
        [label] => Binding::Carries(label),
        _ => Binding::Unknown,
    };
    match op {
        LogicalOp::NodeScan {
            variable, labels, ..
        } => of(variable, labels),
        LogicalOp::IndexScan {
            variable, label, ..
        } => of(variable, core::slice::from_ref(label)),
        LogicalOp::HnswScan { binding, label, .. }
        | LogicalOp::TextIndexScan { binding, label, .. } => {
            of(binding, core::slice::from_ref(label))
        }
        LogicalOp::Traverse {
            input,
            target_variable,
            target_labels,
            edge_variable,
            path_variable,
            ..
        } => {
            if target_variable == variable {
                of(target_variable, target_labels)
            } else if edge_variable.as_deref() == Some(variable)
                || path_variable.as_deref() == Some(variable)
            {
                Binding::Unknown
            } else {
                binding(input, variable)
            }
        }
        LogicalOp::Filter { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::VectorFilter { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::RankFuse { input, .. } => binding(input, variable),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            match (binding(left, variable), binding(right, variable)) {
                (one, Binding::None) | (Binding::None, one) => one,
                _ => Binding::Unknown,
            }
        }
        // The rest project the names anew, write, or read rows made
        // elsewhere.
        _ => Binding::Unknown,
    }
}

/// Hand `f` each variable a conjunct of `predicate` names the valid-time
/// instant of, with the expression of that instant.
pub(crate) fn for_each_instant(predicate: &Expr, f: &mut dyn FnMut(&str, &Expr)) {
    match predicate {
        Expr::Binary {
            left,
            op: BinOp::And,
            right,
        } => {
            for_each_instant(left, f);
            for_each_instant(right, f);
        }
        Expr::Call { name, args, .. } if name.eq_ignore_ascii_case("temporal_active_at") => {
            if let [Expr::Variable(variable), at] = args.as_slice() {
                f(variable, at);
            }
        }
        _ => {}
    }
}

/// [`for_each_instant`] over every predicate of the plan under `root`, those
/// of its subqueries too. The plan is only read.
pub(crate) fn for_each_instant_of(root: &mut LogicalOp, f: &mut dyn FnMut(&str, &Expr)) {
    root.for_each_expr_mut(&mut |expr| {
        for_each_instant(expr, f);
        expr.for_each_subplan_mut(&mut |plan| for_each_instant_of(&mut plan.root, f));
    });
}

#[derive(Default)]
struct Found {
    /// One in a part of the plan that runs once per row counts as two.
    searches: usize,
    searched: Vec<SearchedText>,
    names_instants: bool,
}

impl Found {
    fn plan(&mut self, root: &mut LogicalOp, repeated: bool) {
        self.op(root, repeated);
        // Every expression of the tree, whatever operator holds it; a
        // subquery in one runs for each row.
        root.for_each_expr_mut(&mut |expr| {
            for_each_instant(expr, &mut |_, _| self.names_instants = true);
            expr.for_each_subplan_mut(&mut |plan| self.plan(&mut plan.root, true));
        });
    }

    fn op(&mut self, op: &LogicalOp, repeated: bool) {
        match op {
            LogicalOp::TextFilter {
                text_expr, label, ..
            } => self.search(label.as_deref(), text_expr, repeated),
            LogicalOp::TextIndexScan {
                label, property, ..
            } => self.named(Some(label), property, repeated),
            LogicalOp::RankFuse { input, methods, .. } => {
                for method in methods {
                    self.search(proven_label(input, method), method, repeated);
                }
            }
            LogicalOp::Foreach { input, body, .. }
            | LogicalOp::CallSubquery { input, body, .. } => {
                self.op(input, repeated);
                return self.op(body, true);
            }
            LogicalOp::MaxSimTopK { input, .. } => return self.op(input, repeated),
            LogicalOp::NodeCountFromCounter { fallback, .. } => return self.op(fallback, repeated),
            _ => {}
        }
        for child in op_children(op) {
            self.op(child, repeated);
        }
    }

    /// A search of the property `expr` reads off a variable. Any other
    /// expression is no index's.
    fn search(&mut self, label: Option<&str>, expr: &Expr, repeated: bool) {
        if let Expr::Property { base, key } = expr
            && matches!(base.as_ref(), Expr::Variable(_))
        {
            self.named(label, key, repeated);
        }
    }

    fn named(&mut self, label: Option<&str>, property: &str, repeated: bool) {
        self.searches += if repeated { 2 } else { 1 };
        self.searched.push(SearchedText {
            label: label.map(str::to_owned),
            property: property.to_owned(),
        });
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
