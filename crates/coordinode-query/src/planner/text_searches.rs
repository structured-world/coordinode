//! Which text searches of a statement have to agree with each other.

use std::sync::Arc;

use super::builder::{PlanError, op_children};
use super::logical::{LogicalOp, LogicalPlan, OpChild, ProjectItem};
use crate::plan::expr::{BinOp, Expr, ExprChild};

// Like computed grouping keys, this prefix cannot be a quoted Cypher name.
pub(crate) const SCORE_PREFIX: &str = "``bm25";
pub(crate) const SORT_SCORE_PREFIX: &str = "``bm25sort";

/// Bind each qualified score to its own posting stream before access-path
/// selection. Explicit projections carry private sort keys until ORDER BY.
pub(super) fn bind_scores(root: &mut LogicalOp) -> Result<(), PlanError> {
    bind_scope(root, &mut 0)?;
    Ok(())
}

fn bind_scope(op: &mut LogicalOp, next: &mut usize) -> Result<usize, PlanError> {
    // ORDER BY evaluates projected aliases. Carry its temporary slots
    // separately from scores a later clause still needs after WITH *.
    if let LogicalOp::Sort { input, items } = op
        && matches!(input.as_ref(), LogicalOp::Project { .. })
    {
        return bind_projected_order(input, items, next);
    }
    let searches = bind_children(op, next)?;
    match op {
        LogicalOp::TextFilter { .. } => Ok(searches + 1),
        _ if ends_score_scope(op) => Ok(0),
        _ => Ok(searches),
    }
}

fn bind_children(op: &mut LogicalOp, next: &mut usize) -> Result<usize, PlanError> {
    // Each operator visits its input before the expressions that read it.
    // Use this same traversal for projections, UNWIND, SET and call arguments.
    let mut source = None;
    let mut searches = 0;
    let mut result = Ok(());
    op.for_each_child_mut(&mut |child| {
        if result.is_err() {
            return;
        }
        match child {
            OpChild::Op(input) => match bind_scope(input, next) {
                Ok(count) => {
                    searches += count;
                    source = Some(input);
                }
                Err(error) => result = Err(error),
            },
            OpChild::Expr(expr) => {
                if searches > 0
                    && let Some(input) = source.as_deref_mut()
                {
                    result = bind_expr(expr, input, (searches > 1).then_some(&mut *next), None);
                }
            }
        }
    });
    result.map(|()| searches)
}

fn bind_projected_order(
    projection: &mut LogicalOp,
    items: &mut [crate::plan::SortItem],
    next: &mut usize,
) -> Result<usize, PlanError> {
    let searches = bind_children(projection, next)?;
    let wildcard = !ends_score_scope(projection);
    if searches > 0
        && let LogicalOp::Project {
            input,
            items: columns,
            ..
        } = projection
    {
        for item in items {
            let slots = (!wildcard || searches > 1).then_some(&mut *next);
            bind_expr(&mut item.expr, input, slots, Some(columns))?;
        }
    }
    Ok(if wildcard { searches } else { 0 })
}

fn ends_score_scope(op: &LogicalOp) -> bool {
    match op {
        LogicalOp::Project { items, .. } => !items.iter().any(|item| item.expr == Expr::Star),
        LogicalOp::Aggregate { .. } => true,
        _ => false,
    }
}

fn carry_score(columns: &mut Vec<ProjectItem>, name: &str, alias: &str) {
    if !columns
        .iter()
        .any(|column| column.alias.as_deref() == Some(alias))
    {
        columns.push(ProjectItem {
            expr: Expr::Variable(name.to_owned()),
            alias: Some(alias.to_owned()),
            group_key: None,
        });
    }
}

/// Resolve only aliases of the field's owner. An ORDER BY key can also
/// name an input that is absent from the returned columns.
fn source_field<'a>(
    field: &'a Expr,
    columns: &[ProjectItem],
) -> Result<std::borrow::Cow<'a, Expr>, PlanError> {
    use std::borrow::Cow;
    if let Expr::Property { base, .. } = field
        && let Expr::Variable(owner) = base.as_ref()
        && columns
            .iter()
            .any(|column| column.alias.as_ref() == Some(owner))
    {
        return super::builder::before_projection(field, columns)
            .map(Cow::Owned)
            .ok_or(PlanError::UnpairedTextScore);
    }
    Ok(Cow::Borrowed(field))
}

/// Count posting streams visible on the input row before access-path selection.
fn scope_search_count(op: &mut LogicalOp) -> usize {
    if ends_score_scope(op) {
        return 0;
    }
    let mut count = usize::from(matches!(op, LogicalOp::TextFilter { .. }));
    op.for_each_child_mut(&mut |child| {
        if let OpChild::Op(input) = child {
            count += scope_search_count(input);
        }
    });
    count
}

/// The map runs on correlated rows. Keep its private scores by omitting
/// the synthetic RETURN * when it would discard them.
pub(super) fn bind_collection(
    mut plan: LogicalPlan,
    map: &mut Expr,
) -> Result<LogicalPlan, PlanError> {
    if super::builder::neutral_expr_contains_call(map, &|name| name == "text_score")
        && let LogicalOp::Project { input, .. } = &mut plan.root
    {
        let count = scope_search_count(input);
        if count > 0 {
            // Slots already assigned to filters are numbered at most count.
            let mut next = count;
            bind_expr(map, input, (count > 1).then_some(&mut next), None)?;
            if count > 1
                && let LogicalOp::Project { input, .. } = plan.root
            {
                plan.root = *input;
            }
        }
    }
    Ok(plan)
}

fn bind_expr(
    expr: &mut Expr,
    input: &mut LogicalOp,
    mut slots: Option<&mut usize>,
    mut sort_columns: Option<&mut Vec<ProjectItem>>,
) -> Result<(), PlanError> {
    // Collection projections were bound against their own MATCH at lowering.
    if matches!(
        expr,
        Expr::CollectSubplan { .. } | Expr::PatternComprehension { .. }
    ) {
        return Ok(());
    }
    if let Expr::Call { name, args, .. } = expr
        && name == "text_score"
        && let [field, query, options @ ..] = args.as_slice()
    {
        let source = source_field(field, sort_columns.as_deref().map_or(&[], Vec::as_slice))?;
        let slot = score_column(input, &source, query, options, slots)
            .ok_or(PlanError::UnpairedTextScore)?;
        if let Some(name) = slot {
            *expr = Expr::Variable(if let Some(columns) = sort_columns {
                let alias = format!("{SORT_SCORE_PREFIX}{}", &name[SCORE_PREFIX.len()..]);
                carry_score(columns, name, &alias);
                alias
            } else {
                name.clone()
            });
        }
        return Ok(());
    }
    let mut result = Ok(());
    expr.for_each_child_mut(&mut |child| {
        if let ExprChild::Expr(child) = child
            && result.is_ok()
        {
            result = bind_expr(
                child,
                input,
                slots.as_deref_mut(),
                sort_columns.as_deref_mut(),
            );
        }
    });
    result
}

fn score_column<'a>(
    op: &'a mut LogicalOp,
    field: &Expr,
    term: &Expr,
    options: &[Expr],
    mut next: Option<&mut usize>,
) -> Option<&'a Option<String>> {
    if ends_score_scope(op) {
        return None;
    }
    match op {
        LogicalOp::TextFilter {
            input,
            text_expr,
            query,
            language,
            score_column: slot,
            ..
        } => {
            if field == text_expr
                && term == query
                && (options.is_empty() || options == language.as_slice())
            {
                if let Some(next) = next {
                    slot.get_or_insert_with(|| {
                        *next += 1;
                        format!("{SCORE_PREFIX}{next}")
                    });
                }
                Some(slot)
            } else {
                score_column(input, field, term, options, next)
            }
        }
        LogicalOp::Project { input, items, .. } => {
            // A wildcard keeps the binding, but the executor omits private
            // slots unless a later clause explicitly requests them.
            let source = source_field(field, items).ok()?;
            let slot = score_column(input, &source, term, options, next)?;
            if let Some(name) = slot {
                carry_score(items, name, name);
            }
            Some(slot)
        }
        other => {
            let mut found = None;
            other.for_each_child_mut(&mut |child| {
                if found.is_none()
                    && let OpChild::Op(input) = child
                {
                    found = score_column(input, field, term, options, next.as_deref_mut());
                }
            });
            found
        }
    }
}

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
