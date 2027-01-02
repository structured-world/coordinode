//! Which nodes the parts of a statement have to bring the revision of the
//! record of.
//!
//! A name means one binding between two projections: a projection starts the
//! names anew, and so does the body of a subquery. `UNWIND` and a subquery
//! call may give a name of the row they read to something else, so what is
//! below them is a part as well. Each part has its own demand: a name asked
//! about in one costs nothing to the reads of another that binds it to
//! something else.

use std::sync::Arc;

use rustc_hash::FxHashSet;

use super::builder::PlanError;
use super::logical::{LogicalOp, LogicalPlan, OpChild, ProjectItem};
use crate::function::ScalarFn;
use crate::plan::expr::{Expr, ExprChild};

type Names = FxHashSet<String>;

/// The variables one part of a plan has to bring the revisions of; never
/// empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskedRevisions {
    variables: Names,
}

impl AskedRevisions {
    /// The demand for `variables`; `None` for none of them.
    fn of_each(variables: Names) -> Option<Arc<Self>> {
        (!variables.is_empty()).then(|| Arc::new(Self { variables }))
    }

    /// Whether a node bound to `variable` has to bring its revision.
    pub fn of(&self, variable: &str) -> bool {
        self.variables.contains(variable)
    }

    /// Every such variable, in no order.
    pub fn variables(&self) -> impl Iterator<Item = &str> {
        self.variables.iter().map(String::as_str)
    }
}

/// Work out which nodes each part of `plan` is asked `recordVersion` of:
/// returned for the operators at its top, and set in every projection,
/// `UNWIND`, subquery call and collecting subquery for the operators below or
/// inside it. `None` where nothing is asked, whose reads are then the
/// ordinary ones. Asked once per statement text, not per run.
///
/// The variable of a comprehension, a quantifier or a `reduce` is an element
/// of a list, never a bound node, whatever its name means around it. A call on
/// one is made a call on its value, which no revision is looked up for.
///
/// # Errors
///
/// [`PlanError::RecordVersionArity`] for a call with other than one argument
/// and [`PlanError::RecordVersionDistinct`] for one with DISTINCT, whether or
/// not a row would ever reach it.
pub fn asked_revisions(plan: &mut LogicalPlan) -> Result<Option<Arc<AskedRevisions>>, PlanError> {
    let mut demand = Demand::default();
    let part = demand.part(&mut plan.root, Names::default());
    match demand.wrong_call {
        Some(refusal) => Err(refusal),
        None => Ok(AskedRevisions::of_each(part.asked)),
    }
}

/// What one part of a plan, and those below it, ask for.
struct Part {
    /// By the part's own operators and of the names they pass on.
    asked: Names,
    /// Of the outer row, by whichever part starts from it.
    lent: Names,
}

#[derive(Default)]
struct Demand {
    /// The list variables in scope around the expression being read.
    locals: Vec<String>,
    /// The other variables asked for in the part being read.
    asked: Names,
    /// Those of every part read since the enclosing subquery began.
    seen: Names,
    /// What the first call that is none is refused with.
    wrong_call: Option<PlanError>,
}

impl Demand {
    /// Read the part under `root`, whose rows are asked for `above`.
    ///
    /// Its operators are read before the parts below it, which have to pass on
    /// all it asks for.
    fn part(&mut self, root: &mut LogicalOp, above: Names) -> Part {
        let enclosing = core::mem::replace(&mut self.asked, above);
        let starts_lent = self.operators(root);
        let mut lent = Names::default();
        self.parts_below(root, &mut lent);
        let asked = core::mem::replace(&mut self.asked, enclosing);
        if starts_lent {
            lent.extend(asked.iter().cloned());
        }
        self.seen.extend(asked.iter().cloned());
        Part { asked, lent }
    }

    /// Read the expressions of the part's operators; whether one of them
    /// starts from the row the part is lent.
    fn operators(&mut self, op: &mut LogicalOp) -> bool {
        match op {
            LogicalOp::Project { .. }
            | LogicalOp::Unwind { .. }
            | LogicalOp::CallSubquery { .. } => false,
            LogicalOp::Empty => true,
            LogicalOp::Foreach {
                input, list, body, ..
            } => {
                self.expr(list);
                // The body starts from the row of the part itself.
                self.operators(body);
                self.operators(input)
            }
            op => {
                let mut lent = false;
                op.for_each_child_mut(&mut |child| match child {
                    OpChild::Op(op) => lent |= self.operators(op),
                    OpChild::Expr(expr) => self.expr(expr),
                });
                lent
            }
        }
    }

    /// Read the parts this one starts from, collecting what they ask of the
    /// outer row in `lent`.
    ///
    /// The rows of `UNWIND` and of a call keep the columns of the row they
    /// were made from, so this part asks for whatever those below them do: a
    /// projection drops what nobody asks for past it.
    fn parts_below(&mut self, op: &mut LogicalOp, lent: &mut Names) {
        match op {
            LogicalOp::Unwind {
                input,
                expr,
                variable,
                asked_revisions,
                ..
            } => {
                let mut above = self.asked.clone();
                above.remove(variable);
                let above = self.within(above, |demand| demand.expr(expr));
                *asked_revisions = self.row_below(input, above, lent);
            }
            LogicalOp::CallSubquery {
                input,
                body,
                optional,
                asked_revisions,
                body_revisions,
            } => {
                let called = self.part(body, self.asked.clone());
                let mut above = self.asked.clone();
                // An optional call keeps the row its body has none for.
                if !*optional {
                    for name in names_given(body) {
                        above.remove(name);
                    }
                }
                above.extend(called.lent);
                *body_revisions = AskedRevisions::of_each(called.asked);
                *asked_revisions = self.row_below(input, above, lent);
            }
            LogicalOp::Project {
                input,
                items,
                asked_revisions,
                ..
            } => {
                let above = self.below(items);
                let below = self.part(input, above);
                lent.extend(below.lent);
                *asked_revisions = AskedRevisions::of_each(below.asked);
            }
            op => op.for_each_child_mut(&mut |child| {
                if let OpChild::Op(op) = child {
                    self.parts_below(op, lent);
                }
            }),
        }
    }

    /// Read `input`, whose rows this part adds to and which it asks for
    /// `above`: the demand of its operators.
    fn row_below(
        &mut self,
        input: &mut LogicalOp,
        above: Names,
        lent: &mut Names,
    ) -> Option<Arc<AskedRevisions>> {
        let below = self.part(input, above);
        lent.extend(below.lent);
        self.asked.extend(below.asked.iter().cloned());
        AskedRevisions::of_each(below.asked)
    }

    /// What a projection of `items` asks its input for: the nodes its items
    /// call the function on, and those it passes on under an asked name.
    fn below(&mut self, items: &mut [ProjectItem]) -> Names {
        let mut names = Names::default();
        if items.iter().any(|item| item.expr == Expr::Star) {
            names.clone_from(&self.asked);
            for name in items.iter().filter_map(output_name) {
                names.remove(name);
            }
        }
        for item in items.iter() {
            if let Expr::Variable(node) = &item.expr
                && output_name(item).is_some_and(|name| self.asked.contains(name))
            {
                names.insert(node.clone());
            }
        }
        self.within(names, |demand| {
            for item in items {
                demand.expr(&mut item.expr);
            }
        })
    }

    /// `names` and what `read` finds asked for, apart from the part around.
    fn within(&mut self, names: Names, read: impl FnOnce(&mut Self)) -> Names {
        let enclosing = core::mem::replace(&mut self.asked, names);
        read(self);
        core::mem::replace(&mut self.asked, enclosing)
    }

    fn expr(&mut self, expr: &mut Expr) {
        if let Expr::Call {
            name,
            args,
            distinct,
        } = expr
            && ScalarFn::resolve(name) == Some(ScalarFn::RecordVersion)
        {
            let got = args.len();
            match args.as_mut_slice() {
                [argument] if !*distinct => self.argument(argument),
                [_] => {
                    self.wrong_call
                        .get_or_insert(PlanError::RecordVersionDistinct);
                }
                _ => {
                    self.wrong_call
                        .get_or_insert(PlanError::RecordVersionArity { got });
                }
            }
            return;
        }
        let outer = self.locals.len();
        match expr {
            Expr::ListComprehension {
                var,
                list,
                filter,
                map,
                ..
            } => {
                self.expr(list);
                self.locals.push(var.clone());
                for part in [filter, map].into_iter().flatten() {
                    self.expr(part);
                }
            }
            Expr::ListQuantifier {
                var,
                list,
                predicate,
                ..
            } => {
                self.expr(list);
                self.locals.push(var.clone());
                self.expr(predicate);
            }
            Expr::Reduce {
                acc,
                init,
                var,
                list,
                step,
                ..
            } => {
                self.expr(init);
                self.expr(list);
                self.locals.extend([acc.clone(), var.clone()]);
                self.expr(step);
            }
            Expr::CollectSubplan {
                subplan,
                projection: of_each,
                asked_revisions,
                ..
            }
            | Expr::PatternComprehension {
                subplan,
                map: of_each,
                asked_revisions,
                ..
            } => {
                let above = self.within(Names::default(), |demand| demand.expr(of_each));
                *asked_revisions = self.subquery(subplan, above);
            }
            other => other.for_each_child_mut(&mut |child| match child {
                ExprChild::Expr(e) => self.expr(e),
                // Only how many rows it has is read.
                ExprChild::Plan(plan) => {
                    self.subquery(plan, Names::default());
                }
            }),
        }
        self.locals.truncate(outer);
    }

    /// Read the subquery `plan`, whose rows are asked for `above`: what it
    /// asks for and does not bind itself is asked of the row it runs for.
    /// Returns the demand of its operators above its projection.
    fn subquery(&mut self, plan: &mut LogicalPlan, above: Names) -> Option<Arc<AskedRevisions>> {
        let enclosing = core::mem::take(&mut self.seen);
        let part = self.part(&mut plan.root, above);
        let asked = core::mem::replace(&mut self.seen, enclosing);
        if !asked.is_empty() {
            let mut bound = std::collections::HashSet::new();
            crate::executor::runner::collect_bound_vars(&plan.root, &mut bound);
            let free = asked.into_iter().filter(|name| !bound.contains(name));
            self.asked.extend(free);
        }
        AskedRevisions::of_each(part.asked)
    }

    /// The one argument of a call: a variable names what is asked for, a list
    /// variable is made its value, and anything else may hold calls itself.
    fn argument(&mut self, argument: &mut Expr) {
        match argument {
            Expr::Variable(variable) if self.locals.contains(variable) => {
                *argument = value_of(core::mem::replace(argument, Expr::Star));
            }
            Expr::Variable(variable) => {
                self.asked.insert(variable.clone());
            }
            other => self.expr(other),
        }
    }
}

/// The name a projection gives `item`, when it is one a statement can say.
fn output_name(item: &ProjectItem) -> Option<&str> {
    match (&item.alias, &item.expr) {
        (Some(alias), _) => Some(alias),
        (None, Expr::Variable(name)) => Some(name),
        _ => None,
    }
}

/// The names every row of the subquery `body` binds, as far as its last
/// projection says them.
fn names_given(mut body: &LogicalOp) -> impl Iterator<Item = &str> {
    while let LogicalOp::Sort { input, .. }
    | LogicalOp::Limit { input, .. }
    | LogicalOp::Skip { input, .. } = body
    {
        body = input;
    }
    let items: &[ProjectItem] = match body {
        LogicalOp::Project { items, .. } => items,
        _ => &[],
    };
    items.iter().filter_map(output_name)
}

/// `variable` as a value alone: the same value, null for null, that names no
/// binding.
fn value_of(variable: Expr) -> Expr {
    Expr::Call {
        name: "coalesce".to_owned(),
        args: vec![variable],
        distinct: false,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
