//! Which nodes the parts of a statement have to bring the revision of the
//! record of.
//!
//! A name means one binding between two projections: a projection starts the
//! names anew, and so does the body of a subquery. Each such part has its own
//! demand, so a name asked about in one part costs nothing to the reads of
//! another that binds it to something else.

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
/// returned for the operators above its first projections, and set in every
/// projection, subquery call and collecting subquery for the operators below
/// or inside it. `None` where nothing is asked, whose reads are then the
/// ordinary ones. Asked once per statement text, not per run.
///
/// The variable of a comprehension, a quantifier or a `reduce` is an element
/// of a list, never a bound node, whatever its name means around it. A call on
/// one is made a call on its value, which no revision is looked up for.
///
/// # Errors
///
/// [`PlanError::RecordVersionArity`] for a call with other than one argument,
/// whether or not a row would ever reach it.
pub fn asked_revisions(plan: &mut LogicalPlan) -> Result<Option<Arc<AskedRevisions>>, PlanError> {
    let mut demand = Demand::default();
    let part = demand.part(&mut plan.root, Names::default());
    match demand.wrong_arity {
        Some(got) => Err(PlanError::RecordVersionArity { got }),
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
    /// How many arguments the first call without exactly one was given.
    wrong_arity: Option<usize>,
}

impl Demand {
    /// Read the part under `root`, whose rows are asked for `above`.
    ///
    /// Its operators are read before the bodies they call, which may ask for
    /// more of the row they are lent, and both before the projections it
    /// starts from, which have to pass on all of it.
    fn part(&mut self, root: &mut LogicalOp, above: Names) -> Part {
        let enclosing = core::mem::replace(&mut self.asked, above);
        let starts_lent = self.operators(root);
        self.bodies(root);
        let mut lent = Names::default();
        self.projections(root, &mut lent);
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
            LogicalOp::Project { .. } => false,
            LogicalOp::Empty => true,
            LogicalOp::CallSubquery { input, .. } => self.operators(input),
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

    /// Read the bodies of the part's subquery calls, the last called first:
    /// it may be lent what an earlier one returns.
    fn bodies(&mut self, op: &mut LogicalOp) {
        match op {
            LogicalOp::Project { .. } => {}
            LogicalOp::CallSubquery {
                input,
                body,
                asked_revisions,
                ..
            } => {
                let called = self.part(body, self.asked.clone());
                self.asked.extend(called.lent);
                *asked_revisions = AskedRevisions::of_each(called.asked);
                self.bodies(input);
            }
            op => op.for_each_child_mut(&mut |child| {
                if let OpChild::Op(op) = child {
                    self.bodies(op);
                }
            }),
        }
    }

    /// Read what is below the projections the part starts from, collecting
    /// what it asks of the outer row in `lent`.
    fn projections(&mut self, op: &mut LogicalOp, lent: &mut Names) {
        match op {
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
            LogicalOp::CallSubquery { input, .. } => self.projections(input, lent),
            op => op.for_each_child_mut(&mut |child| {
                if let OpChild::Op(op) = child {
                    self.projections(op, lent);
                }
            }),
        }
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
        if let Expr::Call { name, args, .. } = expr
            && ScalarFn::resolve(name) == Some(ScalarFn::RecordVersion)
        {
            match args.as_mut_slice() {
                [argument] => self.argument(argument),
                _ => {
                    self.wrong_arity.get_or_insert(args.len());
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
            }
            | Expr::PatternComprehension {
                subplan,
                map: of_each,
                asked_revisions,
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
