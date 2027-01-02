//! Putting expressions in place of names in another expression.
//!
//! A list expression binds names of its own: a comprehension and a quantifier
//! theirs over what they evaluate for each element, `reduce` two over its
//! step. Such a name hides one of the row, so what is read there under it is
//! left alone, and what is put there must not come to read it instead of the
//! row's: the local name is then changed, there and nowhere else.

use std::borrow::Cow;

use crate::plan::expr::{Expr, ExprChild, ExprChildRef};
use crate::plan::names;

/// What to put in place of a variable, or of a property of one.
pub(super) struct Replacement<'a> {
    /// The variable or property it is put for.
    pub(super) read: Expr,
    pub(super) by: Cow<'a, Expr>,
    /// Whether it may be evaluated where it is put, beside where it stands.
    pub(super) movable: bool,
}

/// The replacements to make in an expression, the first that fits a place.
pub(super) struct Substitution<'a> {
    pub(super) replacements: Vec<Replacement<'a>>,
    /// Whether to make them in what a subquery collects of its rows. Never in
    /// its own plan.
    pub(super) in_collected: bool,
}

impl Substitution<'_> {
    /// Makes the replacements in `expr`.
    ///
    /// # Errors
    ///
    /// The name of the first place whose replacement is not movable; `expr`
    /// is then changed in part.
    pub(super) fn make_in(&self, expr: &mut Expr) -> Result<(), String> {
        self.make(expr, &mut Vec::new())
    }

    /// The replacement for `expr` itself, below the local names `bound`.
    fn of(&self, expr: &Expr, bound: &[String]) -> Option<&Replacement<'_>> {
        let variable = variable_read(expr)?;
        if bound.iter().any(|name| name == variable) {
            return None;
        }
        self.replacements.iter().find(|r| r.read == *expr)
    }

    fn make(&self, expr: &mut Expr, bound: &mut Vec<String>) -> Result<(), String> {
        if let Some(replacement) = self.of(expr, bound) {
            if !replacement.movable {
                return Err(variable_read(expr).unwrap_or_default().to_owned());
            }
            *expr = Expr::clone(&replacement.by);
            return Ok(());
        }
        match expr {
            Expr::ListComprehension {
                var,
                list,
                filter,
                map,
                ..
            } => {
                self.make(list, bound)?;
                let mut inside: Vec<&mut Expr> = filter
                    .iter_mut()
                    .chain(map)
                    .map(|expr| &mut **expr)
                    .collect();
                self.make_inside(&mut [var], &mut inside, bound)
            }
            Expr::ListQuantifier {
                var,
                list,
                predicate,
                ..
            } => {
                self.make(list, bound)?;
                self.make_inside(&mut [var], &mut [&mut **predicate], bound)
            }
            Expr::Reduce {
                acc,
                init,
                var,
                list,
                step,
                ..
            } => {
                self.make(init, bound)?;
                self.make(list, bound)?;
                self.make_inside(&mut [acc, var], &mut [&mut **step], bound)
            }
            other if !self.in_collected && is_subquery(other) => Ok(()),
            other => {
                let mut made = Ok(());
                other.for_each_child_mut(&mut |child| {
                    if let ExprChild::Expr(child) = child
                        && made.is_ok()
                    {
                        made = self.make(child, bound);
                    }
                });
                made
            }
        }
    }

    /// [`Self::make`] in the expressions `inside` which the local `names`
    /// hold, each of those changed first where it would hide what is put.
    fn make_inside(
        &self,
        names: &mut [&mut String],
        inside: &mut [&mut Expr],
        bound: &mut Vec<String>,
    ) -> Result<(), String> {
        let outside = bound.len();
        bound.extend(names.iter().map(|name| (**name).clone()));
        let mut put = Vec::new();
        for expr in inside.iter() {
            for_each_free(expr, self.in_collected, bound, &mut |read, bound| {
                if let Some(replacement) = self.of(read, bound) {
                    add_free_names(&replacement.by, &mut put);
                }
            });
        }
        for at in 0..names.len() {
            let hiding = names[at].clone();
            if !put.contains(&hiding) {
                continue;
            }
            let mut taken = put.clone();
            taken.extend(names.iter().map(|name| (**name).clone()));
            for expr in inside.iter_mut() {
                names::for_each_in_expr(expr, &mut |name| taken.push(name.clone()));
            }
            let mut free = hiding.clone();
            while taken.contains(&free) {
                names::set_apart(&mut free);
            }
            for expr in inside.iter_mut() {
                rename(expr, &hiding, &free);
            }
            for name in names.iter_mut().filter(|name| ***name == hiding) {
                name.clone_from(&free);
            }
        }
        bound.truncate(outside);
        bound.extend(names.iter().map(|name| (**name).clone()));
        let made = inside
            .iter_mut()
            .try_for_each(|expr| self.make(expr, bound));
        bound.truncate(outside);
        made
    }
}

/// The variable `expr` is, or is a property of.
fn variable_read(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Variable(name) => Some(name),
        Expr::Property { base, .. } => match &**base {
            Expr::Variable(name) => Some(name),
            _ => None,
        },
        _ => None,
    }
}

fn is_subquery(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::ExistsSubplan(_)
            | Expr::CountSubplan(_)
            | Expr::CollectSubplan { .. }
            | Expr::PatternComprehension { .. }
    )
}

/// Calls `f` on `expr` and on each expression in it, with the local names
/// that hold there. In what a subquery collects too when `in_collected`.
fn for_each_free(
    expr: &Expr,
    in_collected: bool,
    bound: &mut Vec<String>,
    f: &mut dyn FnMut(&Expr, &[String]),
) {
    f(expr, bound);
    if !in_collected && is_subquery(expr) {
        return;
    }
    // Which children the local names hold in: all but the first ones.
    let (names, outside) = match expr {
        Expr::ListComprehension { var, .. } | Expr::ListQuantifier { var, .. } => (vec![var], 1),
        Expr::Reduce { acc, var, .. } => (vec![acc, var], 2),
        _ => (Vec::new(), usize::MAX),
    };
    let above = bound.len();
    let mut at = 0;
    let Ok(()) = expr.try_for_each_child(&mut |child| {
        if at == outside {
            bound.extend(names.iter().map(|name| (*name).clone()));
        }
        at += 1;
        if let ExprChildRef::Expr(child) = child {
            for_each_free(child, in_collected, bound, f);
        }
        Ok::<(), core::convert::Infallible>(())
    });
    bound.truncate(above);
}

/// Adds the names `expr` reads of the row to `names`: of a property the row
/// has as a column of its own, the variable too.
fn add_free_names(expr: &Expr, names: &mut Vec<String>) {
    for_each_free(expr, true, &mut Vec::new(), &mut |read, bound| {
        if let Expr::Variable(name) = read
            && !bound.contains(name)
        {
            let variable = name.split('.').next().unwrap_or(name);
            names.push(variable.to_owned());
            names.push(name.clone());
        }
    });
}

/// Has `expr` read `to` where it reads `from` of what is around it. No name in
/// it is `to`.
fn rename(expr: &mut Expr, from: &str, to: &str) {
    match expr {
        Expr::Variable(name) if name == from => to.clone_into(name),
        Expr::ListComprehension { var, list, .. } | Expr::ListQuantifier { var, list, .. }
            if var == from =>
        {
            rename(list, from, to);
        }
        Expr::Reduce {
            acc,
            init,
            var,
            list,
            ..
        } if acc == from || var == from => {
            rename(init, from, to);
            rename(list, from, to);
        }
        other => other.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(child) => rename(child, from, to),
            // Every one of the name in a plan: it stays one name there.
            ExprChild::Plan(plan) => names::for_each_in_op(&mut plan.root, &mut |name| {
                if name == from {
                    to.clone_into(name);
                }
            }),
        }),
    }
}

#[cfg(test)]
mod tests;
