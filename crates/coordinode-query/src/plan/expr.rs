//! Neutral expression IR.
//!
//! A language-agnostic expression tree the executor evaluates and the planner
//! reasons over. Scalar and collection forms are dialect-independent (every
//! supported language has analogues). The graph-subquery forms carry an
//! already-lowered neutral subplan rather than a dialect parse tree, so the
//! executor runs the subplan directly instead of re-parsing a dialect clause.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, MemoryCharge};
use coordinode_core::graph::types::Value;

use super::origin::Told;
use crate::planner::logical::LogicalPlan;
use crate::planner::record_revisions::AskedRevisions;

/// Binary operator over two expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Modulo,
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
    Xor,
}

/// Unary operator over one expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Not,
    Neg,
}

/// String-matching operator (`STARTS WITH` / `ENDS WITH` / `CONTAINS` / regex).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrOp {
    StartsWith,
    EndsWith,
    Contains,
    /// Whole-string regex match.
    Regex,
}

/// List-quantifier kind for `all` / `any` / `none` / `single` predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantifier {
    All,
    Any,
    None,
    Single,
}

/// What the elements of a list identify.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ElementKind {
    /// Nothing: they are values, a number or a map among them.
    #[default]
    Value,
    /// Nodes, by their ids.
    Node,
    /// Relationships, by the maps `relationships(p)` makes of them.
    Relationship,
    /// Not all the same: each is told while the list is evaluated.
    Differs,
}

/// What a comprehension, a quantifier, `reduce`, UNWIND or FOREACH knows of
/// the elements it binds. The planner tells it from where the statement takes
/// the list, since an id looks like any other number, and a relationship like
/// any other map.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Elements {
    /// What they identify.
    pub kind: ElementKind,
    /// Whether what reads it from a row asks for a part of it: a subquery
    /// evaluated for each, what follows an UNWIND, the body of a FOREACH.
    /// Only told of elements that have parts in storage.
    pub asked_in_rows: bool,
    /// Whether a later clause changes it by the name it is bound to, or by one
    /// it is passed on under: the row then has to tell what it is.
    pub changed_in_rows: bool,
    /// Where the list takes them from, where they are not all the same or are
    /// nodes in the versions rows bind.
    pub list: Option<Box<Told>>,
}

impl Elements {
    /// Of a list of ordinary values.
    pub const VALUES: Self = Self {
        kind: ElementKind::Value,
        asked_in_rows: false,
        changed_in_rows: false,
        list: None,
    };

    /// Whether a row that binds one needs more of it than its value.
    pub(crate) fn used_in_rows(&self) -> bool {
        self.asked_in_rows || self.changed_in_rows
    }
}

/// What a `reduce` whose accumulator holds nodes or relationships its step
/// asks for knows of it, where that is not the same at every step.
#[derive(Debug, Clone, PartialEq)]
pub struct Accumulated {
    /// Where the first value comes from.
    pub init: Told,
    /// Where each step takes the next one from.
    pub step: Told,
    /// Whether a subquery in the step asks for a part of it.
    pub asked_by_subquery: bool,
}

/// One entry of a map projection: a property shorthand or a computed entry.
#[derive(Debug, Clone, PartialEq)]
pub enum MapProjItem {
    /// `.name` shorthand: includes `name: base.name`.
    Property(String),
    /// `alias: expression`.
    Computed(String, Expr),
}

/// A neutral expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Literal value.
    Literal(Value),
    /// Bound parameter, by name.
    Parameter(String),
    /// Variable reference, by name.
    Variable(String),
    /// Property access `base.key`.
    Property { base: Box<Expr>, key: String },
    /// Binary operation `left op right`.
    Binary {
        left: Box<Expr>,
        op: BinOp,
        right: Box<Expr>,
    },
    /// Unary operation `op operand`.
    Unary { op: UnOp, operand: Box<Expr> },
    /// Function / aggregate call.
    Call {
        name: String,
        args: Vec<Expr>,
        distinct: bool,
    },
    /// List literal.
    List(Vec<Expr>),
    /// Map literal.
    Map(Vec<(String, Expr)>),
    /// Map projection `base { .a, b: expr }`.
    MapProjection {
        base: Box<Expr>,
        items: Vec<MapProjItem>,
    },
    /// `item IN list`.
    In { item: Box<Expr>, list: Box<Expr> },
    /// `operand IS [NOT] NULL`.
    IsNull { operand: Box<Expr>, negated: bool },
    /// `operand IS [NOT] :: TYPE`.
    IsTyped {
        operand: Box<Expr>,
        type_name: String,
        negated: bool,
    },
    /// `value op pattern` for string matching.
    StringMatch {
        value: Box<Expr>,
        op: StrOp,
        pattern: Box<Expr>,
    },
    /// `CASE [operand] WHEN .. THEN .. [ELSE ..] END`.
    Case {
        operand: Option<Box<Expr>>,
        branches: Vec<(Expr, Expr)>,
        otherwise: Option<Box<Expr>>,
    },
    /// `base[index]`.
    Subscript { base: Box<Expr>, index: Box<Expr> },
    /// `base[start..end]`, both bounds optional.
    Slice {
        base: Box<Expr>,
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
    },
    /// `[var IN list WHERE filter | map]`.
    ListComprehension {
        var: String,
        list: Box<Expr>,
        filter: Option<Box<Expr>>,
        map: Option<Box<Expr>>,
        elements: Elements,
    },
    /// `all/any/none/single(var IN list WHERE predicate)`.
    ListQuantifier {
        kind: Quantifier,
        var: String,
        list: Box<Expr>,
        predicate: Box<Expr>,
        elements: Elements,
    },
    /// `reduce(acc = init, var IN list | step)`.
    Reduce {
        acc: String,
        init: Box<Expr>,
        var: String,
        list: Box<Expr>,
        step: Box<Expr>,
        elements: Elements,
        accumulated: Option<Box<Accumulated>>,
    },
    /// Existence of at least one row of a correlated subplan (covers both a
    /// pattern predicate in a filter and an explicit `EXISTS { .. }`).
    ExistsSubplan(Box<LogicalPlan>),
    /// Row count of a correlated subplan.
    CountSubplan(Box<LogicalPlan>),
    /// Collect `projection` over each row of a correlated subplan into a list.
    CollectSubplan {
        subplan: Box<LogicalPlan>,
        projection: Box<Expr>,
        /// The nodes the subplan's rows have to bring the record revisions
        /// of, for `projection`; `None` for none, which it is built with
        /// ([`asked_revisions`](crate::planner::record_revisions::asked_revisions)).
        asked_revisions: Option<Arc<AskedRevisions>>,
    },
    /// Pattern comprehension: collect `map` over each row of a correlated
    /// subplan (the pattern + its filter lowered into the subplan).
    PatternComprehension {
        subplan: Box<LogicalPlan>,
        map: Box<Expr>,
        /// As [`Expr::CollectSubplan`] has it, for `map`.
        asked_revisions: Option<Arc<AskedRevisions>>,
    },
    /// Star expression (`count(*)` / `RETURN *`).
    Star,
}

/// A direct child of an [`Expr`]: an expression, or the subplan of a graph
/// subquery.
pub enum ExprChild<'a> {
    /// An operand, argument, item or branch.
    Expr(&'a mut Expr),
    /// The plan a subquery form runs for each row.
    Plan(&'a mut LogicalPlan),
}

/// [`ExprChild`], lent to be read.
pub(crate) enum ExprChildRef<'e> {
    /// An operand, argument, item or branch.
    Expr(&'e Expr),
    /// The plan a subquery form runs for each row.
    Plan(&'e LogicalPlan),
}

/// Calls `$f` on each direct child of `$expr`, in written order, as the
/// `$child` the reference it is given makes of it, with `$then` after each
/// call. One table of the children for the walk that changes them and the one
/// that only reads.
macro_rules! each_child {
    ($expr:expr, $f:ident, $child:ident $(, $then:tt)?) => {
        match $expr {
            Expr::Property { base: child, .. }
            | Expr::Unary { operand: child, .. }
            | Expr::IsNull { operand: child, .. }
            | Expr::IsTyped { operand: child, .. } => {
                $f($child::Expr(child)) $($then)?;
            }
            Expr::Binary {
                left: first,
                right: second,
                ..
            }
            | Expr::In {
                item: first,
                list: second,
            }
            | Expr::StringMatch {
                value: first,
                pattern: second,
                ..
            }
            | Expr::Subscript {
                base: first,
                index: second,
            }
            | Expr::ListQuantifier {
                list: first,
                predicate: second,
                ..
            } => {
                $f($child::Expr(first)) $($then)?;
                $f($child::Expr(second)) $($then)?;
            }
            Expr::Call { args: items, .. } | Expr::List(items) => {
                for item in items {
                    $f($child::Expr(item)) $($then)?;
                }
            }
            Expr::Map(entries) => {
                for (_, value) in entries {
                    $f($child::Expr(value)) $($then)?;
                }
            }
            Expr::MapProjection { base, items } => {
                $f($child::Expr(base)) $($then)?;
                for item in items {
                    if let MapProjItem::Computed(_, value) = item {
                        $f($child::Expr(value)) $($then)?;
                    }
                }
            }
            Expr::Case {
                operand,
                branches,
                otherwise,
            } => {
                if let Some(operand) = operand {
                    $f($child::Expr(operand)) $($then)?;
                }
                for (condition, result) in branches {
                    $f($child::Expr(condition)) $($then)?;
                    $f($child::Expr(result)) $($then)?;
                }
                if let Some(otherwise) = otherwise {
                    $f($child::Expr(otherwise)) $($then)?;
                }
            }
            Expr::Slice {
                base: first,
                start: second,
                end: third,
            }
            | Expr::ListComprehension {
                list: first,
                filter: second,
                map: third,
                ..
            } => {
                $f($child::Expr(first)) $($then)?;
                if let Some(second) = second {
                    $f($child::Expr(second)) $($then)?;
                }
                if let Some(third) = third {
                    $f($child::Expr(third)) $($then)?;
                }
            }
            Expr::Reduce {
                init, list, step, ..
            } => {
                $f($child::Expr(init)) $($then)?;
                $f($child::Expr(list)) $($then)?;
                $f($child::Expr(step)) $($then)?;
            }
            Expr::ExistsSubplan(subplan) | Expr::CountSubplan(subplan) => {
                $f($child::Plan(subplan)) $($then)?;
            }
            Expr::CollectSubplan {
                subplan,
                projection: other,
                ..
            }
            | Expr::PatternComprehension {
                subplan,
                map: other,
                ..
            } => {
                $f($child::Plan(subplan)) $($then)?;
                $f($child::Expr(other)) $($then)?;
            }
            Expr::Parameter(_) | Expr::Literal(_) | Expr::Variable(_) | Expr::Star => {}
        }
    };
}

impl Expr {
    /// Whether a row that has the value has it as a column of its own: a
    /// variable, or a property of one. Any other expression is computed.
    pub(crate) fn names_a_column(&self) -> bool {
        match self {
            Self::Variable(_) => true,
            Self::Property { base, .. } => matches!(**base, Self::Variable(_)),
            _ => false,
        }
    }

    /// Call `f` on each direct child of this expression, in written order.
    /// A pass over expressions recurses through this, so no child escapes it.
    pub fn for_each_child_mut(&mut self, f: &mut impl FnMut(ExprChild<'_>)) {
        each_child!(self, f, ExprChild);
    }

    /// [`Self::for_each_child_mut`] for a pass that reads: it ends with the
    /// first child `f` fails on.
    pub(crate) fn try_for_each_child<'e, E>(
        &'e self,
        f: &mut impl FnMut(ExprChildRef<'e>) -> Result<(), E>,
    ) -> Result<(), E> {
        each_child!(self, f, ExprChildRef, ?);
        Ok(())
    }

    /// Whether this expression itself, not one below it, asks for a property
    /// or another column of what `variable` binds.
    pub(crate) fn reads_part_of(&self, variable: &str) -> bool {
        self.part_read_of() == Some(variable)
    }

    /// The variable this expression itself, not one in it, reads a property
    /// or another column of.
    pub(crate) fn part_read_of(&self) -> Option<&str> {
        let of = match self {
            Expr::Property { base, .. } | Expr::MapProjection { base, .. } => base,
            Expr::Call { name, args, .. } if crate::executor::eval::reads_columns(name) => {
                args.first()?
            }
            _ => return None,
        };
        match of {
            Expr::Variable(name) => Some(name),
            _ => None,
        }
    }

    /// Call `f` on every subquery plan this expression holds, outside other
    /// subquery plans: a plan nested in one is `f`'s to reach.
    pub fn for_each_subplan_mut(&mut self, f: &mut impl FnMut(&mut LogicalPlan)) {
        self.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(e) => e.for_each_subplan_mut(f),
            ExprChild::Plan(plan) => f(plan),
        });
    }

    /// What the literals of this expression allocate in a copy of it: the
    /// part of the copy that grows with a bound parameter and not with the
    /// statement's text. Those of subquery plans are not counted.
    pub(crate) fn literal_bytes(&self) -> u64 {
        if let Expr::Literal(value) = self {
            return value.copied_bytes();
        }
        let mut bytes = 0;
        let Ok(()) = self.try_for_each_child(&mut |child| {
            if let ExprChildRef::Expr(e) = child {
                bytes += e.literal_bytes();
            }
            Ok::<_, core::convert::Infallible>(())
        });
        bytes
    }

    /// Replace every [`Expr::Parameter`] node with its bound literal from `params`.
    ///
    /// Parameters absent from the map are left as-is (they evaluate to `Null`).
    /// Graph-subquery forms recurse into their embedded subplan, so a parameter
    /// used inside a correlated subquery is bound too.
    ///
    /// Every place a parameter is named at gets a copy of its value, which
    /// `paid` pays for before it is made.
    ///
    /// # Errors
    ///
    /// What stopped the budget; the places not reached stay unbound.
    pub fn substitute_params(
        &mut self,
        params: &HashMap<String, Value>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        if let Expr::Parameter(name) = self {
            if let Some(value) = params.get(name.as_str()) {
                let copied = value.copied_bytes();
                if copied > 0 {
                    paid.grow(copied)?;
                }
                *self = Expr::Literal(value.clone());
            }
            return Ok(());
        }
        let mut bound = Ok(());
        self.for_each_child_mut(&mut |child| {
            if bound.is_ok() {
                bound = match child {
                    ExprChild::Expr(e) => e.substitute_params(params, paid),
                    ExprChild::Plan(plan) => plan.substitute_params(params, paid),
                };
            }
        });
        bound
    }
}
