//! Which columns of the row around it a FOREACH body reads, told from its plan.
//!
//! The body's leaf reads a copy of that row on every iteration, so what the
//! body never reads stays out of the copy: a list being walked would
//! otherwise be copied whole for each of its elements.

use coordinode_core::budget::{BatchedWork, BudgetStop, MemoryCharge};

use super::eval::score_columns;
use super::members::kept_beside;
use super::row::{Row, columns_growth, push_charged};
use crate::plan::SetItem;
use crate::plan::expr::{Expr, ExprChildRef};
use crate::plan::origin::NodeNames;
use crate::planner::logical::LogicalOp;

/// The label of a node, beside the variable bound to it: a comparison of its
/// properties follows what that label declares.
const LABEL: &str = "__label__";

/// What a body reads of one name: a variable, or a score, which belongs to the
/// row and to no variable. In the order they are looked up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Read<'p> {
    name: &'p str,
    part: Part<'p>,
}

/// What of a variable a body reads, beside the node or value it is bound to,
/// that node's label and where the value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Part<'p> {
    /// Every other column of it.
    Whole,
    /// Nothing more.
    Itself,
    /// One property, whole or inside.
    Property(&'p str),
}

/// The leading parts of `path` that end before a dot, each with what follows
/// the dot, and `path` itself with nothing.
fn leading(path: &str) -> impl Iterator<Item = (&str, Option<&str>)> {
    path.match_indices('.')
        .map(|(at, _)| (&path[..at], Some(&path[at + 1..])))
        .chain(core::iter::once((path, None)))
}

/// Whether `column` is one a row has of `variable`: itself, a property, or
/// what is kept beside it.
pub(crate) fn belongs_to(column: &str, variable: &str) -> bool {
    match column.strip_prefix(variable) {
        Some(below) => below.is_empty() || below.starts_with('.'),
        None => kept_beside(column) == Some(variable),
    }
}

/// What a body reads of the row around it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BodyReads<'p> {
    /// Each once, in order. `None` when an operator's reads are not told from
    /// its plan: it may read any column.
    reads: Option<Vec<Read<'p>>>,
}

/// Why a walk over a body ended before the body did.
enum Ended {
    /// It may read any column.
    ReadsEverything,
    Stopped(BudgetStop),
}

impl From<BudgetStop> for Ended {
    fn from(stop: BudgetStop) -> Self {
        Self::Stopped(stop)
    }
}

impl<'p> BodyReads<'p> {
    /// What `body` reads. The list of it is charged to `paid` before it
    /// grows, the walk to `work`.
    pub(crate) fn of<'b>(
        body: &'p LogicalOp,
        paid: &mut MemoryCharge<'b>,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, BudgetStop> {
        let mut walk = Walk {
            reads: Vec::new(),
            beside_plans: false,
            paid,
            work,
        };
        match walk.operator(body) {
            Ok(()) => {
                let mut reads = walk.reads;
                walk.work.add(reads.len() as u64)?;
                reads.sort_unstable();
                reads.dedup();
                Ok(Self { reads: Some(reads) })
            }
            Err(Ended::ReadsEverything) => Ok(Self { reads: None }),
            Err(Ended::Stopped(stop)) => Err(stop),
        }
    }

    /// Of nothing, for [`Self::with`] to add to.
    pub(crate) fn none() -> Self {
        Self {
            reads: Some(Vec::new()),
        }
    }

    /// These and what `expr` reads of the row it is evaluated for, the plans
    /// of its subqueries aside: those are given another row. The one list
    /// grows, charged to `paid` before it does; what is in it already takes
    /// no more room.
    pub(crate) fn with<'b>(
        self,
        expr: &'p Expr,
        paid: &mut MemoryCharge<'b>,
        work: &mut BatchedWork<'b>,
    ) -> Result<Self, BudgetStop> {
        let Some(reads) = self.reads else {
            return Ok(self);
        };
        let before = reads.len();
        let mut walk = Walk {
            reads,
            beside_plans: true,
            paid,
            work,
        };
        let found = walk.expression(expr);
        let mut reads = walk.reads;
        match found {
            Ok(()) => {}
            Err(Ended::ReadsEverything) => {
                let room = reads.capacity() * core::mem::size_of::<Read<'_>>();
                drop(reads);
                paid.shrink(room as u64);
                return Ok(Self { reads: None });
            }
            Err(Ended::Stopped(stop)) => return Err(stop),
        }
        // Each one found goes to its place among those known, which end
        // before it.
        let mut known = before;
        for at in before..reads.len() {
            let read = reads[at];
            if let Err(place) = reads[..known].binary_search(&read) {
                work.add((known - place) as u64)?;
                reads.copy_within(place..known, place + 1);
                reads[place] = read;
                known += 1;
            }
        }
        reads.truncate(known);
        Ok(Self { reads: Some(reads) })
    }

    /// Whether the body may read `column`; of a variable, whether it may read
    /// anything of it.
    pub(crate) fn covers(&self, column: &str) -> bool {
        let Some(reads) = &self.reads else {
            return true;
        };
        // What is read of `name`, in order.
        let of = |name: &str| {
            let from = reads.partition_point(|read| read.name < name);
            let read = &reads[from..];
            &read[..read.partition_point(|read| read.name == name)]
        };
        let named = leading(column).any(|(name, below)| {
            let read = of(name);
            match (read.first(), below) {
                (None, _) => false,
                (Some(_), None) => true,
                (Some(first), Some(below)) => {
                    first.part == Part::Whole
                        || below == LABEL
                        || leading(below).any(|(key, _)| {
                            read.binary_search_by_key(&Part::Property(key), |read| read.part)
                                .is_ok()
                        })
                }
            }
        });
        named || kept_beside(column).is_some_and(|name| !of(name).is_empty())
    }

    /// Moves out of `row` the columns the body does not read, and all of the
    /// row's own `hidden`, a variable the body has another value under.
    /// `work` counts the columns looked at.
    pub(crate) fn set_aside(
        &self,
        hidden: &str,
        row: &mut Row,
        paid: &mut MemoryCharge<'_>,
        work: &mut BatchedWork<'_>,
    ) -> Result<Row, BudgetStop> {
        let mut aside = Row::new();
        let stopped = core::cell::Cell::new(None);
        // One by one: a row collected at once is gathered into a list first.
        for (column, value) in row.extract_if(.., |column, _| {
            if let Err(stop) = work.add(1) {
                // Handed out as a column to take, which ends the walk there.
                stopped.set(Some(stop));
                return true;
            }
            belongs_to(column, hidden) || !self.covers(column)
        }) {
            if let Some(stop) = stopped.take() {
                return Err(stop);
            }
            let nodes = columns_growth(aside.len(), 1);
            if nodes > 0 {
                paid.grow(nodes)?;
            }
            aside.insert(column, value);
        }
        Ok(aside)
    }
}

/// What was found so far, what pays for the list of it and what counts the
/// walk.
struct Walk<'p, 'c, 'b> {
    reads: Vec<Read<'p>>,
    /// Whether the plan of a subquery is left out.
    beside_plans: bool,
    paid: &'c mut MemoryCharge<'b>,
    work: &'c mut BatchedWork<'b>,
}

impl<'p> Walk<'p, '_, '_> {
    fn note(&mut self, name: &'p str, part: Part<'p>) -> Result<(), Ended> {
        push_charged(&mut self.reads, Read { name, part }, self.paid)?;
        Ok(())
    }

    fn expression(&mut self, expr: &'p Expr) -> Result<(), Ended> {
        self.work.add(1)?;
        if let Expr::Call { name, .. } = expr {
            for score in score_columns(name) {
                self.note(score, Part::Itself)?;
            }
        }
        match expr {
            Expr::Variable(name) => self.note(name, Part::Whole),
            Expr::Property { base, key } => match base.as_ref() {
                Expr::Variable(name) => self.note(name, Part::Property(key)),
                base => self.expression(base),
            },
            Expr::Star => Err(Ended::ReadsEverything),
            expr => expr.try_for_each_child(&mut |child| match child {
                ExprChildRef::Expr(child) => self.expression(child),
                ExprChildRef::Plan(_) if self.beside_plans => Ok(()),
                // A subquery is given the whole row to correlate with.
                ExprChildRef::Plan(_) => Err(Ended::ReadsEverything),
            }),
        }
    }

    fn properties(&mut self, properties: &'p [(String, Expr)]) -> Result<(), Ended> {
        properties
            .iter()
            .try_for_each(|(_, value)| self.expression(value))
    }

    /// Whether two of `names` bind one node, and one version of it, is told by
    /// the node, its label and the start of the version. Whether one a row
    /// tells of binds a node is kept beside whatever is read of it.
    fn nodes(&mut self, names: &'p NodeNames) -> Result<(), Ended> {
        names
            .several
            .iter()
            .try_for_each(|name| self.note(name, Part::Property("valid_from")))
    }

    /// A changed node or relationship is read whole: a trigger is told what
    /// it was, and the row returned what it is.
    fn set_items(&mut self, items: &'p [SetItem]) -> Result<(), Ended> {
        for item in items {
            self.note(item.variable(), Part::Whole)?;
            match item {
                SetItem::Property { expr, .. }
                | SetItem::PropertyPath { expr, .. }
                | SetItem::ReplaceProperties { expr, .. }
                | SetItem::MergeProperties { expr, .. }
                | SetItem::DocFunction {
                    value_expr: expr, ..
                } => self.expression(expr)?,
                SetItem::AddLabel { .. } => {}
            }
        }
        Ok(())
    }

    /// The fields of an operator are all named, so one added to it is judged
    /// here before this compiles.
    fn operator(&mut self, op: &'p LogicalOp) -> Result<(), Ended> {
        self.work.add(1)?;
        match op {
            LogicalOp::Empty => Ok(()),
            LogicalOp::CreateNode {
                input,
                variable,
                labels: _,
                properties,
            } => {
                if let Some(input) = input {
                    self.operator(input)?;
                }
                if let Some(variable) = variable {
                    self.note(variable, Part::Itself)?;
                }
                self.properties(properties)
            }
            LogicalOp::CreateEdge {
                input,
                source,
                target,
                edge_type: _,
                direction: _,
                variable,
                properties,
            } => {
                self.operator(input)?;
                for name in [source, target].into_iter().chain(variable) {
                    self.note(name, Part::Itself)?;
                }
                self.properties(properties)
            }
            LogicalOp::Update {
                input,
                items,
                violation_mode: _,
                nodes,
            } => {
                self.operator(input)?;
                self.nodes(nodes)?;
                self.set_items(items)
            }
            LogicalOp::RemoveOp {
                input,
                items,
                nodes,
            } => {
                self.operator(input)?;
                self.nodes(nodes)?;
                items
                    .iter()
                    .try_for_each(|item| self.note(item.variable(), Part::Whole))
            }
            LogicalOp::Delete {
                input,
                variables,
                detach: _,
                nodes,
            } => {
                self.operator(input)?;
                self.nodes(nodes)?;
                variables
                    .iter()
                    .try_for_each(|name| self.note(name, Part::Whole))
            }
            LogicalOp::Foreach {
                input,
                // Bound by the inner loop, whatever the row has of that name.
                variable: _,
                list,
                elements: _,
                body,
            } => {
                self.operator(input)?;
                self.expression(list)?;
                self.operator(body)
            }
            LogicalOp::CartesianProduct { left, right } => {
                self.operator(left)?;
                self.operator(right)
            }
            LogicalOp::Merge {
                pattern,
                on_match,
                on_create,
                multi: _,
                nodes,
            } => {
                self.operator(pattern)?;
                self.nodes(nodes)?;
                self.set_items(on_match)?;
                self.set_items(on_create)
            }
            LogicalOp::NodeScan {
                variable,
                labels: _,
                property_filters,
            } => {
                self.note(variable, Part::Whole)?;
                self.properties(property_filters)
            }
            LogicalOp::Traverse {
                input,
                source,
                edge_types: _,
                direction: _,
                target_variable,
                target_labels: _,
                length: _,
                edge_variable,
                target_filters,
                edge_filters,
                // Names the edge variable again; its bounds are constants.
                temporal_filter: _,
                path_variable,
                // What it reads the steps of its own pattern put in the row.
                repeat_guard: _,
            } => {
                self.operator(input)?;
                for name in [source, target_variable]
                    .into_iter()
                    .chain(edge_variable)
                    .chain(path_variable)
                {
                    self.note(name, Part::Whole)?;
                }
                self.properties(target_filters)?;
                self.properties(edge_filters)
            }
            _ => Err(Ended::ReadsEverything),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
