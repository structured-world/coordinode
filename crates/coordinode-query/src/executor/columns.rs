//! The properties a statement reads of each node its scans bind.
//!
//! A scan builds one row per node with a column per property. A statement
//! that reads only some of them has the scan build only those: the node's id
//! and label columns always, the properties the statement names as
//! `var.property`, and the properties its pattern filters on. A variable the
//! statement uses as a whole node (returned, passed under another name,
//! handed to a function that reads it whole) keeps every property, and so does
//! every variable of a statement holding an operator this analysis does not
//! cover. Of the changing operators it covers a SET of paths below properties
//! alone: such a change is made and judged where the node is stored, and reads
//! of its row no more than the property and the values name.

use crate::plan::SetItem;
use crate::plan::expr::{Expr, MapProjItem};
use crate::planner::logical::LogicalOp;

/// For each variable whose properties can be cut, the property names a row
/// must carry; a variable absent keeps every property.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeColumns {
    // A statement binds few variables and reads few properties of each:
    // a list searched in order costs less than hashing them, and is built
    // once per statement.
    wanted: Vec<(String, Vec<String>)>,
    /// Whether the statement changes nodes.
    changes_nodes: bool,
}

impl NodeColumns {
    /// Whether the statement changes nodes: the row of a temporal one, whose
    /// change makes a next version of the one matched, keeps every property
    /// then.
    pub(crate) fn changes_nodes(&self) -> bool {
        self.changes_nodes
    }

    /// The properties `variable` needs, each once, or `None` when its rows
    /// keep all.
    pub fn of(&self, variable: &str) -> Option<&[String]> {
        self.wanted
            .iter()
            .find(|(var, _)| var == variable)
            .map(|(_, properties)| properties.as_slice())
    }

    /// The columns the inline filter `property: expr` of the first of
    /// `variables` reads of them; `None` as [`Self::for_plan`].
    pub(crate) fn for_filter(variables: &[String], property: &str, expr: &Expr) -> Option<Self> {
        let mut uses = Uses::default();
        for variable in variables {
            note(&mut uses.scanned, variable);
        }
        if let Some(on) = variables.first() {
            uses.read(on, property);
        }
        uses.expr(expr)?;
        Some(uses.wanted())
    }

    /// The columns `root` reads of its scanned nodes, or `None` when the
    /// plan holds an operator this analysis does not cover.
    pub fn for_plan(root: &LogicalOp) -> Option<Self> {
        let mut uses = Uses::default();
        // The final projection hands its bare variables to the caller as
        // whole nodes.
        let mut top = root;
        while let LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. } = top
        {
            top = input;
        }
        if let LogicalOp::Project { items, .. } = top {
            for item in items {
                if let Expr::Variable(var) = &item.expr
                    && item.slot.is_none()
                {
                    uses.use_whole(var);
                }
            }
        }
        uses.op(root)?;
        Some(uses.wanted())
    }
}

/// Pushes `item` unless `list` already holds it.
fn note<'a>(list: &mut Vec<&'a str>, item: &'a str) {
    if !list.contains(&item) {
        list.push(item);
    }
}

#[derive(Default)]
struct Uses<'a> {
    /// Variables bound by a scan.
    scanned: Vec<&'a str>,
    /// Properties read per variable.
    properties: Vec<(&'a str, Vec<&'a str>)>,
    /// Variables used as a whole node.
    whole: Vec<&'a str>,
    /// Whether a SET was met.
    changes_nodes: bool,
}

impl<'a> Uses<'a> {
    /// The columns of the variables that are cut. Names are borrowed from the
    /// plan while it is walked and copied once, here.
    fn wanted(&self) -> NodeColumns {
        let cut = self.scanned.iter().filter(|var| !self.whole.contains(var));
        let wanted = cut.map(|var| {
            let read = self.properties.iter().find(|(v, _)| v == var);
            let properties = read
                .map(|(_, read)| read.iter().map(|p| (*p).to_string()).collect())
                .unwrap_or_default();
            ((*var).to_string(), properties)
        });
        NodeColumns {
            wanted: wanted.collect(),
            changes_nodes: self.changes_nodes,
        }
    }

    fn read(&mut self, var: &'a str, property: &'a str) {
        match self.properties.iter_mut().find(|(v, _)| *v == var) {
            Some((_, read)) => note(read, property),
            None => self.properties.push((var, vec![property])),
        }
    }

    fn use_whole(&mut self, var: &'a str) {
        note(&mut self.whole, var);
    }

    /// Record `op`'s uses; `None` for an operator this analysis does not
    /// cover.
    fn op(&mut self, op: &'a LogicalOp) -> Option<()> {
        match op {
            LogicalOp::NodeScan {
                variable,
                property_filters,
                ..
            } => {
                note(&mut self.scanned, variable);
                for (property, value) in property_filters {
                    self.read(variable, property);
                    self.expr(value)?;
                }
            }
            LogicalOp::IndexScan {
                variable,
                property,
                value_expr,
                ..
            } => {
                note(&mut self.scanned, variable);
                self.read(variable, property);
                self.expr(value_expr)?;
            }
            LogicalOp::Filter { input, predicate } => {
                self.op(input)?;
                self.expr(predicate)?;
            }
            LogicalOp::Project { input, items, .. } => {
                self.op(input)?;
                for item in items {
                    match &item.expr {
                        // Every column, under its own name.
                        Expr::Star => return None,
                        // Passed on under its own name, its columns with it:
                        // what follows decides what it needs. Under another
                        // name, kept whole, but for one the answer names as
                        // written and has as the row does.
                        Expr::Variable(var) => {
                            let renamed = item.alias.as_ref().is_some_and(|alias| alias != var);
                            if renamed && item.slot.is_none() {
                                self.use_whole(var);
                            }
                        }
                        expr => self.expr(expr)?,
                    }
                }
            }
            LogicalOp::Aggregate {
                input,
                group_by,
                aggregates,
                ..
            } => {
                self.op(input)?;
                for key in group_by {
                    self.expr(&key.expr)?;
                }
                for aggregate in aggregates {
                    self.expr(&aggregate.arg)?;
                    if let Some(percentile) = &aggregate.percentile_expr {
                        self.expr(percentile)?;
                    }
                }
            }
            LogicalOp::Sort { input, items } => {
                self.op(input)?;
                for item in items {
                    self.expr(&item.expr)?;
                }
            }
            LogicalOp::Limit { input, count } | LogicalOp::Skip { input, count } => {
                self.op(input)?;
                self.expr(count)?;
            }
            LogicalOp::CartesianProduct { left, right } => {
                self.op(left)?;
                self.op(right)?;
            }
            // A SET below a property changes that property where the node is
            // stored, and its type, constraints and triggers are judged there
            // too: of the row it reads the values and the property, which the
            // next items and clauses see it in. Any other item, and a name
            // only its row tells to bind a node, is not looked into.
            LogicalOp::Update {
                input,
                items,
                nodes,
                ..
            } if nodes.told_by_row.is_empty() => {
                self.op(input)?;
                self.changes_nodes = true;
                for item in items {
                    let SetItem::PropertyPath {
                        variable,
                        path,
                        expr,
                    } = item
                    else {
                        return None;
                    };
                    self.read(variable, path.first()?);
                    self.expr(expr)?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// Record `expr`'s uses; `None` when it holds a subquery over an
    /// operator this analysis does not cover.
    fn expr(&mut self, expr: &'a Expr) -> Option<()> {
        match expr {
            Expr::Property { base, key } => match base.as_ref() {
                Expr::Variable(var) => self.read(var, key),
                base => self.expr(base)?,
            },
            Expr::Variable(var) => self.use_whole(var),
            // The id and label columns stay in every row, and a revision is
            // the record's, whatever is read of it.
            Expr::Call { name, args, .. }
                if matches!(args.as_slice(), [Expr::Variable(_)])
                    && ["id", "labels", "elementid", "recordversion"]
                        .iter()
                        .any(|f| name.eq_ignore_ascii_case(f)) => {}
            Expr::Call { args, .. } | Expr::List(args) => {
                for arg in args {
                    self.expr(arg)?;
                }
            }
            Expr::Map(entries) => {
                for (_, value) in entries {
                    self.expr(value)?;
                }
            }
            Expr::MapProjection { base, items } => {
                self.expr(base)?;
                for item in items {
                    match item {
                        MapProjItem::Property(_) => {}
                        MapProjItem::Computed(_, value) => self.expr(value)?,
                    }
                }
            }
            Expr::Binary { left, right, .. }
            | Expr::In {
                item: left,
                list: right,
            }
            | Expr::StringMatch {
                value: left,
                pattern: right,
                ..
            }
            | Expr::Subscript {
                base: left,
                index: right,
            } => {
                self.expr(left)?;
                self.expr(right)?;
            }
            Expr::Unary { operand, .. }
            | Expr::IsNull { operand, .. }
            | Expr::IsTyped { operand, .. } => self.expr(operand)?,
            Expr::Case {
                operand,
                branches,
                otherwise,
            } => {
                for part in operand.iter().chain(otherwise.iter()) {
                    self.expr(part)?;
                }
                for (when, then) in branches {
                    self.expr(when)?;
                    self.expr(then)?;
                }
            }
            Expr::Slice { base, start, end } => {
                self.expr(base)?;
                for bound in start.iter().chain(end.iter()) {
                    self.expr(bound)?;
                }
            }
            Expr::ListComprehension {
                list, filter, map, ..
            } => {
                self.expr(list)?;
                for part in filter.iter().chain(map.iter()) {
                    self.expr(part)?;
                }
            }
            Expr::ListQuantifier {
                list, predicate, ..
            } => {
                self.expr(list)?;
                self.expr(predicate)?;
            }
            Expr::Reduce {
                init, list, step, ..
            } => {
                self.expr(init)?;
                self.expr(list)?;
                self.expr(step)?;
            }
            Expr::ExistsSubplan(plan) | Expr::CountSubplan(plan) => self.op(&plan.root)?,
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
                self.op(&subplan.root)?;
                self.expr(other)?;
            }
            Expr::Literal(_) | Expr::Parameter(_) | Expr::Star => {}
        }
        Some(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
