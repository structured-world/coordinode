//! What the lists of a statement hold, told from where it takes them.
//!
//! A node in a list is its id and a relationship of a path is a map, and
//! neither can be told from a number or a map the statement wrote. The parts
//! of an element are read from storage only when the statement took it from
//! nodes or from a path: `nodes(p)`, `relationships(p)`, `collect(n)`,
//! `[a, b]`, and what it passes on of those under other names.
//!
//! Most lists hold one kind of element, told here once for the statement. A
//! list that may hold several, as `nodes(p) + $more`, is told part by part,
//! and evaluating it tells each element by the part it came with.

use coordinode_core::graph::types::Value;

use super::logical::{LogicalOp, LogicalPlan, OpChild, ProjectItem, for_each_set_expr};
use crate::executor::kinds::kind_column;
use crate::function::{AggregateFn, ScalarFn};
use crate::plan::expr::{Accumulated, BinOp, ElementKind, Elements, Expr, ExprChild, MapProjItem};
use crate::plan::origin::{NodeNames, Origin, Told, ToldByRow};
use crate::plan::{RemoveItem, SetItem};

/// How many times the steps of a statement's `reduce`s are walked again to
/// tell what they gather. Each walk covers the ones nested in it, so without
/// a bound their number would double with every level.
const WALKS_AGAIN: u32 = 64;

/// A map of `entries`, told of one level deep: a statement naming one map
/// twice in the next, over and over, would make this grow without bound.
fn map_of(entries: impl Iterator<Item = (String, Origin)>) -> Origin {
    fn innermost(origin: &Origin) -> &Origin {
        match origin {
            Origin::List(element) => innermost(element),
            other => other,
        }
    }
    let told = |(key, entry): (String, Origin)| match innermost(&entry) {
        Origin::Map(_) if entry.holds_entity() => (key, Origin::Differs),
        Origin::Map(_) => (key, Origin::Value),
        _ => (key, entry),
    };
    Origin::Map(entries.map(told).collect())
}

/// `one + other`: two lists joined, or an element added to one.
fn plus(one: Origin, other: Origin) -> Origin {
    match (one, other) {
        (Origin::List(one), Origin::List(other)) => {
            Origin::list_of(Origin::clone(&one).or(Origin::clone(&other)))
        }
        (Origin::List(items), item) | (item, Origin::List(items)) => {
            Origin::list_of(Origin::clone(&items).or(item))
        }
        // Either may be a list the plan does not know for one.
        (one, other) if one.holds_entity() || other.holds_entity() => Origin::Differs,
        _ => Origin::Value,
    }
}

/// What `origin` alone is to an expression that binds it.
fn kind(origin: &Origin) -> ElementKind {
    match origin {
        Origin::Node | Origin::BoundNode => ElementKind::Node,
        Origin::Relationship => ElementKind::Relationship,
        Origin::Differs => ElementKind::Differs,
        _ => ElementKind::Value,
    }
}

/// `origin` as a column of a row passes it on where nothing is kept beside
/// the value, so what differs from row to row is not told of it.
fn settled(origin: Origin) -> Origin {
    match origin {
        settled if settled.is_settled() => settled,
        Origin::List(element) => Origin::list_of(settled(Origin::clone(&element))),
        Origin::Map(entries) => Origin::Map(
            entries
                .iter()
                .map(|(key, entry)| (key.clone(), settled(entry.clone())))
                .collect(),
        ),
        Origin::BoundNode => Origin::Node,
        _ => Origin::Value,
    }
}

/// What is known of the elements of `list`, which `asked` tells whether a
/// subquery asks for a part of, and what each is to the body bound to it.
fn elements_of(list: Told, asked: impl FnOnce() -> bool) -> (Elements, Origin) {
    let element = list.origin.element();
    (bound_as(&element, list, asked), element)
}

/// What is known of a variable bound to each `element` of `list`, which
/// `asked` tells whether a part is asked for of in rows.
fn bound_as(element: &Origin, list: Told, asked: impl FnOnce() -> bool) -> Elements {
    let kind = kind(element);
    Elements {
        kind,
        asked_in_rows: kind != ElementKind::Value && asked(),
        changed_in_rows: false,
        list: (!element.is_settled()).then(|| Box::new(list)),
    }
}

/// What a statement does with its variables beside passing them on. Wherever a
/// name is bound it counts as the same.
#[derive(Default)]
struct Uses {
    /// Those some expression reads a part of, those that become such a one
    /// under another name included.
    asked: rustc_hash::FxHashSet<String>,
    /// The same of those a clause changes or deletes.
    changed: rustc_hash::FxHashSet<String>,
    /// Those bound to the elements of a list, and what a `reduce` gathers.
    elements: Vec<String>,
    /// The names of what projections, aggregations and calls make.
    computed: Vec<String>,
    /// What projections pass on under another name: the name below and above,
    /// in the order rows come through them.
    renamed: Vec<(String, String)>,
}

impl Uses {
    fn of(root: &mut LogicalOp) -> Self {
        let mut uses = Self::default();
        uses.op(root);
        // The last projection first: a name asked for above it is asked for
        // below, by whatever name it has there.
        for used in [&mut uses.asked, &mut uses.changed] {
            loop {
                let before = used.len();
                for (below, above) in uses.renamed.iter().rev() {
                    if used.contains(above) {
                        used.insert(below.clone());
                    }
                }
                if used.len() == before {
                    break;
                }
            }
        }
        uses
    }

    /// Whether which version of a node its row binds matters once the node is
    /// taken out of the row: something taken out of a list or computed is read
    /// or changed.
    fn need_versions(&self) -> bool {
        let used = |name: &String| self.asked.contains(name) || self.changed.contains(name);
        self.elements.iter().chain(&self.computed).any(used)
    }

    fn op(&mut self, op: &mut LogicalOp) {
        op.for_each_input_mut(&mut |input| self.op(input));
        match op {
            LogicalOp::Project { items, .. } => {
                for item in items {
                    match (&item.expr, &item.alias) {
                        (Expr::Variable(below), Some(above)) if below != above => {
                            self.renamed.push((below.clone(), above.clone()));
                        }
                        (Expr::Variable(_), _) | (_, None) => {}
                        (_, Some(name)) => self.computed.push(name.clone()),
                    }
                }
            }
            LogicalOp::Aggregate { aggregates, .. } => {
                let names = aggregates.iter().filter_map(|given| given.alias.clone());
                self.computed.extend(names);
            }
            LogicalOp::Unwind { variable, .. } | LogicalOp::Foreach { variable, .. } => {
                self.elements.push(variable.clone());
            }
            _ => {}
        }
        for name in changed_by(op) {
            if !self.changed.contains(name) {
                self.changed.insert(name.to_owned());
            }
        }
        op.for_each_own_expr_mut(&mut |expr| self.expr(expr));
    }

    fn expr(&mut self, expr: &mut Expr) {
        if let Some(variable) = expr.part_read_of()
            && !self.asked.contains(variable)
        {
            self.asked.insert(variable.to_owned());
        }
        match expr {
            Expr::ListComprehension { var, .. } | Expr::ListQuantifier { var, .. } => {
                self.elements.push(var.clone());
            }
            Expr::Reduce { acc, var, .. } => self.elements.extend([acc.clone(), var.clone()]),
            _ => {}
        }
        expr.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(child) => self.expr(child),
            ExprChild::Plan(plan) => self.op(&mut plan.root),
        });
    }
}

/// The names by which `op` itself changes what its rows bind, some more than
/// once; not that of a node it makes.
fn changed_by(op: &LogicalOp) -> Vec<&str> {
    let of_sets = |items| <[SetItem]>::iter(items).map(SetItem::variable);
    let of_removes = |items| <[RemoveItem]>::iter(items).map(RemoveItem::variable);
    match op {
        LogicalOp::Update { items, .. } => of_sets(items).collect(),
        LogicalOp::RemoveOp { items, .. } => of_removes(items).collect(),
        LogicalOp::Delete { variables, .. } => variables.iter().map(String::as_str).collect(),
        LogicalOp::Merge {
            on_match,
            on_create,
            ..
        } => of_sets(on_match).chain(of_sets(on_create)).collect(),
        LogicalOp::Upsert { on_match, .. } => of_sets(on_match).collect(),
        LogicalOp::RetypeNode {
            variable,
            set_items,
            remove_items,
            ..
        } => core::iter::once(variable.as_str())
            .chain(of_sets(set_items))
            .chain(of_removes(remove_items))
            .collect(),
        LogicalOp::CloneNode {
            source,
            target,
            set_items,
            ..
        } => core::iter::once(source.as_str())
            .chain(of_sets(set_items).filter(|name| name != target))
            .collect(),
        LogicalOp::DetachDocument {
            source_variable, ..
        } => vec![source_variable],
        LogicalOp::AttachDocument {
            source_variable: one,
            target_variable: other,
            ..
        }
        | LogicalOp::MergeNodes {
            source_a: one,
            source_b: other,
            ..
        }
        | LogicalOp::RedirectEdges {
            source: one,
            target: other,
            ..
        } => vec![one, other],
        _ => Vec::new(),
    }
}

/// The name a later stage has for what `item` projects, when it has one.
fn given_name(item: &ProjectItem) -> Option<&str> {
    match (&item.alias, &item.expr) {
        (Some(name), _) | (None, Expr::Variable(name)) => Some(name),
        _ => None,
    }
}

/// Tells every comprehension, quantifier and `reduce` of `plan`, those of its
/// subqueries included, what the elements it binds are. Done once, when the
/// plan is built. Gives whether it holds an UNWIND.
pub(super) fn tell_elements(plan: &mut LogicalPlan) -> bool {
    let uses = Uses::of(&mut plan.root);
    let mut bound = Bound {
        variables: Vec::new(),
        versions: uses.need_versions(),
        uses,
        walks_again: WALKS_AGAIN,
        unwinds: false,
    };
    bound.op(&mut plan.root);
    answer_with_values(&mut plan.root);
    bound.unwinds
}

/// Has the projection the rows of `op` end with keep no kinds, when nothing
/// after it reads or compares them: they are the statement's answer.
fn answer_with_values(op: &mut LogicalOp) {
    match op {
        LogicalOp::Project {
            input,
            items,
            distinct: false,
            ..
        } => {
            items.iter_mut().for_each(|item| item.kinds = None);
            // Over an aggregation it only names what that made: of the kinds
            // there, those of the keys and of what is told apart remain.
            if let LogicalOp::Aggregate {
                group_by,
                aggregates,
                kinds,
                ..
            } = &mut **input
            {
                let gathered = kinds.iter_mut().skip(group_by.len());
                for (told, aggregate) in gathered.zip(aggregates) {
                    if !aggregate.distinct {
                        *told = None;
                    }
                }
            }
        }
        LogicalOp::Limit { input, .. } | LogicalOp::Skip { input, .. } => answer_with_values(input),
        LogicalOp::Union { inputs, all: true } => inputs.iter_mut().for_each(answer_with_values),
        // Kinds tell repeated rows apart; no part is asked for of the answer.
        LogicalOp::Project { .. } => answer_without_parts(op),
        LogicalOp::Union { inputs, all: false } => {
            inputs.iter_mut().for_each(answer_without_parts);
        }
        _ => {}
    }
}

/// Has the projection the rows of `op` end with bring no columns beside what
/// it computes: a name of the answer may be used elsewhere in the statement.
fn answer_without_parts(op: &mut LogicalOp) {
    match op {
        LogicalOp::Limit { input, .. } | LogicalOp::Skip { input, .. } => {
            answer_without_parts(input);
        }
        LogicalOp::Project { items, .. } => {
            for told in items.iter_mut().filter_map(|item| item.kinds.as_mut()) {
                told.asked = false;
                told.changed = false;
            }
        }
        _ => {}
    }
}

/// Has the rows of `op`, a branch of a UNION giving `origin` as `name`, tell
/// it: the other branches give something else there.
fn tell_kinds(op: &mut LogicalOp, name: &str, origin: &Origin) {
    match op {
        LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Filter { input, .. } => tell_kinds(input, name, origin),
        LogicalOp::Project { items, .. } => {
            for item in items {
                if item.kinds.is_none() && given_name(item) == Some(name) {
                    item.kinds = Some(Box::new(Told::of(origin.clone())));
                }
            }
        }
        _ => {}
    }
}

/// The variables bound where the walk is, a later one hiding an earlier one
/// of its name.
struct Bound {
    variables: Vec<(String, Origin)>,
    /// What the statement does with its variables.
    uses: Uses,
    /// [`Uses::need_versions`].
    versions: bool,
    /// How many of [`WALKS_AGAIN`] are left.
    walks_again: u32,
    /// Whether an UNWIND was met.
    unwinds: bool,
}

impl Bound {
    fn origin(&self, name: &str) -> Origin {
        self.variables
            .iter()
            .rev()
            .find(|(bound, _)| bound == name)
            .map_or(Origin::Value, |(_, origin)| origin.clone())
    }

    /// Where the value of the variable `name` comes from when an expression
    /// takes it out of the row: a node leaves its columns there.
    fn taken(&self, name: &str) -> Origin {
        match self.origin(name) {
            Origin::Node if self.versions => Origin::BoundNode,
            origin => origin,
        }
    }

    /// The names bound to nodes, or to what may be one from row to row, when
    /// there are several.
    fn nodes(&self) -> Vec<String> {
        let mut hidden = rustc_hash::FxHashSet::default();
        let mut nodes = Vec::new();
        for (name, origin) in self.variables.iter().rev() {
            let is_node = matches!(origin, Origin::Node | Origin::BoundNode | Origin::Differs);
            if hidden.insert(name.as_str()) && is_node {
                nodes.push(name);
            }
        }
        match nodes.as_slice() {
            [_, _, ..] => nodes.into_iter().cloned().collect(),
            _ => Vec::new(),
        }
    }

    /// What a clause that changes what its rows bind by the names `changed` is
    /// told of its names; `shares` when a change shows under every name that
    /// binds the node.
    fn node_names(&self, changed: Vec<&str>, shares: bool) -> NodeNames {
        let several = if shares { self.nodes() } else { Vec::new() };
        let mut seen = rustc_hash::FxHashSet::default();
        let told_by_row = changed
            .into_iter()
            .chain(several.iter().map(String::as_str))
            .filter(|name| {
                seen.insert(*name) && !matches!(self.origin(name), Origin::Node | Origin::BoundNode)
            })
            .map(|name| ToldByRow {
                name: name.to_owned(),
                kinds: kind_column(name),
            })
            .collect();
        NodeNames {
            several,
            told_by_row,
        }
    }

    /// Whether `variable`, bound to one of `elements`, is changed as what it
    /// may be: a value is no node, whatever a clause does with it.
    fn is_changed(&self, variable: &str, elements: &Elements) -> bool {
        elements.kind != ElementKind::Value && self.uses.changed.contains(variable)
    }

    /// Binds a variable inside an expression, or a column whose rows keep the
    /// kinds of what it holds.
    fn bind(&mut self, name: &str, origin: Origin) {
        // One nobody knows more of only matters when it hides another.
        if origin != self.origin(name) {
            self.variables.push((name.to_owned(), origin));
        }
    }

    /// Binds a column whose rows keep its value alone.
    fn bind_column(&mut self, name: &str, origin: Origin) {
        self.bind(name, settled(origin));
    }

    fn bind_some(&mut self, name: Option<&String>, origin: Origin) {
        if let Some(name) = name {
            self.bind_column(name, origin);
        }
    }

    /// What `walk` gives, leaving nothing it binds.
    fn inside<T>(&mut self, walk: impl FnOnce(&mut Self) -> T) -> T {
        let bound = self.variables.len();
        let given = walk(self);
        self.variables.truncate(bound);
        given
    }

    /// Walks `op` and what is below it, leaving bound what its rows carry.
    fn op(&mut self, op: &mut LogicalOp) {
        match op {
            LogicalOp::Project { input, items, .. } => {
                self.op(input);
                let aggregates: &[_] = match &**input {
                    LogicalOp::Aggregate { aggregates, .. } => aggregates,
                    _ => &[],
                };
                // A variable goes on with its columns, but for one the
                // aggregation below made, which has none.
                let is_made = |expr: &Expr| match expr {
                    Expr::Variable(name) => aggregates
                        .iter()
                        .any(|given| given.alias.as_ref() == Some(name)),
                    _ => true,
                };
                // Every item reads the rows below, not another item.
                let projected: Vec<Origin> = items
                    .iter_mut()
                    .map(|item| {
                        let made = item.slot.is_some() || is_made(&item.expr);
                        let mut told = self.column(&mut item.expr);
                        // Computed below, where the names it reads were bound:
                        // here an aggregate may have one of them.
                        if let Some(slot) = &item.slot {
                            told = Told::of(self.origin(slot));
                        }
                        let origin = told.origin.clone();
                        item.kinds = given_name(item).and_then(|name| {
                            if made && kind(&origin) != ElementKind::Value {
                                told.asked = self.uses.asked.contains(name);
                                told.changed = self.uses.changed.contains(name);
                            }
                            let used = told.asked || told.changed;
                            (used || !origin.is_settled()).then(|| Box::new(told))
                        });
                        origin
                    })
                    .collect();
                for (item, origin) in items.iter().zip(projected) {
                    if let Some(name) = &item.alias {
                        self.bind(name, origin);
                    }
                }
            }
            LogicalOp::Aggregate {
                input,
                group_by,
                aggregates,
                kinds,
            } => {
                self.op(input);
                let unsettled = |told: Told| (!told.origin.is_settled()).then_some(told);
                let mut left = Vec::with_capacity(group_by.len() + aggregates.len());
                let mut computed = Vec::new();
                for key in group_by {
                    let told = self.column(&mut key.expr);
                    if let Some(column) = &key.column {
                        computed.push((column.clone(), told.origin.clone()));
                    }
                    left.push(unsettled(told));
                }
                let mut given = Vec::with_capacity(aggregates.len());
                for aggregate in aggregates.iter_mut() {
                    let of = self.expr(&mut aggregate.arg);
                    let origin = match AggregateFn::resolve(&aggregate.function) {
                        Some(AggregateFn::Collect) => Origin::list_of(of.origin.clone()),
                        Some(AggregateFn::Min | AggregateFn::Max) => of.origin.clone(),
                        _ => Origin::Value,
                    };
                    // Passed on, or compared to be taken once.
                    let read = aggregate.distinct || !origin.is_settled();
                    left.push(unsettled(of).filter(|_| read));
                    given.push(origin);
                }
                let any = left.iter().any(Option::is_some);
                *kinds = if any { left } else { Vec::new() };
                for (column, origin) in computed {
                    self.bind(&column, origin);
                }
                for (aggregate, origin) in aggregates.iter().zip(given) {
                    if let Some(name) = &aggregate.alias {
                        self.bind(name, origin);
                    }
                }
            }
            LogicalOp::Unwind {
                input,
                expr,
                variable,
                elements,
                ..
            } => {
                self.unwinds = true;
                self.op(input);
                let list = self.expr(expr);
                let element = match &list.origin {
                    Origin::List(element) => Origin::clone(element),
                    // What is no list is unwound as the one element.
                    one => one.clone(),
                };
                *elements = bound_as(&element, list, || self.uses.asked.contains(variable));
                elements.changed_in_rows = self.is_changed(variable, elements);
                self.bind(variable, element);
            }
            LogicalOp::Foreach {
                input,
                variable,
                list,
                elements,
                body,
            } => {
                self.op(input);
                let list = self.expr(list);
                let (told, element) = elements_of(list, || self.uses.asked.contains(variable));
                *elements = told;
                elements.changed_in_rows = self.is_changed(variable, elements);
                self.inside(|bound| {
                    bound.bind(variable, element);
                    bound.op(body);
                });
            }
            LogicalOp::CallSubquery { input, body, .. } => {
                self.op(input);
                let given = self.inside(|bound| {
                    bound.op(body);
                    bound.given(body)
                });
                for (name, origin) in given {
                    self.bind(&name, origin);
                }
            }
            LogicalOp::Union { inputs, all } => {
                let branches: Vec<Vec<(String, Origin)>> = inputs
                    .iter_mut()
                    .map(|input| {
                        self.inside(|bound| {
                            bound.op(input);
                            bound.given(input)
                        })
                    })
                    .collect();
                // It ends the statement: its rows are only compared, when
                // equal ones are given once. Every branch gives the same names.
                let compared = branches.first().filter(|_| !*all);
                for (name, first) in compared.into_iter().flatten() {
                    let of_name = || {
                        branches.iter().map(|branch| {
                            let given = branch.iter().find(|(given, _)| given == name);
                            given.map_or(Origin::Value, |(_, origin)| origin.clone())
                        })
                    };
                    if !of_name().fold(first.clone(), Origin::or).is_settled() {
                        for (input, origin) in inputs.iter_mut().zip(of_name()) {
                            tell_kinds(input, name, &origin);
                        }
                    }
                }
            }
            LogicalOp::Upsert {
                pattern,
                on_match,
                on_create,
                nodes,
            } => {
                self.op(pattern);
                *nodes = self.node_names(on_match.iter().map(SetItem::variable).collect(), true);
                for_each_set_expr(on_match, &mut |child| {
                    if let OpChild::Expr(expr) = child {
                        self.expr(expr);
                    }
                });
                // Each part of what it creates may read what those before made.
                self.op(on_create);
            }
            op => {
                op.for_each_input_mut(&mut |input| self.op(input));
                let shares = matches!(
                    op,
                    LogicalOp::Update { .. }
                        | LogicalOp::RemoveOp { .. }
                        | LogicalOp::CloneNode { .. }
                        | LogicalOp::RetypeNode { .. }
                        | LogicalOp::Merge { .. }
                );
                let told = self.node_names(changed_by(op), shares);
                if let LogicalOp::Update { nodes, .. }
                | LogicalOp::RemoveOp { nodes, .. }
                | LogicalOp::Delete { nodes, .. }
                | LogicalOp::CloneNode { nodes, .. }
                | LogicalOp::RetypeNode { nodes, .. }
                | LogicalOp::MergeNodes { nodes, .. }
                | LogicalOp::RedirectEdges { nodes, .. }
                | LogicalOp::DetachDocument { nodes, .. }
                | LogicalOp::Merge { nodes, .. } = op
                {
                    *nodes = told;
                }
                if let LogicalOp::ProcedureCall {
                    yields: Some(yields),
                    ..
                } = op
                {
                    for column in yields {
                        column.asked = self.uses.asked.contains(&column.variable);
                        column.changed = self.uses.changed.contains(&column.variable);
                        column.told = column.asked || column.changed || self.versions;
                    }
                }
                op.for_each_own_expr_mut(&mut |expr| {
                    self.expr(expr);
                });
                self.bind_matched(op);
            }
        }
    }

    /// The columns by name that the rows of `op`, just walked, end with: what
    /// its last projection names. None when it ends without one.
    fn given(&self, op: &LogicalOp) -> Vec<(String, Origin)> {
        match op {
            LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Filter { input, .. } => self.given(input),
            LogicalOp::Project { items, .. } => items
                .iter()
                .filter_map(given_name)
                .map(|name| (name.to_owned(), self.origin(name)))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Binds the variables `op` itself gives its rows. That of a relationship
    /// holds its type alone, so in a list it identifies nothing.
    fn bind_matched(&mut self, op: &LogicalOp) {
        match op {
            LogicalOp::NodeScan { variable, .. }
            | LogicalOp::IndexScan { variable, .. }
            | LogicalOp::HnswScan {
                binding: variable, ..
            }
            | LogicalOp::TextIndexScan {
                binding: variable, ..
            }
            | LogicalOp::MergeNodes {
                target: variable, ..
            }
            | LogicalOp::CloneNode {
                target: variable, ..
            } => self.bind_column(variable, Origin::Node),
            LogicalOp::Traverse {
                target_variable,
                edge_variable,
                path_variable,
                ..
            } => {
                self.bind_column(target_variable, Origin::Node);
                self.bind_some(edge_variable.as_ref(), Origin::Value);
                self.bind_some(path_variable.as_ref(), Origin::Value);
            }
            LogicalOp::ShortestPath { path_variable, .. } => {
                self.bind_column(path_variable, Origin::Value);
            }
            LogicalOp::CreateNode { variable, .. } => {
                self.bind_some(variable.as_ref(), Origin::Node);
            }
            LogicalOp::CreateEdge { variable, .. } => {
                self.bind_some(variable.as_ref(), Origin::Value);
            }
            LogicalOp::DetachDocument {
                target_variable,
                edge_variable,
                ..
            } => {
                self.bind_column(target_variable, Origin::Node);
                self.bind_some(edge_variable.as_ref(), Origin::Value);
            }
            LogicalOp::ProcedureCall {
                yields: Some(yields),
                ..
            } => {
                for column in yields {
                    let origin = match column.told {
                        true => Origin::Differs,
                        false => Origin::Value,
                    };
                    self.bind(&column.variable, origin);
                }
            }
            _ => {}
        }
    }

    /// [`Self::expr`] for a column of the rows that follow: what a variable
    /// binds goes on with its columns.
    fn column(&mut self, expr: &mut Expr) -> Told {
        match expr {
            Expr::Variable(name) => Told::of(self.origin(name)),
            expr => self.expr(expr),
        }
    }

    /// Where the value of `expr` comes from, everything in it told. The parts
    /// are in the order [`told_value_of`] takes them.
    ///
    /// [`told_value_of`]: crate::executor::kinds::told_value_of
    fn expr(&mut self, expr: &mut Expr) -> Told {
        match expr {
            Expr::Literal(Value::Null) => Told::of(Origin::Nothing),
            Expr::Literal(Value::Array(items)) if items.is_empty() => {
                Told::of(Origin::list_of(Origin::Nothing))
            }
            Expr::Variable(name) => Told::of(self.taken(name)),
            Expr::Property { base, key } => {
                let base = self.expr(base);
                Told::made_of(base.origin.entry(key), vec![base])
            }
            Expr::Binary { left, op, right } => {
                let (left, right) = (self.expr(left), self.expr(right));
                match op {
                    BinOp::Add => Told::made_of(
                        plus(left.origin.clone(), right.origin.clone()),
                        vec![left, right],
                    ),
                    _ => Told::of(Origin::Value),
                }
            }
            Expr::Call { name, args, .. } => {
                let args: Vec<Told> = args.iter_mut().map(|arg| self.expr(arg)).collect();
                Told::made_of(of_call(name, &args), args)
            }
            Expr::List(items) => {
                let items: Vec<Told> = items.iter_mut().map(|item| self.expr(item)).collect();
                let element = either(&items);
                Told::made_of(Origin::list_of(element), items)
            }
            Expr::Map(entries) => {
                let values: Vec<Told> = entries
                    .iter_mut()
                    .map(|(_, value)| self.expr(value))
                    .collect();
                let named = entries.iter().zip(&values);
                let origin =
                    map_of(named.map(|((key, _), told)| (key.clone(), told.origin.clone())));
                Told::made_of(origin, values)
            }
            Expr::MapProjection { base, items } => {
                let mut parts = vec![self.expr(base)];
                let mut entries = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        MapProjItem::Property(key) => {
                            entries.push((key.clone(), parts[0].origin.entry(key)));
                        }
                        MapProjItem::Computed(key, value) => {
                            let told = self.expr(value);
                            entries.push((key.clone(), told.origin.clone()));
                            parts.push(told);
                        }
                    }
                }
                Told::made_of(map_of(entries.into_iter()), parts)
            }
            Expr::Case {
                operand,
                branches,
                otherwise,
            } => {
                if let Some(operand) = operand {
                    self.expr(operand);
                }
                let mut parts = Vec::with_capacity(branches.len() + 1);
                for (when, then) in branches {
                    self.expr(when);
                    parts.push(self.expr(then));
                }
                if let Some(otherwise) = otherwise {
                    parts.push(self.expr(otherwise));
                }
                Told::made_of(either(&parts), parts)
            }
            Expr::Subscript { base, index } => {
                let base = self.expr(base);
                self.expr(index);
                let origin = match (&base.origin, index.as_ref()) {
                    (Origin::Map(_), Expr::Literal(Value::String(key))) => base.origin.entry(key),
                    // Which entry is known once the key is.
                    (Origin::Map(_), _) if base.origin.holds_entity() => Origin::Differs,
                    (list, _) => list.element(),
                };
                Told::made_of(origin, vec![base])
            }
            Expr::Slice { base, start, end } => {
                let base = self.expr(base);
                for bound in [start, end].into_iter().flatten() {
                    self.expr(bound);
                }
                Told::made_of(base.origin.clone(), vec![base])
            }
            Expr::ListComprehension {
                var,
                list,
                filter,
                map,
                elements,
            } => {
                let list = self.expr(list);
                let (told, element) = elements_of(list, || {
                    [&mut *filter, &mut *map]
                        .into_iter()
                        .flatten()
                        .any(|body| asked_by_subquery(var, body))
                });
                *elements = told;
                self.inside(|bound| {
                    bound.bind(var, element.clone());
                    if let Some(filter) = filter {
                        bound.expr(filter);
                    }
                    match map {
                        Some(map) => {
                            let map = bound.expr(map);
                            Told::made_of(Origin::list_of(map.origin.clone()), vec![map])
                        }
                        None => Told::of(Origin::list_of(element)),
                    }
                })
            }
            Expr::ListQuantifier {
                var,
                list,
                predicate,
                elements,
                ..
            } => {
                let list = self.expr(list);
                let (told, element) = elements_of(list, || asked_by_subquery(var, predicate));
                *elements = told;
                self.inside(|bound| {
                    bound.bind(var, element);
                    bound.expr(predicate);
                });
                Told::of(Origin::Value)
            }
            Expr::Reduce {
                acc,
                init,
                var,
                list,
                step,
                elements,
                accumulated,
            } => {
                let init = self.expr(init);
                let list = self.expr(list);
                let (told, element) = elements_of(list, || asked_by_subquery(var, step));
                *elements = told;
                let (origin, step_told) =
                    self.reduced(acc, init.origin.clone(), (var, &element), step);
                *accumulated = step_told.map(|step_told| {
                    Box::new(Accumulated {
                        init,
                        step: step_told,
                        asked_by_subquery: asked_by_subquery(acc, step),
                    })
                });
                Told::of(origin)
            }
            Expr::CollectSubplan {
                subplan,
                projection: item,
                ..
            }
            | Expr::PatternComprehension {
                subplan, map: item, ..
            } => self.inside(|bound| {
                bound.op(&mut subplan.root);
                // Its elements stand in rows of its own.
                Told::of(Origin::list_of(settled(bound.expr(item).origin)))
            }),
            Expr::ExistsSubplan(subplan) | Expr::CountSubplan(subplan) => {
                self.inside(|bound| bound.op(&mut subplan.root));
                Told::of(Origin::Value)
            }
            other => {
                other.for_each_child_mut(&mut |child| match child {
                    ExprChild::Expr(child) => {
                        self.expr(child);
                    }
                    ExprChild::Plan(plan) => self.inside(|bound| bound.op(&mut plan.root)),
                });
                Told::of(Origin::Value)
            }
        }
    }

    /// Where `reduce(acc = start, var IN .. | step)` takes its value from, and
    /// where `step` does when that has to be told at every step: the
    /// accumulator is not the same from one to the next, holds nodes in the
    /// versions rows bind, or is an entity `step` asks for a part of.
    fn reduced(
        &mut self,
        acc: &str,
        start: Origin,
        (var, element): (&str, &Origin),
        step: &mut Expr,
    ) -> (Origin, Option<Told>) {
        let mut before = start;
        // What the first step makes of the start, `[]` above all, is what
        // every later one starts from.
        for _ in 0..2 {
            if self.walks_again == 0 || !before.is_known() {
                break;
            }
            self.walks_again -= 1;
            let next = self.step((acc, &before), (var, element), step);
            let after = before.clone().or(next.origin.clone());
            let asked = kind(&after) != ElementKind::Value && asks_for_part(acc, step);
            if after == before && !asked {
                let told = (!after.is_settled()).then_some(next);
                return (after, told);
            }
            before = if asked { Origin::Differs } else { after };
        }
        let next = self.step((acc, &Origin::Differs), (var, element), step);
        (Origin::Differs, Some(next))
    }

    fn step(
        &mut self,
        (acc, before): (&str, &Origin),
        (var, element): (&str, &Origin),
        step: &mut Expr,
    ) -> Told {
        self.inside(|bound| {
            bound.bind(acc, before.clone());
            bound.bind(var, element.clone());
            bound.expr(step)
        })
    }
}

/// What is known of a value that is one of `parts`.
fn either(parts: &[Told]) -> Origin {
    parts
        .iter()
        .fold(Origin::Nothing, |known, part| known.or(part.origin.clone()))
}

/// What the function `name` gives for `args`.
fn of_call(name: &str, args: &[Told]) -> Origin {
    let Some(function) = ScalarFn::resolve(name) else {
        return Origin::Value;
    };
    let first = args.first().map_or(&Origin::Value, |arg| &arg.origin);
    match function {
        // Of anything but a path they give NULL.
        ScalarFn::Nodes => Origin::list_of(Origin::Node),
        ScalarFn::Relationships => Origin::list_of(Origin::Relationship),
        ScalarFn::StartNode | ScalarFn::EndNode => Origin::Node,
        ScalarFn::Coalesce => either(args),
        ScalarFn::Head | ScalarFn::Last => first.element(),
        ScalarFn::Tail | ScalarFn::Reverse | ScalarFn::NullIf => first.clone(),
        _ => Origin::Value,
    }
}

/// Whether a subquery in `expr` asks for a part of what `variable` binds
/// around it. One bound anew inside `expr` counts as the same.
fn asked_by_subquery(variable: &str, expr: &mut Expr) -> bool {
    let mut asked = false;
    expr.for_each_subplan_mut(&mut |plan| asked = asked || plan_asks(variable, plan));
    asked
}

fn plan_asks(variable: &str, plan: &mut LogicalPlan) -> bool {
    let mut asked = false;
    plan.root
        .for_each_expr_mut(&mut |expr| asked = asked || asks_for_part(variable, expr));
    asked
}

/// Whether `expr`, its subqueries included, asks for a part of what
/// `variable` binds.
fn asks_for_part(variable: &str, expr: &mut Expr) -> bool {
    let mut asked = expr.reads_part_of(variable);
    expr.for_each_child_mut(&mut |child| {
        asked = asked
            || match child {
                ExprChild::Expr(child) => asks_for_part(variable, child),
                ExprChild::Plan(plan) => plan_asks(variable, plan),
            };
    });
    asked
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
