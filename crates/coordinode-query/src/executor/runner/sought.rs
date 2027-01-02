//! What a MERGE or UPSERT states of the match it did not find.

use std::borrow::Cow;
use std::sync::Arc;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};
use coordinode_core::txn::sought::{
    Crossing, SoughtCondition, SoughtEntries, SoughtHop, SoughtMatch, SoughtNode, SoughtPart,
    SoughtPath, SoughtProperty, SoughtRelationship,
};

use super::{
    DEFAULT_MAX_HOPS, ExecutionContext, ExecutionError, collect_bound_vars, collect_expr_vars,
    evaluate_with_storage,
};
use crate::executor::eval_neutral::evaluate;
use crate::executor::members::{Declared, compared_variables};
use crate::executor::row::Row;
use crate::plan::expr::Expr;
use crate::plan::{Direction, LengthBound};
use crate::planner::builder::{for_each_child, repeatable};
use crate::planner::logical::LogicalOp;

mod conditions;

use conditions::condition;

/// A property a pattern asks for, with the value asked for.
type Filter<'p> = (&'p str, &'p Expr);

/// A pattern taken apart: the node it starts at and the hops from it.
struct Asked<'p> {
    start: AskedNode<'p>,
    hops: Vec<AskedHop<'p>>,
    /// The row a shortest path gives is there whenever both ends are, with
    /// or without a path between them.
    ends_alone: bool,
}

struct AskedNode<'p> {
    variable: &'p str,
    labels: &'p [String],
    filters: Vec<Filter<'p>>,
    index: Option<crate::index::IndexId>,
}

struct AskedHop<'p> {
    variable: Option<&'p str>,
    types: &'p [String],
    direction: Direction,
    length: core::ops::RangeInclusive<u32>,
    filters: Vec<Filter<'p>>,
    end: AskedNode<'p>,
}

/// The values a pattern's filters are read from.
#[derive(Clone, Copy)]
struct Values<'v> {
    /// The row the statement runs for.
    row: &'v Row,
    /// The variables the match itself binds: a filter reading one has no
    /// value apart from it.
    bound: &'v std::collections::HashSet<String>,
    /// The match was joined to the row: a node the row binds is the very one
    /// the pattern names.
    joined: bool,
}

/// The properties of one element of a pattern.
#[derive(Default)]
struct AskedProperties {
    known: Vec<SoughtProperty>,
    /// The names of those the match itself gives a value, and of those it is
    /// to lack (NULL).
    dependent: Vec<String>,
}

impl<'p> Asked<'p> {
    /// The node at `place`, as [`SoughtPath::node_at`] counts them.
    fn node_at(&self, place: usize) -> &AskedNode<'p> {
        match place.checked_sub(1) {
            None => &self.start,
            Some(hop) => &self.hops[hop].end,
        }
    }

    /// What the pattern binds to `variable`.
    fn element(&self, variable: &str) -> Option<SoughtPart> {
        let nodes = core::iter::once(&self.start).chain(self.hops.iter().map(|hop| &hop.end));
        let place = nodes.map(|node| node.variable).position(|n| n == variable);
        place.map(SoughtPart::Node).or_else(|| {
            let mut hops = self.hops.iter();
            hops.position(|hop| hop.variable == Some(variable))
                .map(SoughtPart::Relationship)
        })
    }
}

/// What is built for a pattern beside its nodes and relationships.
struct Building<'b, 'm> {
    /// The conditions on what the match binds.
    conditions: Vec<SoughtCondition>,
    /// Pays for all of it before it is built.
    paid: &'b mut MemoryCharge<'m>,
}

impl ExecutionContext<'_> {
    /// State that the statement found no match of `pattern`, a node or a
    /// path, and creates one for it: the commit is refused when one was
    /// committed past the statement's view. A pattern nothing can equal (a
    /// NaN) states nothing.
    pub(super) fn depend_on_absence(&mut self, pattern: &LogicalOp) -> Result<(), ExecutionError> {
        let budget = std::sync::Arc::clone(&self.budget);
        let mut building = budget.empty_charge();
        let asked = asked_of(pattern)?;
        if let Some(sought) = self.sought(&bound_by(pattern), &asked, false, &mut building)? {
            self.keep_absent(sought, asked.ends_alone)?;
        }
        Ok(())
    }

    /// [`Self::depend_on_absence`] of a node bound to `variable` with
    /// `labels` and `properties`.
    pub(super) fn depend_on_no_node(
        &mut self,
        variable: &str,
        labels: &[String],
        properties: &[(String, Expr)],
    ) -> Result<(), ExecutionError> {
        let budget = std::sync::Arc::clone(&self.budget);
        let mut building = budget.empty_charge();
        let asked = Asked {
            start: AskedNode {
                variable,
                labels,
                filters: borrowed(properties),
                index: None,
            },
            hops: Vec::new(),
            ends_alone: false,
        };
        let bound = std::collections::HashSet::from([variable.to_owned()]);
        match self.sought(&bound, &asked, false, &mut building)? {
            Some(sought) => self.keep_absent(sought, false),
            None => Ok(()),
        }
    }

    /// As [`Self::depend_on_absence`], and as one step: no other statement
    /// doing the same for an equal pattern commits beside this one. The match
    /// was joined to the row the statement runs for, if there is one.
    pub(super) fn depend_on_no_match(&mut self, pattern: &LogicalOp) -> Result<(), ExecutionError> {
        let budget = std::sync::Arc::clone(&self.budget);
        // The key goes to the commit; the rest is paid again as it is kept.
        let mut kept = budget.empty_charge();
        let mut building = budget.empty_charge();
        let asked = asked_of(pattern)?;
        let Some(sought) = self.sought(&bound_by(pattern), &asked, true, &mut building)? else {
            return Ok(());
        };
        let declared = self.definitions_of(&sought)?;
        // The key; one of a path is made from either end, and the values of
        // a document are keyed member by member.
        let key_bytes = sought.claim_key_bytes();
        kept.grow(key_bytes)?;
        building.grow(3 * key_bytes)?;
        let pattern = sought.claim_key(|labels, name| {
            declared
                .iter()
                .filter(|(label, _)| labels.contains(label))
                .filter_map(|(_, definition)| definition.get_property(name))
                .flat_map(|property| property.unordered.iter().map(Vec::as_slice))
                .collect()
        });
        self.sync_txn_state();
        self.txn.reserve_claims(1).map_err(ExecutionError::Budget)?;
        self.txn.claim(Claim::new(
            ClaimScope::SoughtMatch {
                namespace: self.engine.namespace(),
                pattern,
            },
            ClaimPredicate::FoundOrCreated,
            self.txn.schema_generation(),
        ));
        kept.keep_until_query_ends();
        self.keep_absent(sought, asked.ends_alone)
    }

    /// State that the statement found no relationship `traverse` asks for
    /// between the nodes `from` and `to` it is crossed between, its values
    /// read from `row`, and creates one: as [`Self::depend_on_absence`].
    pub(super) fn depend_on_no_relationship(
        &mut self,
        traverse: &LogicalOp,
        (from, to): (NodeId, NodeId),
        row: &Row,
    ) -> Result<(), ExecutionError> {
        let LogicalOp::Traverse {
            edge_types,
            direction,
            length,
            target_variable,
            edge_filters,
            ..
        } = traverse
        else {
            return Ok(());
        };
        let budget = std::sync::Arc::clone(&self.budget);
        let mut building = budget.empty_charge();
        let hop = AskedHop {
            variable: None,
            types: edge_types,
            direction: *direction,
            length: hops_within(*length),
            filters: borrowed(edge_filters),
            end: AskedNode {
                variable: target_variable,
                labels: &[],
                filters: Vec::new(),
                index: None,
            },
        };
        let bound = std::collections::HashSet::new();
        let values = Values {
            row,
            bound: &bound,
            joined: false,
        };
        let length = hop.length.clone();
        let asked = Asked {
            start: AskedNode {
                variable: "",
                labels: &[],
                filters: Vec::new(),
                index: None,
            },
            hops: vec![hop],
            ends_alone: false,
        };
        let mut building = Building {
            conditions: Vec::new(),
            paid: &mut building,
        };
        let Some(relationship) = self.sought_relationship(&asked, 0, values, &mut building)? else {
            return Ok(());
        };
        building.paid.grow(size_of::<SoughtHop>() as u64)?;
        let path = SoughtPath {
            shard_id: self.shard_id,
            start: SoughtNode::in_hand(from),
            hops: vec![SoughtHop {
                relationship,
                length,
                end: SoughtNode::in_hand(to),
            }],
            conditions: building.conditions,
        };
        self.keep_absent(SoughtMatch::Path(path), false)
    }

    /// Hand `sought` to the transaction; `ends_alone` as [`Asked`] has it.
    fn keep_absent(&mut self, sought: SoughtMatch, ends_alone: bool) -> Result<(), ExecutionError> {
        self.sync_txn_state();
        let mut keep = |sought| {
            self.txn
                .depend_on_absence(sought)
                .map_err(ExecutionError::Budget)
        };
        match sought {
            SoughtMatch::Path(path) if ends_alone => {
                let ends = core::iter::once(path.start)
                    .chain(path.hops.into_iter().map(|hop| hop.end))
                    .enumerate();
                for (place, end) in ends {
                    let of_it = path.conditions.iter().cloned();
                    let of_it = of_it.filter_map(|condition| condition.of_node_alone(place));
                    keep(node_alone(path.shard_id, end, of_it.collect()))?;
                }
                Ok(())
            }
            sought => keep(sought),
        }
    }

    /// `asked`, whose match binds `bound`, with its values as the match read
    /// them; `None` when nothing can match it; `joined` as [`Values`] has it.
    /// `building` pays for it before it is built.
    fn sought(
        &mut self,
        bound: &std::collections::HashSet<String>,
        asked: &Asked<'_>,
        joined: bool,
        building: &mut MemoryCharge<'_>,
    ) -> Result<Option<SoughtMatch>, ExecutionError> {
        let none = Row::new();
        // Lent back below: building reads the schema through `self`.
        let correlated = self.correlated_row.take();
        let values = Values {
            row: correlated.as_ref().unwrap_or(&none),
            bound,
            joined,
        };
        let sought = self.sought_with(asked, values, building);
        self.correlated_row = correlated;
        sought
    }

    fn sought_with(
        &mut self,
        asked: &Asked<'_>,
        values: Values<'_>,
        building: &mut MemoryCharge<'_>,
    ) -> Result<Option<SoughtMatch>, ExecutionError> {
        let mut building = Building {
            conditions: Vec::new(),
            paid: building,
        };
        let building = &mut building;
        let Some(start) = self.sought_node(asked, 0, values, building)? else {
            return Ok(None);
        };
        if asked.hops.is_empty() {
            let start = match asked.start.index {
                Some(index) => self.found_by_index(start, index, building.paid)?,
                None => start,
            };
            let conditions = std::mem::take(&mut building.conditions);
            return Ok(Some(node_alone(self.shard_id, start, conditions)));
        }
        building
            .paid
            .grow((asked.hops.len() * size_of::<SoughtHop>()) as u64)?;
        let mut hops = Vec::with_capacity(asked.hops.len());
        for (at, hop) in asked.hops.iter().enumerate() {
            let Some(relationship) = self.sought_relationship(asked, at, values, building)? else {
                return Ok(None);
            };
            let Some(mut end) = self.sought_node(asked, at + 1, values, building)? else {
                return Ok(None);
            };
            // One name at two places is one node.
            let earlier = core::iter::once(asked.start.variable)
                .chain(asked.hops[..at].iter().map(|hop| hop.end.variable))
                .position(|name| !name.is_empty() && name == hop.end.variable);
            if let Some(place) = earlier {
                end = end.same_as(place);
            }
            hops.push(SoughtHop {
                relationship,
                length: hop.length.clone(),
                end,
            });
        }
        Ok(Some(SoughtMatch::Path(SoughtPath {
            shard_id: self.shard_id,
            start,
            hops,
            conditions: std::mem::take(&mut building.conditions),
        })))
    }

    /// The node `asked` has at `place`.
    fn sought_node(
        &self,
        asked: &Asked<'_>,
        place: usize,
        values: Values<'_>,
        building: &mut Building<'_, '_>,
    ) -> Result<Option<SoughtNode>, ExecutionError> {
        let AskedProperties { known, dependent } =
            self.asked_properties(asked, SoughtPart::Node(place), values, building)?;
        let paid = &mut *building.paid;
        let node = asked.node_at(place);
        let labels = copied(node.labels, paid)?;
        let in_hand = match values.row.get(node.variable) {
            Some(Value::Int(id)) if values.joined => Some(NodeId::from_raw(*id as u64)),
            _ => None,
        };
        Ok(SoughtNode::new(labels, known).map(|sought| {
            let sought = sought
                .depending_on_match(dependent)
                .evaluated_at(self.valid_now);
            match in_hand {
                Some(id) => sought.being(id),
                None => sought,
            }
        }))
    }

    /// The relationship `asked` has in hop `at`.
    fn sought_relationship(
        &self,
        asked: &Asked<'_>,
        at: usize,
        values: Values<'_>,
        building: &mut Building<'_, '_>,
    ) -> Result<Option<SoughtRelationship>, ExecutionError> {
        let AskedProperties { known, dependent } =
            self.asked_properties(asked, SoughtPart::Relationship(at), values, building)?;
        let hop = &asked.hops[at];
        let crossing = match hop.direction {
            Direction::Outgoing => Crossing::Along,
            Direction::Incoming => Crossing::Against,
            Direction::Both => Crossing::Either,
        };
        let types = copied(hop.types, building.paid)?;
        Ok(SoughtRelationship::new(types, crossing, known, dependent))
    }

    /// The values the filters of `on` ask for, with `building` paying for
    /// them. A constant is paid for before it is copied.
    fn asked_properties(
        &self,
        asked: &Asked<'_>,
        on: SoughtPart,
        values: Values<'_>,
        building: &mut Building<'_, '_>,
    ) -> Result<AskedProperties, ExecutionError> {
        let filters = match on {
            SoughtPart::Node(place) => &asked.node_at(place).filters,
            SoughtPart::Relationship(hop) => &asked.hops[hop].filters,
        };
        let Building { conditions, paid } = building;
        let mut properties = AskedProperties::default();
        let null = Expr::Literal(Value::Null);
        for &(name, expr) in filters {
            paid.grow((name.len() + size_of::<SoughtCondition>()) as u64)?;
            let mut depends_on = |expr, paid: &mut MemoryCharge<'_>| {
                properties.dependent.push(name.to_owned());
                let filter = (name, expr);
                let condition = condition(asked, on, filter, values, self.valid_now, paid)?;
                conditions.push(condition);
                Ok::<_, ExecutionError>(())
            };
            if reads_any(expr, values.bound) {
                depends_on(expr, paid)?;
                continue;
            }
            let value = evaluate(expr, values.row.into(), &Declared::nothing(paid.budget()))?;
            let value = value.into_value(paid)?;
            if value.is_null() {
                // One lacking the property matches, as one holding NULL.
                depends_on(&null, paid)?;
                continue;
            }
            let (name, field) = (name.to_owned(), self.interner.lookup(name));
            properties.known.push(SoughtProperty { name, field, value });
        }
        Ok(properties)
    }

    /// `sought` with the entries index `id` holds its nodes under, when that
    /// index can answer for them.
    fn found_by_index(
        &mut self,
        sought: SoughtNode,
        id: crate::index::IndexId,
        building: &mut MemoryCharge<'_>,
    ) -> Result<SoughtNode, ExecutionError> {
        use coordinode_core::index::encoding::encode_tuple;

        let [property] = sought.properties() else {
            return Ok(sought);
        };
        // Its encoding is no longer than the value's own key twice over.
        building.grow(2 * property.value.held_bytes())?;
        let Ok(tuple) = encode_tuple(std::slice::from_ref(&property.value)) else {
            return Ok(sought);
        };
        let Ok(index) = self.answering_index(id) else {
            return Ok(sought);
        };
        let entries = SoughtEntries {
            shard_id: self.shard_id,
            generations: self.index_scopes(&index)?.to_vec(),
            tuple,
            definition: crate::index::IndexDefinition::schema_key_of(id),
        };
        Ok(sought.found_by(entries))
    }

    /// The definitions of the labels `sought` names, by which a document
    /// property is equal to another; none are read when it asks for no such
    /// property.
    fn definitions_of(
        &mut self,
        sought: &SoughtMatch,
    ) -> Result<Vec<(String, Arc<LabelSchema>)>, ExecutionError> {
        let mut nodes = Vec::new();
        match sought {
            SoughtMatch::Node(node) => nodes.push(node),
            SoughtMatch::Path(path) => {
                nodes.push(&path.start);
                nodes.extend(path.hops.iter().map(|hop| &hop.end));
            }
        }
        let structured =
            |v: &Value| matches!(v, Value::Map(_) | Value::Array(_) | Value::Document(_));
        let mut definitions: Vec<(String, Arc<LabelSchema>)> = Vec::new();
        for node in nodes {
            if !node.properties().iter().any(|p| structured(&p.value)) {
                continue;
            }
            for label in node.labels() {
                if definitions.iter().any(|(known, _)| known == label) {
                    continue;
                }
                if let Some(definition) = self.shared_label_schema(label)? {
                    definitions.push((label.clone(), Arc::clone(definition)));
                }
            }
        }
        Ok(definitions)
    }
}

/// `pattern` with every filter that would give another value each time it is
/// evaluated, one with a subquery among them, replaced by the value it gives
/// now, so that the match, what is stated of it and what is created all go by
/// one. A filter reading what the match binds is left as it is. `paid` is of
/// `budget`.
pub(super) fn settled<'p, 'b>(
    pattern: &'p LogicalOp,
    budget: &'b Arc<QueryBudget>,
    ctx: &mut ExecutionContext<'_>,
    paid: &mut MemoryCharge<'b>,
) -> Result<Cow<'p, LogicalOp>, ExecutionError> {
    let mut varies = false;
    let mut bytes = 0;
    for_each_filter(pattern, &mut |expr| {
        varies |= !repeatable(expr);
        bytes += expr_bytes(expr);
    });
    if !varies {
        return Ok(Cow::Borrowed(pattern));
    }
    paid.grow(bytes)?;
    let bound = bound_by(pattern);
    let none = Row::new();
    // Lent back below: a subquery runs through `ctx`, over the row given it.
    let correlated = ctx.correlated_row.take();
    let row = correlated.as_ref().unwrap_or(&none);
    let mut settled = pattern.clone();
    let replaced = for_each_filter_mut(&mut settled, &mut |expr| {
        if !repeatable(expr) && !reads_any(expr, &bound) {
            let compared = compared_variables([&*expr], paid)?;
            ctx.load_compared_definitions(&compared, row)?;
            let value = evaluate_with_storage(expr, row, budget, ctx)?;
            let value = value.into_value(paid)?;
            *expr = Expr::Literal(value);
        }
        Ok(())
    });
    ctx.correlated_row = correlated;
    replaced?;
    Ok(Cow::Owned(settled))
}

/// Take `pattern` apart. The optimizer leaves the pattern of a MERGE or an
/// UPSERT a scan, the traversals from it, or a shortest path between two
/// scans; what else a filter above them requires only narrows the match, so
/// a match it leaves out is looked at once more and left out again.
fn asked_of(pattern: &LogicalOp) -> Result<Asked<'_>, ExecutionError> {
    let mut hops = Vec::new();
    let mut at = pattern;
    loop {
        at = match at {
            LogicalOp::Traverse {
                input,
                edge_types,
                direction,
                target_variable,
                target_labels,
                length,
                target_filters,
                edge_variable,
                edge_filters,
                ..
            } => {
                hops.push(AskedHop {
                    variable: edge_variable.as_deref(),
                    types: edge_types,
                    direction: *direction,
                    length: hops_within(*length),
                    filters: borrowed(edge_filters),
                    end: AskedNode {
                        variable: target_variable,
                        labels: target_labels,
                        filters: borrowed(target_filters),
                        index: None,
                    },
                });
                input
            }
            LogicalOp::ShortestPath {
                input,
                edge_types,
                direction,
                max_depth,
                ..
            } if hops.is_empty() => {
                let LogicalOp::CartesianProduct { left, right } = input.as_ref() else {
                    return Err(not_stated());
                };
                return Ok(Asked {
                    start: asked_node(left)?,
                    hops: vec![AskedHop {
                        variable: None,
                        types: edge_types,
                        direction: *direction,
                        length: hops_within(Some(LengthBound {
                            min: None,
                            max: Some(*max_depth),
                        })),
                        filters: Vec::new(),
                        end: asked_node(right)?,
                    }],
                    ends_alone: true,
                });
            }
            LogicalOp::Filter { input, .. } => input,
            _ => break,
        };
    }
    // Found from the last one back.
    hops.reverse();
    Ok(Asked {
        start: asked_node(at)?,
        hops,
        ends_alone: false,
    })
}

/// The variables a match of `pattern` binds.
fn bound_by(pattern: &LogicalOp) -> std::collections::HashSet<String> {
    let mut bound = std::collections::HashSet::new();
    collect_bound_vars(pattern, &mut bound);
    bound
}

fn asked_node(scan: &LogicalOp) -> Result<AskedNode<'_>, ExecutionError> {
    match scan {
        LogicalOp::NodeScan {
            variable,
            labels,
            property_filters,
        } => Ok(AskedNode {
            variable,
            labels,
            filters: borrowed(property_filters),
            index: None,
        }),
        LogicalOp::IndexScan {
            variable,
            label,
            index,
            property,
            value_expr,
            ..
        } => Ok(AskedNode {
            variable,
            labels: std::slice::from_ref(label),
            filters: vec![(property, value_expr)],
            index: Some(*index),
        }),
        _ => Err(not_stated()),
    }
}

/// `node` sought by itself, with the `conditions` on what it holds.
fn node_alone(shard_id: u16, node: SoughtNode, conditions: Vec<SoughtCondition>) -> SoughtMatch {
    if conditions.is_empty() {
        return SoughtMatch::Node(node);
    }
    SoughtMatch::Path(SoughtPath {
        shard_id,
        start: node,
        hops: Vec::new(),
        conditions,
    })
}

fn not_stated() -> ExecutionError {
    ExecutionError::Unsupported(
        "MERGE / UPSERT creates only for a pattern of nodes and the relationships between them"
            .into(),
    )
}

fn borrowed(filters: &[(String, Expr)]) -> Vec<Filter<'_>> {
    filters
        .iter()
        .map(|(name, value)| (&**name, value))
        .collect()
}

/// Copies of `names`, paid for first.
fn copied(names: &[String], paid: &mut MemoryCharge<'_>) -> Result<Vec<String>, ExecutionError> {
    let bytes: usize = names.iter().map(|n| size_of::<String>() + n.len()).sum();
    paid.grow(bytes as u64)?;
    Ok(names.to_vec())
}

/// How many relationships a traversal of `length` crosses.
fn hops_within(length: Option<LengthBound>) -> core::ops::RangeInclusive<u32> {
    let Some(length) = length else { return 1..=1 };
    // Within the ceiling, or one past it: a least length no path has.
    let least = length.min.unwrap_or(1).min(DEFAULT_MAX_HOPS + 1) as u32;
    let most = length.max.unwrap_or(DEFAULT_MAX_HOPS).min(DEFAULT_MAX_HOPS) as u32;
    least..=most
}

/// Whether `expr` reads one of the variables `bound`.
fn reads_any(expr: &Expr, bound: &std::collections::HashSet<String>) -> bool {
    if bound.is_empty() || matches!(expr, Expr::Literal(_) | Expr::Parameter(_)) {
        return false;
    }
    let mut read = Vec::new();
    collect_expr_vars(expr, &mut read);
    read.iter()
        .any(|name| variable_of(name, |variable| bound.contains(variable)).is_some())
}

/// The variable of `rows` that `name`, one an expression reads, is of.
pub(super) fn bound_in_rows<'n>(name: &'n str, rows: &[Row]) -> Option<&'n str> {
    variable_of(name, |variable| {
        rows.iter().any(|row| row.contains_key(variable))
    })
}

/// The variable that `name`, one an expression reads, is of: itself when it
/// `is_bound`, or else the longest one it carries a property of (`n.age`). A
/// quoted variable may hold dots itself.
fn variable_of(name: &str, is_bound: impl Fn(&str) -> bool) -> Option<&str> {
    let mut variable = name;
    while !is_bound(variable) {
        variable = variable.rsplit_once('.')?.0;
    }
    Some(variable)
}

pub(super) fn expr_bytes(expr: &Expr) -> u64 {
    let mut bytes = size_of::<Expr>() as u64;
    match expr {
        Expr::Literal(value) => bytes += value.held_bytes(),
        other => for_each_child(other, |child| bytes += expr_bytes(child)),
    }
    bytes
}

fn for_each_filter(op: &LogicalOp, f: &mut impl FnMut(&Expr)) {
    match op {
        LogicalOp::NodeScan {
            property_filters, ..
        } => property_filters.iter().for_each(|(_, expr)| f(expr)),
        LogicalOp::IndexScan { value_expr, .. } => f(value_expr),
        LogicalOp::Traverse {
            input,
            target_filters,
            edge_filters,
            ..
        } => {
            for_each_filter(input, f);
            let filters = target_filters.iter().chain(edge_filters);
            filters.for_each(|(_, expr)| f(expr));
        }
        LogicalOp::CartesianProduct { left, right } => {
            for_each_filter(left, f);
            for_each_filter(right, f);
        }
        LogicalOp::Filter { input, .. } | LogicalOp::ShortestPath { input, .. } => {
            for_each_filter(input, f);
        }
        _ => {}
    }
}

/// [`for_each_filter`], to change them.
fn for_each_filter_mut(
    op: &mut LogicalOp,
    f: &mut impl FnMut(&mut Expr) -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    match op {
        LogicalOp::NodeScan {
            property_filters, ..
        } => property_filters
            .iter_mut()
            .try_for_each(|(_, expr)| f(expr)),
        LogicalOp::IndexScan { value_expr, .. } => f(value_expr),
        LogicalOp::Traverse {
            input,
            target_filters,
            edge_filters,
            ..
        } => {
            for_each_filter_mut(input, f)?;
            let mut filters = target_filters.iter_mut().chain(edge_filters);
            filters.try_for_each(|(_, expr)| f(expr))
        }
        LogicalOp::CartesianProduct { left, right } => {
            for_each_filter_mut(left, f)?;
            for_each_filter_mut(right, f)
        }
        LogicalOp::Filter { input, .. } | LogicalOp::ShortestPath { input, .. } => {
            for_each_filter_mut(input, f)
        }
        _ => Ok(()),
    }
}
