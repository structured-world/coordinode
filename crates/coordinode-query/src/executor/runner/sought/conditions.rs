//! The properties a sought pattern asks for by what its match binds, judged
//! on a match committed meanwhile as this statement judges one it reads: by
//! the row its elements bind and the evaluator of expressions.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::types::{Value, map_entry_bytes};
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::txn::sought::{
    SoughtCandidate, SoughtCondition, SoughtCrossed, SoughtElement, SoughtPart,
};
use parking_lot::Mutex;

use super::{Asked, Values, variable_of};
use crate::executor::columns::NodeColumns;
use crate::executor::eval_neutral::eval_neutral_in;
use crate::executor::members::Declared;
use crate::executor::revisions::add_read_columns;
use crate::executor::row::{
    Row, column_entry_bytes, column_lookup_bytes, key_entry_bytes, property, row_held_bytes,
};
use crate::executor::runner::{
    ANONYMOUS_EDGE_BINDING, ExecutionError, NodeRowEnv, binding_columns, collect_expr_vars,
    filter_lookup_bytes, insert_charged, insert_edge_endpoints, insert_edge_type, named_value,
    node_row_from,
};
use crate::plan::expr::Expr;
use crate::planner::builder::for_each_child;

/// An inline filter with what the statement reads for it beside the match.
struct Judge {
    property: String,
    expr: Expr,
    /// The variables of the parts of the condition, in their order: the one
    /// the filter is on first.
    variables: Vec<String>,
    /// The properties read of the nodes; `None` for all of them.
    columns: Option<NodeColumns>,
    /// What the filter reads of the row the statement ran for. The match
    /// judged is bound over it for the evaluation alone, so that it is not
    /// copied for each one.
    row: Mutex<Row>,
    /// The instant the statement evaluates computed properties at.
    valid_now: i64,
}

/// Whether the elements of a pattern up to `other` include `part`: a filter is
/// judged once what it is on is bound, a hop's together.
fn is_bound_with(part: SoughtPart, other: SoughtPart) -> bool {
    // Hop `h` binds its relationship and the node at place `h + 1`.
    let step = |part| match part {
        SoughtPart::Node(place) => place,
        SoughtPart::Relationship(hop) => hop + 1,
    };
    step(part) <= step(other)
}

/// The condition that the property `name` of `on` equals `expr`, as a match
/// judges it at `valid_now`. `building` pays for all of it before it is
/// copied.
pub(super) fn condition(
    asked: &Asked<'_>,
    on: SoughtPart,
    (name, expr): (&str, &Expr),
    values: Values<'_>,
    valid_now: i64,
    building: &mut MemoryCharge<'_>,
) -> Result<SoughtCondition, ExecutionError> {
    let own = match on {
        SoughtPart::Node(place) => asked.node_at(place).variable,
        SoughtPart::Relationship(hop) => asked.hops[hop].variable.unwrap_or(ANONYMOUS_EDGE_BINDING),
    };
    let mut names = Vec::new();
    collect_expr_vars(expr, &mut names);
    add_read_columns(expr, &mut names);
    names.sort_unstable();
    names.dedup();
    // A node named twice is read at the first place; one without a name is
    // itself alone.
    let named_first = (!own.is_empty()).then(|| asked.element(own)).flatten();
    let first = named_first.unwrap_or(on);
    let mut parts = vec![first];
    let mut variables = vec![own.to_owned()];
    // One column named by a variable and its property.
    let mut joined = false;
    for name in &names {
        let Some(variable) = variable_of(name, |name| asked.element(name).is_some()) else {
            continue;
        };
        joined |= variable != name;
        // One bound later is what it is without the match there too.
        if let Some(part) = asked.element(variable)
            && is_bound_with(part, on)
            && !parts.contains(&part)
        {
            parts.push(part);
            variables.push(variable.to_owned());
        }
    }
    // The match binds what is its own; a name of the row that only begins as
    // one of the match does is the row's.
    let is_lent = |name: &String| {
        let own = variable_of(name, |name| variables.iter().any(|own| own == name));
        own.is_none_or(|own| own != name && !values.row.contains_key(own))
    };
    let lent = || {
        let outer = names.iter().filter(|name| is_lent(name));
        outer.flat_map(|name| binding_columns(values.row, name))
    };
    let copied: u64 = lent()
        .map(|(column, value)| map_entry_bytes(column) + value.held_bytes())
        .sum();
    let named: usize = variables
        .iter()
        .map(|v| size_of::<String>() + v.len())
        .sum();
    // The names of the columns read are each in the expression.
    let fixed = size_of::<Judge>() + name.len() + 2 * named;
    let held = 2 * super::expr_bytes(expr) + copied + fixed as u64;
    building.grow(held)?;
    let row = lent()
        .map(|(column, value)| (column.clone(), value.clone()))
        .collect();
    let judge = Judge {
        property: name.to_owned(),
        expr: expr.clone(),
        columns: if joined || reads_below(expr) {
            None
        } else {
            NodeColumns::for_filter(&variables, name, expr)
        },
        variables,
        row: Mutex::new(row),
        valid_now,
    };
    let reads = parts.split_off(1);
    Ok(SoughtCondition::new(first, reads, held, move |candidate| {
        judge.holds(candidate)
    }))
}

/// Whether `expr` reads a member of a property, which a column named by the
/// whole path can hold as well.
fn reads_below(expr: &Expr) -> bool {
    if let Expr::Property { base, .. } = expr
        && matches!(base.as_ref(), Expr::Property { .. })
    {
        return true;
    }
    let mut below = false;
    for_each_child(expr, |child| below = below || reads_below(child));
    below
}

impl Judge {
    fn holds(&self, candidate: &SoughtCandidate<'_>) -> Result<bool, BudgetStop> {
        let unmetered;
        let budget = match candidate.budget {
            Some(budget) => budget,
            None => {
                unmetered = QueryBudget::new(u64::MAX);
                &unmetered
            }
        };
        match self.holds_in(&mut self.row.lock(), candidate, budget) {
            Ok(holds) => Ok(holds),
            Err(ExecutionError::Budget(stop)) => Err(stop),
            // The statement run again on this match meets the failure itself.
            Err(_) => Ok(true),
        }
    }

    /// Judge the filter over `row` with `candidate` bound over it, and leave
    /// `row` as it was. `budget` pays for each copy before it is made and
    /// until it is dropped.
    fn holds_in(
        &self,
        row: &mut Row,
        candidate: &SoughtCandidate<'_>,
        budget: &QueryBudget,
    ) -> Result<bool, ExecutionError> {
        let definitions: HashMap<String, Option<Arc<LabelSchema>>> = candidate
            .elements
            .iter()
            .filter_map(|element| match element {
                Some(SoughtElement::Node { definition, .. }) => *definition,
                _ => None,
            })
            .map(|definition| (definition.name.clone(), Some(Arc::clone(definition))))
            .collect();
        let env = NodeRowEnv {
            interner: candidate.fields,
            schemas: &definitions,
            labels: candidate.labels,
            valid_now: self.valid_now,
            correlated_row: None,
            columns: self.columns.as_ref(),
            declared: Declared::none(),
        };
        let mut charge = budget.empty_charge();
        let mut bound = Row::new();
        for (variable, element) in self.variables.iter().zip(candidate.elements) {
            match element {
                Some(SoughtElement::Node { id, record, .. }) => {
                    let id = id.as_raw();
                    // Without a revision: a filter that asks for one fails
                    // here, and the statement judges the match itself.
                    let record = (*record, ());
                    let node = node_row_from(variable, id, record, &[], &env, &mut charge)?;
                    bound.extend(node.into_iter().flatten());
                }
                Some(SoughtElement::Relationship(crossed)) => {
                    bind_crossed(&mut bound, variable, crossed, candidate.fields, &mut charge)?;
                }
                None => {}
            }
        }
        let columns = bound.keys();
        let entries =
            columns.map(|column| map_entry_bytes(column) + size_of::<Option<Value>>() as u64);
        charge.grow(entries.sum())?;
        let mut displaced = Vec::with_capacity(bound.len());
        for (column, value) in bound {
            let before = row.insert(column.clone(), value);
            displaced.push((column, before));
        }
        let holds = self.evaluate(row, &definitions, budget);
        for (column, before) in displaced {
            match before {
                Some(before) => row.insert(column, before),
                None => row.remove(&column),
            };
        }
        holds
    }

    /// Whether `row`, with the match bound, holds the property.
    fn evaluate(
        &self,
        row: &Row,
        definitions: &HashMap<String, Option<Arc<LabelSchema>>>,
        budget: &QueryBudget,
    ) -> Result<bool, ExecutionError> {
        let mut charge = budget.empty_charge();
        let on = self.variables.first().map_or("", String::as_str);
        let name = self.property.as_str();
        charge.grow(column_lookup_bytes(on, name) + filter_lookup_bytes(&self.expr))?;
        let declared = Declared::once(definitions, budget);
        let actual = property(row, on, name).unwrap_or(&Value::Null);
        if let Some(expected) = named_value(&self.expr, row, None) {
            return Ok(declared.holds(row, on, name, actual, expected, None)?);
        }
        // What the evaluation copies out of the row.
        charge.grow(row_held_bytes(row))?;
        let expected = eval_neutral_in(&self.expr, row, &declared)?;
        Ok(declared.holds(row, on, name, actual, &expected, None)?)
    }
}

/// Bind the relationship `crossed` to `variable`, as a traversal binds it.
fn bind_crossed(
    row: &mut Row,
    variable: &str,
    crossed: &SoughtCrossed<'_>,
    fields: &FieldInterner,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), ExecutionError> {
    let columns: u64 = ["__type__", "__src__", "__tgt__"]
        .iter()
        .map(|name| column_entry_bytes(variable, name))
        .sum();
    let values = 4 * size_of::<Value>() + 2 * crossed.edge_type.len();
    charge.grow(columns + key_entry_bytes(variable.len()) + values as u64)?;
    insert_edge_type(row, variable, crossed.edge_type);
    insert_edge_endpoints(row, variable, (crossed.source, crossed.target));
    for (field, value) in crossed.stored {
        if let Some(name) = fields.resolve(*field) {
            insert_charged(row, variable, name, value, charge)?;
        }
    }
    if let Some((name, value)) = crossed.identity {
        insert_charged(row, variable, name, value, charge)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
