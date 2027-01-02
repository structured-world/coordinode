//! The revisions of the records a statement's nodes were read from, carried
//! in its rows from the read of each value to `recordVersion`.

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_modality::LocalNodeStore;
use coordinode_storage::engine::{KeepRevision, Revision, UNKNOWN_REVISION};

use super::eval::EvalError;
use super::evaluated::{Evaluated, Scope};
use super::row::{ColumnsToAdd, Row, property};
use super::runner::{ExecutionContext, ExecutionError};
use crate::function::ScalarFn;
use crate::plan::expr::Expr;
use crate::planner::builder::for_each_child;
use crate::planner::record_revisions::AskedRevisions;

/// What every revision column's name starts with, followed by the variable.
/// No name of a statement holds a backtick, quoted or not, so this is none
/// of its variables, properties, aliases or renderings; nor is it the origin
/// or the kinds kept beside a value, or a binding the planner names itself:
/// after the backticks they start with, none has this name and one more.
const MARK: &str = "`version`";

/// The column holding the revision of the node bound to `variable`.
pub(crate) fn column(variable: &str) -> String {
    let mut name = String::with_capacity(MARK.len() + variable.len());
    name.push_str(MARK);
    name.push_str(variable);
    name
}

/// The variable whose node's revision the column `name` holds, when it is such
/// a column.
pub(crate) fn variable_of(name: &str) -> Option<&str> {
    name.strip_prefix(MARK)
}

/// Whether `name` is the column of a revision.
pub(crate) fn is_column(name: &str) -> bool {
    variable_of(name).is_some()
}

/// The column of `variable`'s revision: a revision, or NULL for a plain value,
/// allocates nothing itself.
fn column_to_add(variable: &str) -> ColumnsToAdd {
    ColumnsToAdd::one((MARK.len() + variable.len()) as u64)
}

/// What that column takes in a row of `len` columns, at most.
fn column_growth(len: usize, variable: &str) -> u64 {
    column_to_add(variable).growth_of(len)
}

/// What a read keeps of a node's revision and puts in the node's row:
/// nothing for a statement that asks for none, compiled apart from the reads
/// of one that does.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not say how a revision is put in a row",
    label = "not a row revision",
    note = "pass `()` for a node whose revision nobody asked for, `Revision` for one that is asked"
)]
pub(crate) trait RowRevision: KeepRevision + Send + Sync {
    /// The column [`Self::put`] adds to a row binding a node to `variable`.
    fn to_add(variable: &str) -> ColumnsToAdd;

    /// Put it in `row`, whose node is bound to `variable`. The caller pays for
    /// the column [`Self::to_add`] tells of.
    fn put(self, row: &mut Row, variable: &str);

    /// What a value proved to have no single revision keeps.
    fn unknown() -> Self {
        Self::keep(|| UNKNOWN_REVISION)
    }
}

impl RowRevision for () {
    #[inline]
    fn to_add(_: &str) -> ColumnsToAdd {
        ColumnsToAdd::default()
    }

    #[inline]
    fn put(self, _: &mut Row, _: &str) {}
}

impl RowRevision for Revision {
    fn to_add(variable: &str) -> ColumnsToAdd {
        column_to_add(variable)
    }

    fn put(self, row: &mut Row, variable: &str) {
        // The timestamp's bits: every u64 is an i64 the same way.
        row.insert(column(variable), Value::Int(self.0.cast_signed()));
    }
}

/// Copy the revision `from` was read with to the name `to` in `out`, charging
/// `charge` for the column before it is made.
pub(crate) fn pass_on(
    row: &Row,
    from: &str,
    out: &mut Row,
    to: &str,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    if let Some(revision) = row.get(&column(from)) {
        charge.grow(column_growth(out.len(), to))?;
        out.insert(column(to), revision.clone());
    }
    Ok(())
}

/// Say that `name` is bound to a plain value in `row`, whatever node the name
/// was before: the columns read with that node may still be there, and answer
/// neither for the value nor for its being a node. `charge` pays for the
/// column before it is made.
pub(crate) fn bind_value(
    row: &mut Row,
    name: &str,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    charge.grow(column_growth(row.len(), name))?;
    row.insert(column(name), Value::Null);
    Ok(())
}

/// [`bind_value`] in each of `rows`, an operator's finished output, charged
/// until the query ends as the rows are.
pub(crate) fn bind_values(
    rows: &mut [Row],
    name: &str,
    ctx: &ExecutionContext<'_>,
) -> Result<(), ExecutionError> {
    ctx.budget.work(rows.len() as u64)?;
    let mut held = ctx.budget.empty_charge();
    for row in rows {
        bind_value(row, name, &mut held)?;
    }
    held.keep_until_query_ends();
    Ok(())
}

/// Say in each of `rows` that `name` is bound to a node just made, which has
/// no revision yet, whatever the name was in the row it was made for.
pub(crate) fn bind_created(
    rows: &mut [Row],
    name: &str,
    budget: &QueryBudget,
) -> Result<(), ExecutionError> {
    budget.work(rows.len() as u64)?;
    let column = column(name);
    for row in rows {
        row.remove(&column);
    }
    Ok(())
}

/// What becomes of the revisions of a projection's input.
pub(crate) struct ProjectedRevisions<'p> {
    /// The names it gives that are asked for a revision, each with the
    /// revision's column of the node it names bare; `None` for any other
    /// value. A name given twice is the last one's, as its column is.
    names: Vec<(&'p str, Option<String>)>,
    /// The revision columns a copied `*` brings that nobody asks for past the
    /// projection.
    dropped: Vec<String>,
}

impl<'p> ProjectedRevisions<'p> {
    /// Of a projection giving each name `given`, and `None` for a `*`, whose
    /// input brings the revisions `below` and whose rows are asked for
    /// `above`.
    pub(crate) fn of(
        given: impl Iterator<Item = Option<(&'p str, Option<&'p str>)>>,
        below: Option<&AskedRevisions>,
        above: Option<&AskedRevisions>,
    ) -> Self {
        let is_asked = |name: &str| above.is_some_and(|asked| asked.of(name));
        let mut names: Vec<(&str, Option<String>)> = Vec::new();
        let mut copies_all = false;
        for item in given {
            let Some((name, node)) = item else {
                copies_all = true;
                continue;
            };
            if !is_asked(name) {
                continue;
            }
            let node = node.map(column);
            match names.iter_mut().find(|(earlier, _)| *earlier == name) {
                Some(earlier) => earlier.1 = node,
                None => names.push((name, node)),
            }
        }
        let dropped = below
            .filter(|_| copies_all)
            .into_iter()
            .flat_map(AskedRevisions::variables)
            .filter(|name| !is_asked(name))
            .map(column)
            .collect();
        Self { names, dropped }
    }

    /// Read into `found` the revision of each name's own value in `row`,
    /// before the projection moves the columns of `row` out: NULL for a plain
    /// value, `None` for a node without one.
    pub(crate) fn read(&self, row: &Row, found: &mut Vec<Option<Value>>) {
        found.clear();
        found.extend(self.names.iter().map(|(_, node)| match node {
            None => Some(Value::Null),
            Some(node) => row.get(node).cloned(),
        }));
    }

    /// Give each name in the projected `out` the revision [`Self::read`]
    /// `found` for it, and none of the node a copied `*` left under the name.
    /// `charge` pays for each column before it is made.
    pub(crate) fn give(
        &self,
        found: &mut Vec<Option<Value>>,
        out: &mut Row,
        charge: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        for column in &self.dropped {
            out.remove(column);
        }
        for ((name, _), revision) in self.names.iter().zip(found.drain(..)) {
            let named = column(name);
            match revision {
                None => {
                    out.remove(&named);
                }
                Some(revision) => {
                    charge.grow(column_growth(out.len(), name))?;
                    out.insert(named, revision);
                }
            }
        }
        Ok(())
    }
}

/// Say in `outer`, before the columns of the subquery's row `inner` are added
/// to it, what each name bound by `inner` without a revision is: a node with
/// none to prove, or a plain value. One it keeps comes over with its columns.
/// `charge` pays for each column before it is made.
pub(crate) fn shadow(
    outer: &mut Row,
    inner: &Row,
    asked: &AskedRevisions,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    for name in asked.variables() {
        let revision = column(name);
        if !inner.contains_key(name) || inner.contains_key(&revision) {
            continue;
        }
        let state = match property(inner, name, "__label__") {
            Some(_) => Value::Int(UNKNOWN_REVISION.cast_signed()),
            None => Value::Null,
        };
        charge.grow(column_growth(outer.len(), name))?;
        outer.insert(revision, state);
    }
    Ok(())
}

/// Add to `names` the revision columns `expr` reads: a row lent to its
/// evaluation by names has to lend them too.
pub(crate) fn add_read_columns(expr: &Expr, names: &mut Vec<String>) {
    match expr {
        Expr::Call { name, args, .. }
            if ScalarFn::resolve(name) == Some(ScalarFn::RecordVersion) =>
        {
            match args.as_slice() {
                [Expr::Variable(variable)] => names.push(column(variable)),
                args => args.iter().for_each(|arg| add_read_columns(arg, names)),
            }
        }
        // A call on a list variable names no binding by now, so any variable
        // still called on is one of the row's.
        Expr::ListComprehension {
            list, filter, map, ..
        } => {
            let parts = [Some(list), filter.as_ref(), map.as_ref()];
            for part in parts.into_iter().flatten() {
                add_read_columns(part, names);
            }
        }
        Expr::ListQuantifier {
            list, predicate, ..
        } => {
            for part in [list, predicate] {
                add_read_columns(part, names);
            }
        }
        Expr::Reduce {
            init, list, step, ..
        } => {
            for part in [init, list, step] {
                add_read_columns(part, names);
            }
        }
        other => for_each_child(other, |child| add_read_columns(child, names)),
    }
}

/// Leave every node of `rows` this transaction has written without a
/// revision, under each name it is bound to: the change has none before it
/// commits, and the one the node was read with is not the value's any more.
pub(crate) fn forget_written(
    rows: &mut [Row],
    asked: &AskedRevisions,
    ctx: &ExecutionContext<'_>,
) -> Result<(), ExecutionError> {
    let deltas = ctx.txn.node_deltas();
    ctx.budget.work(deltas.len() as u64)?;
    let written = || {
        deltas
            .iter()
            .filter_map(|(key, _)| coordinode_core::graph::node::decode_written_node(key))
            .filter(|(shard, _)| *shard == ctx.shard_id)
            .map(|(_, id)| id)
    };
    let count = written().count();
    let _held = ctx
        .budget
        .reserve((count * core::mem::size_of::<NodeId>()) as u64)?;
    let mut changed: Vec<NodeId> = Vec::with_capacity(count);
    changed.extend(written());
    changed.sort_unstable();
    let names: Vec<(&str, String)> = asked.variables().map(|v| (v, column(v))).collect();
    for row in rows {
        ctx.budget.work(1)?;
        for (variable, column) in &names {
            let Some(Value::Int(id)) = row.get(*variable) else {
                continue;
            };
            let id = NodeId::from_raw(id.cast_unsigned());
            // A plain value that happens to equal the id stays one.
            let Some(revision @ Value::Int(_)) = row.get_mut(column) else {
                continue;
            };
            if changed.binary_search(&id).is_ok()
                || LocalNodeStore::is_written_in(ctx.txn.write_buffer(), ctx.shard_id, id)
            {
                *revision = Value::Int(UNKNOWN_REVISION.cast_signed());
            }
        }
    }
    Ok(())
}

/// `recordVersion(variable)`: the eight big-endian bytes of the commit
/// timestamp the node's visible value was written at, NULL for a null node.
///
/// # Errors
///
/// [`EvalError::RevisionUnavailable`] for a node whose value has no committed
/// revision or none that can be proved, [`EvalError::NotANode`] for an
/// argument that is no node; [`EvalError::Budget`] when `budget` does not
/// cover the bytes.
pub(crate) fn record_version<'v, 'b>(
    variable: Option<&str>,
    argument: Option<&Value>,
    scope: Scope<'v>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    const NOT_A_NODE: EvalError = EvalError::NotANode("recordVersion");
    let variable = match argument {
        Some(Value::Null) => return Ok(Evaluated::NULL),
        // A bound node is its id beside the columns read with it.
        Some(Value::Int(_)) => variable.ok_or(NOT_A_NODE)?,
        _ => return Err(NOT_A_NODE),
    };
    // A list variable is an element, whatever the row binds to its name.
    if scope.local_entry(variable).is_some() {
        return Err(NOT_A_NODE);
    }
    let revision = {
        let _name = budget.reserve((MARK.len() + variable.len()) as u64)?;
        scope.row_column(&column(variable))
    };
    match revision {
        Some(Value::Int(bits)) if bits.cast_unsigned() != UNKNOWN_REVISION => {
            let token = bits.cast_unsigned().to_be_bytes();
            Ok(Evaluated::made_within(token.len() as u64, budget, || {
                Value::Binary(token.to_vec())
            })?)
        }
        // The name went from a node to a value.
        Some(Value::Null) => Err(NOT_A_NODE),
        Some(_) => Err(EvalError::RevisionUnavailable),
        // Every row of a node names its label: one without a revision was
        // made by this statement, or read from where no single commit wrote
        // it.
        None if scope.column(variable, "__label__").is_some() => {
            Err(EvalError::RevisionUnavailable)
        }
        None => Err(NOT_A_NODE),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
