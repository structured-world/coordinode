//! The revisions of the records a statement's nodes were read from, carried
//! in its rows from the read of each value to `recordVersion`.

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_modality::LocalNodeStore;
use coordinode_storage::engine::{KeepRevision, Revision, UNKNOWN_REVISION};

use super::eval::EvalError;
use super::row::{Row, key_entry_bytes, property};
use super::runner::{ExecutionContext, ExecutionError};
use crate::function::ScalarFn;
use crate::plan::expr::Expr;
use crate::planner::builder::for_each_child;
use crate::planner::record_revisions::AskedRevisions;

/// What every revision column's name starts with, followed by the variable.
/// No name of a statement holds a backtick, quoted or not, so this is none
/// of its variables, properties, aliases or renderings; nor is it a binding
/// the planner names itself (an unnamed node or relationship, a computed
/// key), whatever the variable is called: no such name holds a colon.
const MARK: &str = "``version:";

/// The column holding the revision of the node bound to `variable`.
pub(crate) fn column(variable: &str) -> String {
    let mut name = String::with_capacity(MARK.len() + variable.len());
    name.push_str(MARK);
    name.push_str(variable);
    name
}

/// Whether `name` is the column of a revision.
pub(crate) fn is_column(name: &str) -> bool {
    name.starts_with(MARK)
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
    /// Put it in `row`, whose node is bound to `variable`, charging `charge`
    /// for the column before it is made.
    fn bind(
        self,
        row: &mut Row,
        variable: &str,
        charge: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError>;

    /// What a value proved to have no single revision keeps.
    fn unknown() -> Self {
        Self::keep(|| UNKNOWN_REVISION)
    }
}

impl RowRevision for () {
    #[inline]
    fn bind(self, _: &mut Row, _: &str, _: &mut MemoryCharge<'_>) -> Result<(), ExecutionError> {
        Ok(())
    }
}

impl RowRevision for Revision {
    fn bind(
        self,
        row: &mut Row,
        variable: &str,
        charge: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError> {
        // The timestamp's bits: every u64 is an i64 the same way.
        let value = Value::Int(self.0.cast_signed());
        charge.grow(key_entry_bytes(MARK.len() + variable.len()) + value.held_bytes())?;
        row.insert(column(variable), value);
        Ok(())
    }
}

/// Copy the revision `from` was read with to the name `to` in `out`.
pub(crate) fn pass_on(row: &Row, from: &str, out: &mut Row, to: &str) {
    if let Some(revision) = row.get(&column(from)) {
        out.insert(column(to), revision.clone());
    }
}

/// Say that `name` is bound to a plain value in `row`, whatever node the name
/// was before: the columns read with that node may still be there, and answer
/// neither for the value nor for its being a node.
pub(crate) fn bind_value(row: &mut Row, name: &str) {
    row.insert(column(name), Value::Null);
}

/// [`bind_value`] in each of `rows`, an operator's finished output, charged
/// until the query ends as the rows are.
pub(crate) fn bind_values(
    rows: &mut [Row],
    name: &str,
    ctx: &ExecutionContext<'_>,
) -> Result<(), ExecutionError> {
    let added = key_entry_bytes(MARK.len() + name.len()) + Value::Null.held_bytes();
    ctx.budget.work(rows.len() as u64)?;
    ctx.hold(rows.len() as u64 * added)?;
    for row in rows {
        bind_value(row, name);
    }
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
    /// The names it gives that are asked for a revision, each with the node
    /// it names bare; `None` for any other value. A name given twice is the
    /// last one's, as its column is.
    names: Vec<(&'p str, Option<&'p str>)>,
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
        let mut names: Vec<(&str, Option<&str>)> = Vec::new();
        let mut copies_all = false;
        for item in given {
            let Some((name, node)) = item else {
                copies_all = true;
                continue;
            };
            if !is_asked(name) {
                continue;
            }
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

    /// Give each name in `out`, projected from `row`, the revision of its own
    /// value, and none of the node a copied `*` left under the name.
    pub(crate) fn carry(&self, row: &Row, out: &mut Row) {
        for column in &self.dropped {
            out.remove(column);
        }
        for (name, node) in &self.names {
            match node {
                None => bind_value(out, name),
                Some(node) => {
                    out.remove(&column(name));
                    pass_on(row, node, out, name);
                }
            }
        }
    }
}

/// Say in `outer`, before the columns of the subquery's row `inner` are added
/// to it, what each name bound by `inner` without a revision is: a node with
/// none to prove, or a plain value. One it keeps comes over with its columns.
pub(crate) fn shadow(outer: &mut Row, inner: &Row, asked: &AskedRevisions) {
    for name in asked.variables() {
        let revision = column(name);
        if !inner.contains_key(name) || inner.contains_key(&revision) {
            continue;
        }
        let state = match property(inner, name, "__label__") {
            Some(_) => Value::Int(UNKNOWN_REVISION.cast_signed()),
            None => Value::Null,
        };
        outer.insert(revision, state);
    }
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

/// Take every revision column out of `row`: an answer has only what the
/// statement returns.
pub(crate) fn drop_columns(row: &mut Row) {
    row.retain(|name, _| !is_column(name));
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
/// argument that is no node.
pub(crate) fn record_version(
    variable: Option<&str>,
    argument: Option<&Value>,
    row: &Row,
) -> Result<Value, EvalError> {
    const NOT_A_NODE: EvalError = EvalError::NotANode("recordVersion");
    let variable = match argument {
        Some(Value::Null) => return Ok(Value::Null),
        // A bound node is its id beside the columns read with it.
        Some(Value::Int(_)) => variable.ok_or(NOT_A_NODE)?,
        _ => return Err(NOT_A_NODE),
    };
    match row.get(&column(variable)) {
        Some(Value::Int(bits)) if bits.cast_unsigned() != UNKNOWN_REVISION => {
            Ok(Value::Binary(bits.cast_unsigned().to_be_bytes().to_vec()))
        }
        // The name went from a node to a value.
        Some(Value::Null) => Err(NOT_A_NODE),
        Some(_) => Err(EvalError::RevisionUnavailable),
        // Every row of a node names its label: one without a revision was
        // made by this statement, or read from where no single commit wrote
        // it.
        None if property(row, variable, "__label__").is_some() => {
            Err(EvalError::RevisionUnavailable)
        }
        None => Err(NOT_A_NODE),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
