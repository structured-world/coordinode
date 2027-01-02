//! The procedure catalog `CALL` dispatches to.
//!
//! A procedure declares its signature: typed inputs with optional defaults,
//! typed outputs, and the mode that says what it touches. A call is checked
//! against the signature before the procedure runs, and the signatures are
//! what `dbms.procedures()` lists, so a listed procedure is one `CALL`
//! reaches and a reachable one is listed.
//!
//! The CE catalog is [`ProcedureRegistry::with_builtins`]. An enterprise
//! layer or an embedder adds its own procedures with
//! [`ProcedureRegistry::register`] at startup; there is no loading at run
//! time.

mod builtin;
mod index_builds;
mod index_checks;

use core::fmt;
use std::collections::BTreeMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, MemoryCharge};
use coordinode_core::graph::types::Value;

use crate::executor::evaluated::Evaluated;
use crate::executor::runner::{ExecutionContext, ExecutionError};
use crate::executor::text_functions::Measured;
use crate::planner::logical::YieldColumn;

/// What a procedure touches, which decides where it may run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcedureMode {
    /// Reads graph data only.
    Read,
    /// Reads and writes graph data.
    Write,
    /// Changes the schema (indexes, constraints).
    Schema,
    /// Reads or changes server state rather than graph data.
    Dbms,
}

impl ProcedureMode {
    /// The mode's name as listings show it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "READ",
            Self::Write => "WRITE",
            Self::Schema => "SCHEMA",
            Self::Dbms => "DBMS",
        }
    }

    /// Whether a call in this mode changes the database, so a statement
    /// containing it is a write.
    pub fn writes(self) -> bool {
        matches!(self, Self::Write | Self::Schema)
    }
}

impl fmt::Display for ProcedureMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The declared type of a procedure input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueType {
    /// Any value.
    Any,
    /// `true` / `false`.
    Boolean,
    /// A 64-bit integer.
    Integer,
    /// A 64-bit float; an integer argument is widened.
    Float,
    /// An integer or a float.
    Number,
    /// A string.
    String,
    /// A map.
    Map,
    /// A list whose elements have the inner type.
    List(Box<ValueType>),
    /// A node, carried as its id.
    Node,
    /// A path.
    Path,
}

impl ValueType {
    /// Convert `value` to this type, or give it back when it does not fit.
    /// NULL fits every type; a procedure decides what a NULL argument means.
    fn coerce(&self, value: Value) -> Result<Value, Value> {
        match (self, value) {
            (_, Value::Null) => Ok(Value::Null),
            (Self::Any, v) => Ok(v),
            (Self::Boolean, v @ Value::Bool(_)) => Ok(v),
            (Self::Integer | Self::Node, v @ Value::Int(_)) => Ok(v),
            (Self::Float, Value::Int(n)) => Ok(Value::Float(n as f64)),
            (Self::Float, v @ Value::Float(_)) => Ok(v),
            (Self::Number, v @ (Value::Int(_) | Value::Float(_))) => Ok(v),
            (Self::String, v @ Value::String(_)) => Ok(v),
            (Self::Map, v @ Value::Map(_)) => Ok(v),
            (Self::Path, v @ Value::Path(_)) => Ok(v),
            // In the list's own slots: converting an element allocates nothing.
            (Self::List(inner), Value::Array(mut items)) => {
                for item in &mut items {
                    match inner.coerce(core::mem::replace(item, Value::Null)) {
                        Ok(v) => *item = v,
                        Err(bad) => {
                            // Hand the list back whole, so the caller can
                            // name what it was given.
                            *item = bad;
                            return Err(Value::Array(items));
                        }
                    }
                }
                Ok(Value::Array(items))
            }
            (_, v) => Err(v),
        }
    }
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Any => f.write_str("ANY"),
            Self::Boolean => f.write_str("BOOLEAN"),
            Self::Integer => f.write_str("INTEGER"),
            Self::Float => f.write_str("FLOAT"),
            Self::Number => f.write_str("NUMBER"),
            Self::String => f.write_str("STRING"),
            Self::Map => f.write_str("MAP"),
            Self::List(inner) => write!(f, "LIST<{inner}>"),
            Self::Node => f.write_str("NODE"),
            Self::Path => f.write_str("PATH"),
        }
    }
}

/// One input or output of a procedure.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldSignature {
    /// The field's name: the argument name, or the output column.
    pub name: String,
    /// Its declared type.
    pub ty: ValueType,
    /// For an input, the value a call that omits it gets; `None` makes the
    /// input required. Unused on outputs.
    pub default: Option<Value>,
}

impl FieldSignature {
    /// A required input, or an output.
    pub fn new(name: impl Into<String>, ty: ValueType) -> Self {
        Self {
            name: name.into(),
            ty,
            default: None,
        }
    }

    /// An input a call may omit, taking `default`.
    pub fn with_default(mut self, default: Value) -> Self {
        self.default = Some(default);
        self
    }
}

impl fmt::Display for FieldSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.default {
            Some(default) => write!(f, "{} = {} :: {}", self.name, Literal(default), self.ty),
            None => write!(f, "{} :: {}", self.name, self.ty),
        }
    }
}

/// A default rendered as a Cypher literal.
struct Literal<'a>(&'a Value);

impl fmt::Display for Literal<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Value::Null => f.write_str("null"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(n) => write!(f, "{n}"),
            Value::Float(x) => write!(f, "{x}"),
            Value::String(s) => write!(f, "'{s}'"),
            Value::Array(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}", Literal(item))?;
                }
                f.write_str("]")
            }
            Value::Map(entries) => {
                f.write_str("{")?;
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}: {}", Literal(v))?;
                }
                f.write_str("}")
            }
            other => write!(f, "{other:?}"),
        }
    }
}

/// A procedure's name, mode, description, inputs and outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcedureSignature {
    /// The dotted name `CALL` uses.
    pub name: String,
    /// What the procedure touches.
    pub mode: ProcedureMode,
    /// What it does, as listings show it.
    pub description: String,
    /// Inputs, in argument order.
    pub inputs: Vec<FieldSignature>,
    /// Output columns, in the order each returned row holds them.
    pub outputs: Vec<FieldSignature>,
}

impl ProcedureSignature {
    /// A signature with no inputs and no outputs yet.
    pub fn new(
        name: impl Into<String>,
        mode: ProcedureMode,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            mode,
            description: description.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Append an input.
    pub fn input(mut self, field: FieldSignature) -> Self {
        self.inputs.push(field);
        self
    }

    /// Append an output column.
    pub fn output(mut self, name: impl Into<String>, ty: ValueType) -> Self {
        self.outputs.push(FieldSignature::new(name, ty));
        self
    }

    /// The position of output `column`, if the procedure has it.
    pub fn output_index(&self, column: &str) -> Option<usize> {
        self.outputs.iter().position(|o| o.name == column)
    }
}

/// `name(inputs) :: (outputs)`, or `:: VOID` for a procedure without outputs.
impl fmt::Display for ProcedureSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.name)?;
        for (i, input) in self.inputs.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{input}")?;
        }
        f.write_str(") :: ")?;
        if self.outputs.is_empty() {
            return f.write_str("VOID");
        }
        f.write_str("(")?;
        for (i, output) in self.outputs.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{output}")?;
        }
        f.write_str(")")
    }
}

/// A procedure `CALL` can run.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a procedure",
    label = "does not implement `Procedure`",
    note = "implement `Procedure` with a `ProcedureSignature` and add it with `ProcedureRegistry::register`"
)]
pub trait Procedure: Send + Sync {
    /// The signature calls are checked against and listings show.
    fn signature(&self) -> &ProcedureSignature;

    /// Run the procedure. `args` match the signature's inputs one for one,
    /// defaults filled in and values coerced to the declared types. Each
    /// returned row holds one value per output, in output order.
    ///
    /// The procedure runs within `ctx.budget`: it counts the work that grows
    /// with its data and reserves what it holds before allocating it, so a
    /// deadline, a cancellation or the memory limit stops it.
    ///
    /// The rows it returns it leaves paid for: before allocating them it
    /// charges the budget with [`rows_bytes`], what their values allocate
    /// ([`Value::held_bytes`] past the value itself) included, and keeps that charge
    /// with [`ExecutionContext::hold`] or [`MemoryCharge::keep_until_query_ends`].
    /// The caller takes the charge over with the rows and returns whatever
    /// else the call kept. Rows the call did not pay for refuse the statement
    /// with [`ExecutionError::ChargeTransfer`].
    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError>;
}

/// What a list of `rows` returned rows takes, allocated for exactly that many:
/// each row holds `width` values, and its values allocate `beside` bytes
/// themselves. `None` when that is more than a `u64` counts: no memory holds
/// it, and a procedure whose arguments ask for it refuses them before it
/// allocates anything.
pub fn rows_bytes(rows: usize, width: usize, beside: u64) -> Option<u64> {
    let slots = (width as u64).checked_mul(core::mem::size_of::<Value>() as u64)?;
    let row = slots
        .checked_add(core::mem::size_of::<Vec<Value>>() as u64)?
        .checked_add(beside)?;
    (rows as u64).checked_mul(row)
}

/// [`rows_bytes`] of rows that each show one thing already in memory, before
/// what their values allocate: a signature's width times a count memory holds
/// fits in a `u64`.
pub(crate) fn listed_rows_bytes(rows: usize, width: usize) -> u64 {
    let row = core::mem::size_of::<Vec<Value>>() + width * core::mem::size_of::<Value>();
    rows as u64 * row as u64
}

/// What the slots of one row of `width` values take, for a list that is
/// charged as it grows.
pub(crate) fn slots_bytes(width: usize) -> u64 {
    (width * core::mem::size_of::<Value>()) as u64
}

/// What `value` allocates beyond its own slot: what moves with it when the
/// slot stays behind.
pub(crate) fn beyond_slot(value: &Value) -> u64 {
    value.held_bytes() - core::mem::size_of::<Value>() as u64
}

/// What a returned row allocates: its slots, the unused ones included, and
/// what its values do.
pub(crate) fn row_bytes(row: &Vec<Value>) -> u64 {
    (row.capacity() * core::mem::size_of::<Value>()) as u64
        + row.iter().map(beyond_slot).sum::<u64>()
}

/// A copy of `text`, charged to `paid` before it is made.
pub(crate) fn text_value(text: &str, paid: &mut MemoryCharge<'_>) -> Result<Value, BudgetStop> {
    paid.grow(text.len() as u64)?;
    Ok(Value::String(text.to_owned()))
}

/// [`shown_text`] as a value.
pub(crate) fn shown_value(
    shown: impl fmt::Display,
    paid: &mut MemoryCharge<'_>,
) -> Result<Value, ExecutionError> {
    shown_text(shown, paid).map(Value::String)
}

/// `shown` as text, measured first, so that exactly what it takes is charged
/// to `paid` before it is allocated.
pub(crate) fn shown_text(
    shown: impl fmt::Display,
    paid: &mut MemoryCharge<'_>,
) -> Result<String, ExecutionError> {
    use core::fmt::Write as _;

    let unwritable =
        |_: fmt::Error| ExecutionError::Unsupported("a value refuses to be shown as text".into());

    let mut length = Measured::default();
    write!(length, "{shown}").map_err(unwritable)?;
    paid.grow(length.0 as u64)?;
    let mut text = String::with_capacity(length.0);
    write!(text, "{shown}").map_err(unwritable)?;
    Ok(text)
}

/// A refused procedure call or registration. The call ran nothing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProcedureError {
    /// No procedure has the name.
    #[error("there is no procedure named `{procedure}`")]
    Unknown {
        /// The name the call used.
        procedure: String,
    },

    /// More arguments than the procedure declares.
    #[error("procedure `{procedure}` takes at most {declared} arguments, {given} given")]
    TooManyArguments {
        /// The procedure.
        procedure: String,
        /// How many inputs it declares.
        declared: usize,
        /// How many the call passed.
        given: usize,
    },

    /// A required argument the call left out.
    #[error("procedure `{procedure}` requires argument `{argument}`")]
    MissingArgument {
        /// The procedure.
        procedure: String,
        /// The missing input.
        argument: String,
    },

    /// An argument whose value does not fit the declared type.
    #[error("argument `{argument}` of procedure `{procedure}` must be {expected}, got {found}")]
    ArgumentType {
        /// The procedure.
        procedure: String,
        /// The input.
        argument: String,
        /// Its declared type.
        expected: String,
        /// The type the call passed.
        found: String,
    },

    /// An argument of the right type whose value the procedure cannot use.
    #[error("argument `{argument}` of procedure `{procedure}`: {reason}")]
    InvalidArgument {
        /// The procedure.
        procedure: String,
        /// The input.
        argument: String,
        /// Why the value is refused.
        reason: String,
    },

    /// A YIELD of a column the procedure does not produce.
    #[error("procedure `{procedure}` has no output `{column}`")]
    UnknownOutput {
        /// The procedure.
        procedure: String,
        /// The column the call yielded.
        column: String,
    },

    /// A CALL inside a larger query that names none of the procedure's
    /// outputs: the clauses around it could not tell what it binds.
    #[error("a CALL of `{procedure}` inside a query must YIELD the outputs it uses")]
    YieldRequired {
        /// The procedure.
        procedure: String,
    },

    /// A procedure returned a row of the wrong width.
    #[error(
        "procedure `{procedure}` returned {found} values in a row, its signature declares {declared}"
    )]
    OutputShape {
        /// The procedure.
        procedure: String,
        /// Its declared output count.
        declared: usize,
        /// The width of the returned row.
        found: usize,
    },

    /// A second procedure registered under a name already taken.
    #[error("a procedure named `{procedure}` is already registered")]
    DuplicateName {
        /// The name.
        procedure: String,
    },
}

/// The procedures a database answers `CALL` with, by name.
#[derive(Clone)]
pub struct ProcedureRegistry {
    procedures: BTreeMap<String, Arc<dyn Procedure>>,
}

impl ProcedureRegistry {
    /// A registry holding no procedures.
    pub fn empty() -> Self {
        Self {
            procedures: BTreeMap::new(),
        }
    }

    /// The CE catalog: the procedure listings and the query advisor.
    pub fn with_builtins() -> Self {
        // Built-in names are distinct; this module's tests hold that.
        let procedures = builtin::procedures()
            .into_iter()
            .map(|p| (p.signature().name.clone(), p))
            .collect();
        Self { procedures }
    }

    /// Add `procedure` under its signature's name. Refused when the name is
    /// taken, so a registration never silently replaces another procedure.
    pub fn register(&mut self, procedure: Arc<dyn Procedure>) -> Result<(), ProcedureError> {
        let name = procedure.signature().name.clone();
        if self.procedures.contains_key(&name) {
            return Err(ProcedureError::DuplicateName { procedure: name });
        }
        self.procedures.insert(name, procedure);
        Ok(())
    }

    /// The procedure named `name`.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Procedure>> {
        self.procedures.get(name)
    }

    /// Every procedure, in name order.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn Procedure>> {
        self.procedures.values()
    }

    /// Whether calling `name` changes the database. An unknown name is not a
    /// write: the call is refused before it could change anything.
    pub fn writes(&self, name: &str) -> bool {
        self.get(name).is_some_and(|p| p.signature().mode.writes())
    }
}

impl Default for ProcedureRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl fmt::Debug for ProcedureRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.procedures.keys()).finish()
    }
}

/// Match a call's `given` arguments to the signature: refuse surplus and
/// missing ones, fill defaults, and coerce each to its declared type. The one
/// at a place comes from `argument`, asked in order; the list and everything
/// its values allocate are charged to `paid` before they are made.
pub(crate) fn bind_arguments<'v, 'b>(
    signature: &'v ProcedureSignature,
    given: usize,
    mut argument: impl FnMut(usize) -> Result<Evaluated<'v, 'b>, ExecutionError>,
    paid: &mut MemoryCharge<'b>,
) -> Result<Vec<Value>, ExecutionError> {
    if given > signature.inputs.len() {
        return Err(ProcedureError::TooManyArguments {
            procedure: signature.name.clone(),
            declared: signature.inputs.len(),
            given,
        }
        .into());
    }
    paid.grow(slots_bytes(signature.inputs.len()))?;
    let mut bound = Vec::with_capacity(signature.inputs.len());
    for (at, input) in signature.inputs.iter().enumerate() {
        let value = match &input.default {
            _ if at < given => argument(at)?,
            Some(default) => Evaluated::Borrowed(default),
            None => {
                return Err(ProcedureError::MissingArgument {
                    procedure: signature.name.clone(),
                    argument: input.name.clone(),
                }
                .into());
            }
        };
        let value = value.into_value(paid)?;
        let value = input
            .ty
            .coerce(value)
            .map_err(|bad| ProcedureError::ArgumentType {
                procedure: signature.name.clone(),
                argument: input.name.clone(),
                expected: input.ty.to_string(),
                found: type_name(&bad).to_string(),
            })?;
        bound.push(value);
    }
    Ok(bound)
}

/// One output column a call binds to a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YieldBinding<'y> {
    /// The column's place in each returned row.
    pub(crate) at: usize,
    /// The variable, as the statement or the signature names it.
    pub(crate) variable: &'y str,
    /// Whether no later binding reads the column, so this one takes its value
    /// instead of a copy.
    pub(crate) takes: bool,
    /// Whether it is a node, and a later clause has to know that.
    pub(crate) tells_node: bool,
    /// Whether a later expression asks for a part of it.
    pub(crate) asked: bool,
    /// Whether a later clause changes it.
    pub(crate) changed: bool,
}

/// Which output columns a call binds, and under which variables. The list is
/// charged to `paid` before it is made; its names stay where they are written.
pub(crate) fn bind_yields<'y>(
    signature: &'y ProcedureSignature,
    yields: Option<&'y [YieldColumn]>,
    standalone: bool,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<YieldBinding<'y>>, ExecutionError> {
    // Lists as long as ones the statement or the signature already holds, so
    // their sizes fit in a u64.
    let room = |count: usize| (count * core::mem::size_of::<YieldBinding<'y>>()) as u64;
    let Some(columns) = yields else {
        if !standalone && !signature.outputs.is_empty() {
            return Err(ProcedureError::YieldRequired {
                procedure: signature.name.clone(),
            }
            .into());
        }
        paid.grow(room(signature.outputs.len()))?;
        let mut bindings = Vec::with_capacity(signature.outputs.len());
        bindings.extend(
            signature
                .outputs
                .iter()
                .enumerate()
                .map(|(at, output)| YieldBinding {
                    at,
                    variable: &output.name,
                    takes: true,
                    tells_node: false,
                    asked: false,
                    changed: false,
                }),
        );
        return Ok(bindings);
    };
    paid.grow(room(columns.len()))?;
    let mut bindings = Vec::with_capacity(columns.len());
    for y in columns {
        let at =
            signature
                .output_index(&y.column)
                .ok_or_else(|| ProcedureError::UnknownOutput {
                    procedure: signature.name.clone(),
                    column: y.column.clone(),
                })?;
        bindings.push(YieldBinding {
            at,
            variable: &y.variable,
            takes: false,
            tells_node: y.told && signature.outputs[at].ty == ValueType::Node,
            asked: y.asked,
            changed: y.changed,
        });
    }
    // Last first, the first binding met of a column is its last one.
    let outputs = signature.outputs.len() as u64;
    paid.grow(outputs)?;
    let mut taken = vec![false; signature.outputs.len()];
    for binding in bindings.iter_mut().rev() {
        binding.takes = !core::mem::replace(&mut taken[binding.at], true);
    }
    drop(taken);
    paid.shrink(outputs);
    Ok(bindings)
}

/// The Cypher type name of a value, for argument errors.
fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NULL",
        Value::Bool(_) => "BOOLEAN",
        Value::Int(_) => "INTEGER",
        Value::Float(_) => "FLOAT",
        Value::String(_) => "STRING",
        Value::Timestamp(_) => "TIMESTAMP",
        Value::Vector(_) | Value::MultiVector(_) => "VECTOR",
        Value::Blob(_) | Value::Binary(_) => "BYTES",
        Value::Array(_) => "LIST",
        Value::Map(_) | Value::Document(_) => "MAP",
        Value::Geo(_) => "POINT",
        Value::Path(_) => "PATH",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
