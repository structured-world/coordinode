//! Scalar value evaluation helpers shared by the neutral expression evaluator.
//!
//! Holds the Value-level operator implementations (`eval_binary_op`,
//! `eval_unary_op`), the scalar-function dispatch over the function catalog
//! (`dispatch_scalar_function`), and the score-requirement analysis used by
//! the Project / Sort executor guards.

use std::borrow::Cow;

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget, TransferRefused};
use coordinode_core::graph::types::{GeoValue, Value};
use coordinode_vector::hnsw::VectorDomainError;

use super::evaluated::{Evaluated, ListBuilder, MapBuilder, Placed, SLOT, Scope, pay, pay_counted};
use super::members::{NOTHING_DECLARED, same_within};
use super::text_functions;
use crate::function::ScalarFn;
use crate::plan::expr::{BinOp, UnOp};

/// Classifies what cached row columns a projection / sort-key expression
/// needs. Used by `LogicalOp::Project` and `LogicalOp::Sort` executor guards
/// to reject plans that reference scoring helpers without the paired upstream
/// filter operator populating their cache columns.
///
/// - `text_score(...)` needs `__text_score__` from `TextFilter`.
/// - `hybrid_score(...)` needs at least one of `__text_score__` / `__vector_score__`
///   from `TextFilter` / `VectorFilter` — the fully-degenerate case where neither
///   is present indicates the user paired it with no `text_match` /
///   `vector_distance` anywhere, and the guards reject such plans.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScoreRequirements {
    pub needs_text_score: bool,
    pub needs_hybrid_score: bool,
    /// `rrf_score(...)` relies on `__rrf_score__` populated by an upstream
    /// `RankFuse` operator. If the builder did not insert one (shouldn't
    /// happen in a correctly-built plan), the Project/Sort guard errors.
    pub needs_rrf_score: bool,
    /// `doc_score(...)` relies on `__doc_score__` populated by an upstream
    /// `DocScore` operator. If the builder did not insert one, the
    /// Project/Sort guard errors.
    pub needs_doc_score: bool,
}

impl ScoreRequirements {
    pub fn any(&self) -> bool {
        self.needs_text_score
            || self.needs_hybrid_score
            || self.needs_rrf_score
            || self.needs_doc_score
    }
}

/// Collects which cached score columns a projection / sort-key expression will
/// read. Used by the Project / Sort executor guards. See [`ScoreRequirements`].
pub fn expr_score_requirements_neutral(expr: &crate::plan::expr::Expr) -> ScoreRequirements {
    let mut out = ScoreRequirements::default();
    collect_score_requirements_neutral(expr, &mut out);
    out
}

fn collect_score_requirements_neutral(expr: &crate::plan::expr::Expr, out: &mut ScoreRequirements) {
    use crate::plan::expr::Expr as PExpr;
    match expr {
        PExpr::Call { name, args, .. } => {
            match name.as_str() {
                "text_score" => out.needs_text_score = true,
                "hybrid_score" => out.needs_hybrid_score = true,
                "rrf_score" => out.needs_rrf_score = true,
                "doc_score" => out.needs_doc_score = true,
                _ => {}
            }
            for a in args {
                collect_score_requirements_neutral(a, out);
            }
        }
        PExpr::Binary { left, right, .. } => {
            collect_score_requirements_neutral(left, out);
            collect_score_requirements_neutral(right, out);
        }
        PExpr::Unary { operand, .. } => collect_score_requirements_neutral(operand, out),
        PExpr::Property { base, .. } => collect_score_requirements_neutral(base, out),
        PExpr::List(items) => {
            for it in items {
                collect_score_requirements_neutral(it, out);
            }
        }
        PExpr::Map(fields) => {
            for (_, v) in fields {
                collect_score_requirements_neutral(v, out);
            }
        }
        PExpr::In { item, list } => {
            collect_score_requirements_neutral(item, out);
            collect_score_requirements_neutral(list, out);
        }
        PExpr::IsNull { operand, .. } => collect_score_requirements_neutral(operand, out),
        PExpr::StringMatch { value, pattern, .. } => {
            collect_score_requirements_neutral(value, out);
            collect_score_requirements_neutral(pattern, out);
        }
        PExpr::Subscript { base, index } => {
            collect_score_requirements_neutral(base, out);
            collect_score_requirements_neutral(index, out);
        }
        PExpr::Case {
            operand,
            branches,
            otherwise,
        } => {
            if let Some(o) = operand.as_deref() {
                collect_score_requirements_neutral(o, out);
            }
            for (c, v) in branches {
                collect_score_requirements_neutral(c, out);
                collect_score_requirements_neutral(v, out);
            }
            if let Some(e) = otherwise.as_deref() {
                collect_score_requirements_neutral(e, out);
            }
        }
        _ => {}
    }
}

/// An expression that cannot produce a value.
///
/// Cypher evaluation is deliberately total almost everywhere: a type mismatch,
/// a missing property or a NULL operand answers NULL rather than failing.
/// Arithmetic and vector scores are the exception, because the alternative to
/// failing is answering a number that is simply wrong, and a caller has no
/// way to tell one from a real result.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EvalError {
    /// A call to a function no evaluator owns.
    ///
    /// Answering NULL made a typo indistinguishable from a property that is
    /// genuinely absent, so `RETURN lenght(x)` looked like an empty column
    /// rather than a mistake. The name is reported back so the caller can see
    /// which one it was.
    #[error("Unknown function '{0}'")]
    UnknownFunction(String),

    /// Division or modulo whose divisor is an integer zero.
    ///
    /// Only an integral zero: a floating-point zero divisor follows IEEE 754
    /// and yields an infinity, which is a value rather than a failure.
    #[error("/ by zero")]
    DivideByZero,

    /// An integer operation whose exact result leaves the `i64` range.
    ///
    /// Clamping at the bound would answer a wrong number and let a total that
    /// silently stopped growing pass for a total.
    #[error("long overflow")]
    LongOverflow,

    /// Vectors a vector function's metric cannot evaluate: of different
    /// widths, empty, non-finite, or zero under cosine. A score of 0, NULL or
    /// NaN would pass for an answer.
    #[error(transparent)]
    VectorDomain(#[from] VectorDomainError),

    /// The statement's budget does not cover what the evaluation makes, or
    /// the statement was stopped.
    #[error(transparent)]
    Budget(#[from] coordinode_core::budget::BudgetStop),

    /// A made value did not come with what pays for it: a defect here, never
    /// something the statement asked for.
    #[error(transparent)]
    ChargeTransfer(#[from] TransferRefused),

    /// A regular expression that reads well and cannot be searched with,
    /// whatever room it is given: not one that matches nothing.
    #[error("Regular expression cannot be run: {0}")]
    PatternNotBuilt(String),

    /// The named function takes a node, and was given something else: a node
    /// id, a map shaped like a node, a relationship. NULL would pass for a
    /// node that was not found.
    #[error("{0}() takes a node")]
    NotANode(&'static str),

    /// The parameter given to the named function as its percentile holds no
    /// number. The median in its place would pass for the one asked for.
    #[error("{0}() takes the percentile as a number")]
    PercentileNotNumeric(String),

    /// The revision of a node whose value no known commit wrote: the
    /// statement's own transaction did, or the store did not keep which.
    /// Another revision in its place would condition a later write on a
    /// value the caller never saw.
    #[error("the node's value has no committed revision that is known")]
    RevisionUnavailable,

    /// `encrypted_match` given something an encrypted index is not of.
    #[error("encrypted_match() takes a property of a node and a token")]
    EncryptedMatchShape,

    /// A search token that is none. What was given is not repeated: it may be
    /// a token cut short.
    #[error("encrypted_match() takes a token of 32 bytes, binary or as 64 hexadecimal digits")]
    EncryptedMatchToken,

    /// `encrypted_match` evaluated without storage, so without an index to
    /// ask: no answer would be checked.
    #[error("encrypted_match() cannot be answered here")]
    EncryptedMatchUnanswered,
}

/// `None` from a `checked_*` integer operation means the exact result does not
/// fit, which is the overflow this reports rather than clamps.
fn checked(result: Option<i64>) -> Result<i64, EvalError> {
    result.ok_or(EvalError::LongOverflow)
}

/// A time argument as a raw epoch integer, accepting either representation.
///
/// Converts nothing: the caller's scale is the compared scale. Valid-time
/// values are epoch microseconds throughout (the unit `Value::Timestamp` is
/// declared in and the one `now()` returns), so a millisecond value from
/// `timestamp()` will not compare against them.
fn epoch_time(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(t)) | Some(Value::Timestamp(t)) => Some(*t),
        _ => None,
    }
}

/// The validity interval of the temporal edge bound to `var`, as
/// `(valid_from, valid_to)` where an open end is `None`.
///
/// `None` for the pair means the row does not carry a usable interval, which
/// the temporal predicates read as "does not match" rather than as a failure:
/// a row without the metadata is simply not a temporal edge.
fn temporal_bounds(var: Option<&str>, scope: Scope<'_>) -> Option<(i64, Option<i64>)> {
    let var = var?;
    let valid_from = epoch_time(scope.column(var, "valid_from"))?;
    let valid_to = match scope.column(var, "valid_to") {
        Some(Value::Int(v)) | Some(Value::Timestamp(v)) => Some(*v),
        Some(Value::Null) | None => None,
        // Present but not a time: the interval cannot be read, so no match.
        _ => return None,
    };
    Some((valid_from, valid_to))
}

/// Whether a divisor makes division fail rather than produce a value.
///
/// The test is on the divisor's type, not the dividend's: `1.0 / 0` fails
/// while `1 / 0.0` is an infinity, which is what the reference implementation
/// does and what a client switching over expects.
fn divisor_is_integer_zero(right: &Value) -> bool {
    matches!(right, Value::Int(0))
}

/// Evaluate a binary operation whose answer allocates nothing: every one but
/// `+` of strings and lists, which `eval_neutral::binary` makes. What
/// comparing two documents takes is charged to `budget` until it is over.
///
/// Returns `Err` only for arithmetic that has no answer and a refusal of the
/// budget; every other combination the operator does not handle yields NULL,
/// per Cypher.
pub(crate) fn eval_binary_op(
    left: &Value,
    op: BinOp,
    right: &Value,
    budget: &QueryBudget,
) -> Result<Value, EvalError> {
    let same = || same_within(left, right, NOTHING_DECLARED, budget);
    let value = match op {
        // Arithmetic
        BinOp::Add => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_add(*b))?),
            (Value::Float(a), Value::Float(b)) => Value::Float(a + b),
            (Value::Int(a), Value::Float(b)) => Value::Float(*a as f64 + b),
            (Value::Float(a), Value::Int(b)) => Value::Float(a + *b as f64),
            _ => Value::Null,
        },
        BinOp::Sub => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_sub(*b))?),
            (Value::Float(a), Value::Float(b)) => Value::Float(a - b),
            (Value::Int(a), Value::Float(b)) => Value::Float(*a as f64 - b),
            (Value::Float(a), Value::Int(b)) => Value::Float(a - *b as f64),
            _ => Value::Null,
        },
        BinOp::Mul => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_mul(*b))?),
            (Value::Float(a), Value::Float(b)) => Value::Float(a * b),
            (Value::Int(a), Value::Float(b)) => Value::Float(*a as f64 * b),
            (Value::Float(a), Value::Int(b)) => Value::Float(a * *b as f64),
            _ => Value::Null,
        },
        // An integer zero divisor fails; a floating-point one is IEEE 754 and
        // gives an infinity. `checked_div` also refuses `i64::MIN / -1`, whose
        // exact result does not fit, and that is an overflow rather than a
        // division by zero.
        BinOp::Div if divisor_is_integer_zero(right) => return Err(EvalError::DivideByZero),
        BinOp::Div => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_div(*b))?),
            (Value::Float(a), Value::Float(b)) => Value::Float(a / b),
            (Value::Int(a), Value::Float(b)) => Value::Float(*a as f64 / b),
            (Value::Float(a), Value::Int(b)) => Value::Float(a / *b as f64),
            _ => Value::Null,
        },
        BinOp::Modulo if divisor_is_integer_zero(right) => return Err(EvalError::DivideByZero),
        BinOp::Modulo => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_rem(*b))?),
            _ => Value::Null,
        },

        // Comparison — Cypher three-valued logic: any comparison involving
        // NULL yields NULL (which WHERE treats as "row filtered out"). This
        // is mandatory per the openCypher spec — `n.prop = NULL` MUST NEVER
        // match, even when `n.prop` itself is NULL. Use `IS NULL` to test
        // for absent values.
        BinOp::Eq => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => Value::Bool(same()?),
        },
        BinOp::Neq => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => Value::Bool(!same()?),
        },
        BinOp::Lt => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => Value::Bool(compare_values(left, right) == Some(std::cmp::Ordering::Less)),
        },
        BinOp::Lte => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => {
                let cmp = compare_values(left, right);
                Value::Bool(matches!(
                    cmp,
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ))
            }
        },
        BinOp::Gt => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => Value::Bool(compare_values(left, right) == Some(std::cmp::Ordering::Greater)),
        },
        BinOp::Gte => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => {
                let cmp = compare_values(left, right);
                Value::Bool(matches!(
                    cmp,
                    Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                ))
            }
        },

        // Logical, three-valued (openCypher 9, 2.7): a false operand decides
        // AND and a true one decides OR whatever the other is; an undecided
        // pair with NULL is NULL.
        BinOp::And => match (left, right) {
            (Value::Bool(false), Value::Bool(_) | Value::Null)
            | (Value::Bool(_) | Value::Null, Value::Bool(false)) => Value::Bool(false),
            (Value::Bool(true), Value::Bool(true)) => Value::Bool(true),
            _ => Value::Null,
        },
        BinOp::Or => match (left, right) {
            (Value::Bool(true), Value::Bool(_) | Value::Null)
            | (Value::Bool(_) | Value::Null, Value::Bool(true)) => Value::Bool(true),
            (Value::Bool(false), Value::Bool(false)) => Value::Bool(false),
            _ => Value::Null,
        },
        BinOp::Xor => match (left, right) {
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(*a ^ *b),
            _ => Value::Null,
        },
    };
    Ok(value)
}

/// Convert an rmpv::Value to a CoordiNode Value.
///
/// Used for dot-notation property access on Document values.
/// Map/Array results stay as Document to allow continued path traversal.
/// Scalar results are converted to the corresponding Value variant.
pub(crate) fn rmpv_to_value(v: &rmpv::Value) -> Value {
    match v {
        rmpv::Value::Nil => Value::Null,
        rmpv::Value::Boolean(b) => Value::Bool(*b),
        rmpv::Value::Integer(i) => {
            if let Some(n) = i.as_i64() {
                Value::Int(n)
            } else if i.as_u64().is_some() {
                // u64 that doesn't fit i64 — store as Document to preserve
                Value::Document(v.clone())
            } else {
                Value::Null
            }
        }
        rmpv::Value::F32(f) => Value::Float(f64::from(*f)),
        rmpv::Value::F64(f) => Value::Float(*f),
        rmpv::Value::String(s) => match s.as_str() {
            Some(s) => Value::String(s.to_owned()),
            // Bytes that are no text: kept as they are, not read as an empty one.
            None => Value::Document(v.clone()),
        },
        // Compound types stay as Document for continued traversal
        rmpv::Value::Map(_) | rmpv::Value::Array(_) => Value::Document(v.clone()),
        rmpv::Value::Binary(b) => Value::Binary(b.clone()),
        rmpv::Value::Ext(_, _) => Value::Document(v.clone()),
    }
}

/// [`rmpv_to_value`] of a value nothing else holds, which moves.
pub(crate) fn rmpv_into_value(v: rmpv::Value) -> Value {
    match v {
        rmpv::Value::String(s) if s.is_str() => {
            let mut text = s.into_str().unwrap_or_default();
            // A document counts the bytes of a text, not its room to spare.
            text.shrink_to_fit();
            Value::String(text)
        }
        rmpv::Value::Binary(b) => Value::Binary(b),
        kept @ (rmpv::Value::String(_)
        | rmpv::Value::Map(_)
        | rmpv::Value::Array(_)
        | rmpv::Value::Ext(_, _)) => Value::Document(kept),
        plain => rmpv_to_value(&plain),
    }
}

/// Compare two values for ordering.
fn compare_values(left: &Value, right: &Value) -> Option<std::cmp::Ordering> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
        (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
        (Value::Int(a), Value::Float(b)) => (*a as f64).partial_cmp(b),
        (Value::Float(a), Value::Int(b)) => a.partial_cmp(&(*b as f64)),
        (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
        (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
        (Value::Timestamp(a), Value::Timestamp(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

/// Evaluate a unary operation.
///
/// Returns `Err` only for the negation of the least integer, which has no
/// 64-bit answer; an operand the operator does not handle yields NULL.
pub(crate) fn eval_unary_op(op: UnOp, val: &Value) -> Result<Value, EvalError> {
    let value = match op {
        UnOp::Not => match val {
            Value::Bool(b) => Value::Bool(!b),
            _ => Value::Null,
        },
        UnOp::Neg => match val {
            Value::Int(n) => Value::Int(checked(n.checked_neg())?),
            Value::Float(f) => Value::Float(-f),
            _ => Value::Null,
        },
    };
    Ok(value)
}

/// How many components `value` has as a vector: a vector, or a list of
/// numbers. `None` for anything else.
fn vector_width(value: &Value) -> Option<usize> {
    match value {
        Value::Vector(components) => Some(components.len()),
        Value::Array(items) => items
            .iter()
            .all(|item| matches!(item, Value::Float(_) | Value::Int(_)))
            .then_some(items.len()),
        _ => None,
    }
}

/// The components of `value`, which [`vector_width`] found to have some.
fn components(value: &Value) -> Vec<f32> {
    match value {
        Value::Vector(components) => components.clone(),
        Value::Array(items) => {
            let mut components = Vec::with_capacity(items.len());
            components.extend(items.iter().filter_map(|item| match item {
                Value::Float(f) => Some(*f as f32),
                Value::Int(i) => Some(*i as f32),
                _ => None,
            }));
            components
        }
        _ => Vec::new(),
    }
}

const COMPONENT: u64 = core::mem::size_of::<f32>() as u64;

/// `value` as a vector: read where it lies, or made of a list of numbers,
/// charged to `paid` before.
pub(crate) fn as_vector<'a>(
    value: Option<&'a Value>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Option<Cow<'a, [f32]>>, BudgetStop> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Value::Vector(components) = value {
        return Ok(Some(Cow::Borrowed(components)));
    }
    let Some(width) = vector_width(value) else {
        return Ok(None);
    };
    pay(paid, width as u64 * COMPONENT)?;
    Ok(Some(Cow::Owned(components(value))))
}

/// `value` as the matrix of a late-interaction score: read where it lies, or
/// made of a list of vectors, charged to `paid` before. `None` when a row is
/// not a vector; the shape is the scorer's to judge.
pub(crate) fn as_multi_vector<'a>(
    value: Option<&'a Value>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Option<Cow<'a, [Vec<f32>]>>, BudgetStop> {
    let items = match value {
        Some(Value::MultiVector(rows)) => return Ok(Some(Cow::Borrowed(rows))),
        Some(Value::Array(items)) => items,
        _ => return Ok(None),
    };
    let Some(width) = items.iter().map(vector_width).sum::<Option<usize>>() else {
        return Ok(None);
    };
    let row = core::mem::size_of::<Vec<f32>>() as u64;
    pay(paid, items.len() as u64 * row + width as u64 * COMPONENT)?;
    let mut rows = Vec::with_capacity(items.len());
    rows.extend(items.iter().map(components));
    Ok(Some(Cow::Owned(rows)))
}

/// The evaluated arguments of a function: few enough to need no allocation.
pub(crate) type Arguments<'v, 'b> = smallvec::SmallVec<[Evaluated<'v, 'b>; 4]>;

/// The arguments of a function as the values they are, wherever each lies.
#[derive(Clone, Copy)]
struct Args<'a>(&'a [Evaluated<'a, 'a>]);

impl<'a> Args<'a> {
    fn first(self) -> Option<&'a Value> {
        self.get(0)
    }

    fn get(self, at: usize) -> Option<&'a Value> {
        self.0.get(at).map(Evaluated::as_value)
    }
}

/// Dispatch a scalar function on already-evaluated argument values.
///
/// `first_arg_var` is the bare-variable name of the first argument when it is a
/// variable reference (entity-introspection functions like `type` / `labels` /
/// `startNode` / `properties` resolve it against `scope`). An answer that is
/// an argument, or stands in the row, is handed on; one the function makes is
/// charged to `budget` before it is made.
///
/// `function` is what the function catalog, the same table `dbms.functions()`
/// lists, resolves `name` to: a name is either listed and evaluated here or
/// refused as unknown.
pub(crate) fn dispatch_scalar_function<'v, 'b>(
    (name, function): (&str, Option<ScalarFn>),
    evaluated: Arguments<'v, 'b>,
    first_arg_var: Option<&str>,
    scope: Scope<'v>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let function = function.ok_or_else(|| EvalError::UnknownFunction(name.to_string()))?;
    eval_scalar_function(function, evaluated, first_arg_var, scope, budget)
}

/// Whether the function `name` reads columns of the entity its first argument
/// names, not the argument's value alone.
pub(crate) fn reads_columns(name: &str) -> bool {
    matches!(
        ScalarFn::resolve(name),
        Some(
            ScalarFn::Type
                | ScalarFn::Labels
                | ScalarFn::StartNode
                | ScalarFn::EndNode
                | ScalarFn::Properties
                | ScalarFn::Keys
                | ScalarFn::TemporalActiveAt
                | ScalarFn::TemporalOverlaps
        )
    )
}

/// Whether the columns the function `name` reads tell which relationship its
/// argument is, so that an element of a list has them without a read.
pub(crate) fn reads_identity(name: &str) -> bool {
    matches!(
        ScalarFn::resolve(name),
        Some(ScalarFn::Type | ScalarFn::StartNode | ScalarFn::EndNode)
    )
}

/// The columns the function `name` reads that no variable of the query names:
/// the scores an operator below left on the row.
pub(crate) fn score_columns(name: &str) -> &'static [&'static str] {
    match ScalarFn::resolve(name) {
        Some(ScalarFn::TextScore) => &["__text_score__"],
        Some(ScalarFn::HybridScore) => {
            &["__text_score__", "__vector_score__", "__vector_function__"]
        }
        Some(ScalarFn::RrfScore) => &["__rrf_score__"],
        Some(ScalarFn::DocScore) => &["__doc_score__"],
        _ => &[],
    }
}

/// The exact score vector function `function` gives `a` against `b`: binary64
/// over the retained f32 values by one canonical evaluation, so a scalar call,
/// a threshold, an ORDER BY and an index rescore give the same bits. `None`
/// for a function that is not a pairwise vector score.
pub(crate) fn vector_score(
    function: ScalarFn,
    a: &[f32],
    b: &[f32],
) -> Option<Result<f64, VectorDomainError>> {
    use coordinode_vector::metrics::exact;
    Some(match function {
        ScalarFn::VectorDistance => exact::l2(a, b),
        ScalarFn::VectorSimilarity => exact::cosine_similarity(a, b),
        ScalarFn::VectorDot => exact::dot(a, b),
        ScalarFn::VectorManhattan => exact::l1(a, b),
        _ => return None,
    })
}

/// A pairwise vector function of the two arguments: NULL when either is not
/// a vector, the exact score otherwise.
fn pairwise_vector_function(
    function: ScalarFn,
    args: Args<'_>,
    budget: &QueryBudget,
) -> Result<Value, EvalError> {
    let mut paid = budget.empty_charge();
    let Some(a) = as_vector(args.first(), &mut paid)? else {
        return Ok(Value::Null);
    };
    let Some(b) = as_vector(args.get(1), &mut paid)? else {
        return Ok(Value::Null);
    };
    match vector_score(function, &a, &b) {
        Some(score) => Ok(Value::Float(score?)),
        None => Ok(Value::Null),
    }
}

/// Evaluate a resolved scalar function. Every catalog function has an arm, so
/// adding one to the catalog without an implementation does not compile. A
/// function whose answer allocates returns it with what pays for it; the
/// others give a value that allocates nothing.
fn eval_scalar_function<'v, 'b>(
    function: ScalarFn,
    evaluated: Arguments<'v, 'b>,
    first_arg_var: Option<&str>,
    scope: Scope<'v>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let args = Args(&evaluated);
    let made = match function {
        ScalarFn::Coalesce => {
            return Ok(evaluated
                .into_iter()
                .find(|v| !v.as_value().is_null())
                .unwrap_or(Evaluated::NULL));
        }
        // toStringOrNull(v): NULL for what does not convert, which is how
        // toString answers here too.
        ScalarFn::ToString | ScalarFn::ToStringOrNull => {
            let value = evaluated.into_iter().next().unwrap_or(Evaluated::NULL);
            return Ok(text_functions::to_string(value, budget)?);
        }
        // One argument is read where it stands before it comes here: these are
        // reached with another number of them.
        ScalarFn::Size => return ReadInPlace::Size.of_first(evaluated, budget),
        ScalarFn::IsEmpty => return ReadInPlace::IsEmpty.of_first(evaluated, budget),
        ScalarFn::ValueType => return ReadInPlace::ValueType.of_first(evaluated, budget),
        ScalarFn::Head => return ReadInPlace::Head.of_first(evaluated, budget),
        ScalarFn::Last => return ReadInPlace::Last.of_first(evaluated, budget),
        ScalarFn::Tail => return ReadInPlace::Tail.of_first(evaluated, budget),
        ScalarFn::ToStringList => return ReadInPlace::ToStringList.of_first(evaluated, budget),
        ScalarFn::ToIntegerList => return ReadInPlace::ToIntegerList.of_first(evaluated, budget),
        ScalarFn::ToFloatList => return ReadInPlace::ToFloatList.of_first(evaluated, budget),
        ScalarFn::ToBooleanList => return ReadInPlace::ToBooleanList.of_first(evaluated, budget),
        ScalarFn::Length => path_length(args.first()),
        ScalarFn::Nodes => return path_nodes(args.first(), budget),
        ScalarFn::Relationships => return path_relationships(args.first(), budget),
        // type(r) → relationship type string.
        ScalarFn::Type => return Ok(relationship_part(first_arg_var, "__type__", scope)),
        // elementId(n) → 13-character Crockford base32 string derived
        // bijectively from the node's u64 NodeId; NULL for an edge, which is
        // addressed by its `(src, tgt)` pair and not by a single id.
        ScalarFn::ElementId => {
            let Some(raw) = bound_node_id(first_arg_var, scope) else {
                return Ok(Evaluated::NULL);
            };
            let node_id = coordinode_core::graph::node::NodeId::from_raw(raw as u64);
            return Ok(Evaluated::made_within(SHORT_TEXT, budget, || {
                Value::String(node_id.to_element_id())
            })?);
        }
        // id(n) → raw NodeId u64 (deprecated; prefer elementId).
        // Kept for Neo4j v4 driver compatibility.
        ScalarFn::Id => bound_node_id(first_arg_var, scope).map_or(Value::Null, Value::Int),
        ScalarFn::RecordVersion => {
            return super::revisions::record_version(first_arg_var, args.first(), scope, budget);
        }
        ScalarFn::Labels => return labels(first_arg_var, scope, budget),
        // startNode(r) / endNode(r) → the relationship's source / target node
        // id, matching how `id()` surfaces nodes as integers in this model.
        ScalarFn::StartNode => return Ok(relationship_part(first_arg_var, "__src__", scope)),
        ScalarFn::EndNode => return Ok(relationship_part(first_arg_var, "__tgt__", scope)),
        ScalarFn::Properties => return properties(first_arg_var, scope, budget),
        ScalarFn::Keys => return Ok(keys(first_arg_var, args.first(), scope, budget)?),
        // nullIf(v1, v2) → NULL if `v1 == v2`, otherwise `v1`.
        ScalarFn::NullIf => {
            return Ok(match (args.first(), args.get(1)) {
                (Some(a), Some(b)) if a == b => Evaluated::NULL,
                _ => evaluated.into_iter().next().unwrap_or(Evaluated::NULL),
            });
        }
        // timestamp() → milliseconds since the Unix epoch as an integer, where
        // now() gives microseconds as a Timestamp value.
        ScalarFn::Timestamp => Value::Int(since_epoch().as_millis() as i64),
        ScalarFn::Now => Value::Timestamp(since_epoch().as_micros() as i64),
        // randomUUID() → a random version-4 UUID string.
        ScalarFn::RandomUuid => {
            return Ok(Evaluated::made_within(SHORT_TEXT, budget, || {
                Value::String(random_uuid_v4())
            })?);
        }
        ScalarFn::TemporalActiveAt => Value::Bool(temporal_active_at(first_arg_var, args, scope)),
        ScalarFn::TemporalOverlaps => Value::Bool(temporal_overlaps(first_arg_var, args, scope)),
        // vector_distance (L2), vector_similarity (cosine), vector_dot,
        // vector_manhattan (L1): NULL for an argument that is not a vector, a
        // domain error for vectors the metric cannot evaluate (different
        // widths, empty, non-finite, zero under cosine).
        ScalarFn::VectorDistance
        | ScalarFn::VectorSimilarity
        | ScalarFn::VectorDot
        | ScalarFn::VectorManhattan => pairwise_vector_function(function, args, budget)?,
        ScalarFn::MaxsimScore => maxsim_score(args, budget)?,
        // text_score(field, query) → retrieves pre-computed BM25 score from __text_score__ column.
        // The score is stored by TextFilter executor during WHERE evaluation.
        ScalarFn::TextScore => {
            // Score was pre-stored in the row by execute_text_filter
            match scope.row_column("__text_score__") {
                Some(score) => return Ok(Evaluated::Borrowed(score)),
                None => Value::Float(0.0),
            }
        }
        ScalarFn::HybridScore => hybrid_score(args.get(2), scope),
        // rrf_score([methods…], query) → Reciprocal Rank Fusion score computed
        // by the `RankFuse` planner operator and cached on the row under the
        // `__rrf_score__` column. When invoked here the value is a pure lookup —
        // the builder rewrote this FunctionCall to a Variable("__rrf_score__")
        // reference for well-formed plans, so this branch only runs as a
        // defensive fallback (guarded by Project/Sort checks).
        ScalarFn::RrfScore => return Ok(Evaluated::read(scope.row_column("__rrf_score__"))),
        // doc_score(doc, query [, α, β, γ]) → document-level aggregate cached
        // on the row by `DocScore`. Defensive lookup — well-formed plans get
        // the call rewritten to `Variable("__doc_score__")` before eval.
        ScalarFn::DocScore => return Ok(Evaluated::read(scope.row_column("__doc_score__"))),
        // text_match(field, query) is answered by an index search below; the
        // plan leaves the call the column its answer is in. Nothing answers
        // it where there is no plan.
        ScalarFn::TextMatch => {
            let mut given = evaluated.into_iter();
            return match (given.next(), given.next()) {
                (Some(answer), None) => Ok(answer),
                _ => Err(EvalError::UnknownFunction("text_match".to_owned())),
            };
        }
        // encrypted_match(field, token) asks an index about the node, not its
        // values alone: answered before its arguments come here.
        ScalarFn::EncryptedMatch => return Err(EvalError::EncryptedMatchUnanswered),
        // Spatial functions
        ScalarFn::Point => point(args.first()),
        ScalarFn::PointDistance => point_distance(args),
        ScalarFn::Range => return Ok(range(args, budget)?),
        // String functions. Any string function applied to NULL returns NULL.
        // Length and index arithmetic counts Unicode scalar values, not bytes,
        // so multi-byte input never splits inside a codepoint.
        ScalarFn::ToLower => {
            let lower = char::to_lowercase;
            return Ok(text_functions::cased(
                evaluated,
                budget,
                lower,
                str::to_lowercase,
            )?);
        }
        ScalarFn::ToUpper => {
            let upper = char::to_uppercase;
            return Ok(text_functions::cased(
                evaluated,
                budget,
                upper,
                str::to_uppercase,
            )?);
        }
        ScalarFn::Trim => return Ok(text_functions::part(evaluated, budget, str::trim)?),
        ScalarFn::LTrim => return Ok(text_functions::part(evaluated, budget, str::trim_start)?),
        ScalarFn::RTrim => return Ok(text_functions::part(evaluated, budget, str::trim_end)?),
        ScalarFn::Left => return Ok(text_functions::left(evaluated, budget)?),
        ScalarFn::Right => return Ok(text_functions::right(evaluated, budget)?),
        ScalarFn::Substring => return Ok(text_functions::substring(evaluated, budget)?),
        ScalarFn::Replace => return Ok(text_functions::replace(evaluated, budget)?),
        ScalarFn::Reverse => return Ok(text_functions::reverse(evaluated, budget)?),
        // Two arguments split before they come here.
        ScalarFn::Split => {
            let mut given = evaluated.into_iter();
            let [original, delimiters] =
                core::array::from_fn(|_| given.next().unwrap_or(Evaluated::NULL));
            return text_functions::split(original, &Placed::Value(delimiters), budget);
        }
        ScalarFn::CharLength => {
            arg_str(args.first()).map_or(Value::Null, |s| Value::Int(s.chars().count() as i64))
        }
        ScalarFn::Normalize => return Ok(text_functions::normalize(evaluated, budget)?),
        // Math functions. Applied to NULL or a non-numeric value they return
        // NULL. `ceil` / `floor` / `round` / `sqrt` / `exp` / `log` / `log10`
        // return a Float as Neo4j does; `abs` keeps Int vs Float; `sign`
        // returns an Int.
        ScalarFn::Pi => Value::Float(std::f64::consts::PI),
        ScalarFn::E => Value::Float(std::f64::consts::E),
        ScalarFn::Rand => Value::Float(rand::random::<f64>()),
        ScalarFn::Abs => abs(args.first())?,
        ScalarFn::Ceil => float_fn(args, f64::ceil),
        ScalarFn::Floor => float_fn(args, f64::floor),
        // Round half away from zero (Neo4j default), returning a Float.
        ScalarFn::Round => float_fn(args, f64::round),
        ScalarFn::Sign => sign(args.first()),
        ScalarFn::Sqrt => float_fn(args, f64::sqrt),
        ScalarFn::Exp => float_fn(args, f64::exp),
        ScalarFn::Log => float_fn(args, f64::ln),
        ScalarFn::Log10 => float_fn(args, f64::log10),
        ScalarFn::IsNaN => is_nan(args.first()),
        ScalarFn::ToInteger => to_integer(args.first()),
        ScalarFn::ToFloat => to_float(args.first()),
        ScalarFn::ToBoolean => to_boolean(args.first()),
        // Trigonometric functions take and return radians, except the
        // degrees / radians conversions.
        ScalarFn::Sin => float_fn(args, f64::sin),
        ScalarFn::Cos => float_fn(args, f64::cos),
        ScalarFn::Tan => float_fn(args, f64::tan),
        // cot(x) = 1 / tan(x).
        ScalarFn::Cot => float_fn(args, |x| 1.0 / x.tan()),
        ScalarFn::Asin => float_fn(args, f64::asin),
        ScalarFn::Acos => float_fn(args, f64::acos),
        ScalarFn::Atan => float_fn(args, f64::atan),
        // atan2(y, x): two-argument arctangent.
        ScalarFn::Atan2 => match (arg_f64(args.first()), arg_f64(args.get(1))) {
            (Some(y), Some(x)) => Value::Float(y.atan2(x)),
            _ => Value::Null,
        },
        // haversin(x) = (1 - cos x) / 2.
        ScalarFn::Haversin => float_fn(args, |x| (1.0 - x.cos()) / 2.0),
        ScalarFn::Degrees => float_fn(args, f64::to_degrees),
        ScalarFn::Radians => float_fn(args, f64::to_radians),
    };
    Ok(Evaluated::inline(made, budget))
}

/// More than a text of a fixed small length takes while it is formatted: an
/// element id or a UUID.
const SHORT_TEXT: u64 = 128;

/// A list of `count` values that allocate nothing, charged before it is made.
fn plain_list<'v, 'b>(
    count: u128,
    values: impl Iterator<Item = Value>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let mut charge = budget.empty_charge();
    let slots = pay_counted(&mut charge, count * u128::from(SLOT))? / SLOT as usize;
    let mut items = Vec::with_capacity(slots);
    items.extend(values);
    Ok(Evaluated::Owned {
        value: Value::Array(items),
        charge,
    })
}

/// A list of `texts`, walked once to measure and once to copy them.
fn text_list<'v, 'b, 't, I: Iterator<Item = &'t str>>(
    texts: impl Fn() -> I,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let (mut count, mut bytes) = (0usize, 0u64);
    for text in texts() {
        count += 1;
        bytes += SLOT + text.len() as u64;
    }
    let mut charge = budget.empty_charge();
    pay(&mut charge, bytes)?;
    let mut items = Vec::with_capacity(count);
    items.extend(texts().map(|text| Value::String(text.to_owned())));
    Ok(Evaluated::Owned {
        value: Value::Array(items),
        charge,
    })
}

/// The first argument as a string, if it is one.
fn arg_str(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) => Some(s),
        _ => None,
    }
}

/// The argument as an integer, if it is one.
fn arg_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    }
}

/// The argument as a float, widening an integer.
fn arg_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Int(n)) => Some(*n as f64),
        Some(Value::Float(f)) => Some(*f),
        _ => None,
    }
}

/// Apply a float function to the first argument; NULL unless it is numeric.
fn float_fn(args: Args<'_>, f: impl Fn(f64) -> f64) -> Value {
    arg_f64(args.first()).map_or(Value::Null, |x| Value::Float(f(x)))
}

/// Time since the Unix epoch; zero for a clock set before it.
fn since_epoch() -> std::time::Duration {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
}

/// `size(x)`: Unicode characters of a string, elements of a list, whether it
/// is a list of its own or one inside a document.
pub(crate) fn size(v: Option<&Value>) -> Value {
    match v {
        Some(Value::String(s)) => Value::Int(s.chars().count() as i64),
        Some(Value::Array(a)) => Value::Int(a.len() as i64),
        Some(Value::Document(document)) => size_in_document(document),
        _ => Value::Null,
    }
}

/// [`size`] of what stands inside a document, read where it is.
pub(crate) fn size_in_document(document: &rmpv::Value) -> Value {
    match document {
        // Bytes that are no text have no characters to count.
        rmpv::Value::String(s) => s
            .as_str()
            .map_or(Value::Null, |s| Value::Int(s.chars().count() as i64)),
        rmpv::Value::Array(items) => Value::Int(items.len() as i64),
        _ => Value::Null,
    }
}

/// `length(p)`: the number of relationships in a path.
fn path_length(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Path(p)) => Value::Int(p.rels.len() as i64),
        _ => Value::Null,
    }
}

/// `nodes(p)`: the node ids along the path, in order.
fn path_nodes<'v, 'b>(
    v: Option<&Value>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let Some(Value::Path(p)) = v else {
        return Ok(Evaluated::NULL);
    };
    let ids = p.nodes.iter().map(|n| Value::Int(*n as i64));
    Ok(plain_list(p.nodes.len() as u128, ids, budget)?)
}

/// `relationships(p)`: the relationships along the path, in order, each a map
/// of `{type, source, target}`, with `discriminator` beside them for a
/// relationship that has one.
fn path_relationships<'v, 'b>(
    v: Option<&Value>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let Some(Value::Path(p)) = v else {
        return Ok(Evaluated::NULL);
    };
    let id = |raw: u64| Evaluated::inline(Value::Int(raw as i64), budget);
    let mut rels = ListBuilder::with_slots(p.rels.len(), budget)?;
    for r in &p.rels {
        let mut rel = MapBuilder::new(budget);
        rel.put("type", Evaluated::text(&r.edge_type, budget)?)?;
        rel.put("source", id(r.source))?;
        rel.put("target", id(r.target))?;
        if let Some(discriminator) = &r.discriminator {
            rel.put("discriminator", Evaluated::Borrowed(discriminator))?;
        }
        rels.push(rel.finish())?;
    }
    Ok(rels.finish())
}

/// The type or an end of the relationship `var` names: the row's column
/// `<var>.<column>`, or what an element of a path's relationships says of
/// itself. NULL without a variable, and for what is no relationship.
fn relationship_part<'v, 'b>(
    var: Option<&str>,
    column: &str,
    scope: Scope<'v>,
) -> Evaluated<'v, 'b> {
    Evaluated::read(var.and_then(|var| match scope.local_entry(var) {
        Some(local) => local.relationship_part(column),
        None => scope.column(var, column),
    }))
}

/// The raw id of the node bound to `var`. A node pattern binds its variable
/// to the id; a relationship's variable has none.
fn bound_node_id(var: Option<&str>, scope: Scope<'_>) -> Option<i64> {
    arg_int(scope.get(var?))
}

/// `labels(n)`: every label of the node. The executor binds a multi-label
/// node's labels as `n.__labels__` and every node's primary label as
/// `n.__label__`.
fn labels<'v, 'b>(
    var: Option<&str>,
    scope: Scope<'v>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let column = |name| var.and_then(|var| scope.column(var, name));
    if let Some(all @ Value::Array(_)) = column("__labels__") {
        return Ok(Evaluated::Borrowed(all));
    }
    // Empty for a node without a label.
    let primary = arg_str(column("__label__")).filter(|name| !name.is_empty());
    Ok(text_list(|| primary.into_iter(), budget)?)
}

/// The user properties the row binds for `var`, as `<var>.<prop>` columns,
/// without the internal `__…__` ones (label, type, src/tgt). For a variable
/// bound inside the expression, which hides the row's of that name, those of
/// the node or relationship it identifies.
fn bound_properties<'r>(var: &str, scope: Scope<'r>) -> impl Iterator<Item = (&'r str, &'r Value)> {
    let of_element = scope.element_columns(var);
    let of_row = of_element.is_none().then(|| scope.row_columns());
    of_element
        .into_iter()
        .flatten()
        .chain(of_row.into_iter().flatten())
        .filter_map(move |(column, value)| {
            let name = column.strip_prefix(var)?.strip_prefix('.')?;
            Some((name, value))
        })
        .filter(|(name, _)| !name.starts_with("__"))
}

/// `properties(x)`: a map of the entity's user properties; NULL when the
/// argument is not a variable.
fn properties<'v, 'b>(
    var: Option<&str>,
    scope: Scope<'v>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let Some(var) = var else {
        return Ok(Evaluated::NULL);
    };
    let mut map = MapBuilder::new(budget);
    for (name, value) in bound_properties(var, scope) {
        map.put(name, Evaluated::Borrowed(value))?;
    }
    Ok(map.finish())
}

/// `keys(x)`: the property keys of a node or relationship variable, or the
/// keys of a map `v` when the row binds no property for the variable.
fn keys<'v, 'b>(
    var: Option<&str>,
    v: Option<&Value>,
    scope: Scope<'_>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    if let Some(var) = var
        && bound_properties(var, scope).next().is_some()
    {
        return text_list(
            || bound_properties(var, scope).map(|(name, _)| name),
            budget,
        );
    }
    match v {
        Some(Value::Map(m)) => text_list(|| m.keys().map(String::as_str), budget),
        _ => Ok(Evaluated::NULL),
    }
}

/// `temporal_active_at(r, t)`: whether the temporal edge bound to `var` was
/// active at time `t` (epoch microseconds), i.e. `r.valid_from <= t AND
/// (r.valid_to IS NULL OR r.valid_to > t)`.
fn temporal_active_at(var: Option<&str>, args: Args<'_>, scope: Scope<'_>) -> bool {
    match (temporal_bounds(var, scope), epoch_time(args.get(1))) {
        (Some((vf, vt)), Some(t)) => vf <= t && vt.is_none_or(|to| to > t),
        _ => false,
    }
}

/// `temporal_overlaps(r, t_start, t_end)`: whether the validity interval of
/// the temporal edge bound to `var` overlaps `[t_start, t_end)`, i.e.
/// `r.valid_from < t_end AND (r.valid_to IS NULL OR r.valid_to > t_start)`.
fn temporal_overlaps(var: Option<&str>, args: Args<'_>, scope: Scope<'_>) -> bool {
    match (
        temporal_bounds(var, scope),
        epoch_time(args.get(1)),
        epoch_time(args.get(2)),
    ) {
        (Some((vf, vt)), Some(t_start), Some(t_end)) => {
            vf < t_end && vt.is_none_or(|to| to > t_start)
        }
        _ => false,
    }
}

/// `maxsim_score(doc_tokens, query_tokens)`: the MaxSim (ColBERT-style)
/// late-interaction score of two multi-vector matrices (per-token f32 rows),
/// the sum over query tokens of the best dot-product against any doc token.
/// Rows pre-normalised to unit L2 norm give cosine semantics. NULL when
/// either side is not a matrix; a domain error for matrices it cannot score
/// (empty, rows of different widths, non-finite components).
fn maxsim_score(args: Args<'_>, budget: &QueryBudget) -> Result<Value, EvalError> {
    let mut paid = budget.empty_charge();
    let Some(doc) = as_multi_vector(args.first(), &mut paid)? else {
        return Ok(Value::Null);
    };
    let Some(query) = as_multi_vector(args.get(1), &mut paid)? else {
        return Ok(Value::Null);
    };
    Ok(Value::Float(coordinode_vector::metrics::exact::maxsim(
        &doc, &query,
    )?))
}

/// The argument as a float, if it is one; an integer is not.
fn exact_float(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Float(f)) => Some(*f),
        _ => None,
    }
}

/// `hybrid_score(node, query [, weights])`: a blend of the vector and text
/// scores the filters cached on the row,
/// `w_vec * vector_score + w_text * text_score`. `weights` is a map
/// `{vector, text}`, 0.65 and 0.35 unless given. One score alone is the
/// answer itself; neither is NULL, which the Project / Sort guards refuse
/// before evaluation.
fn hybrid_score(weights: Option<&Value>, scope: Scope<'_>) -> Value {
    let weight = |name: &str, default: f64| match weights {
        Some(Value::Map(weights)) => match weights.get(name) {
            Some(Value::Float(weight)) => *weight,
            Some(Value::Int(weight)) => *weight as f64,
            _ => default,
        },
        _ => default,
    };
    let text = exact_float(scope.row_column("__text_score__"));
    match (cached_vector_score(scope), text) {
        (Some(v), Some(t)) => Value::Float(weight("vector", 0.65) * v + weight("text", 0.35) * t),
        (Some(score), None) | (None, Some(score)) => Value::Float(score),
        (None, None) => Value::Null,
    }
}

/// The vector score cached on the row, turned so that a higher one is
/// better: cosine similarity and the unbounded dot product as they are, L2 as
/// `1 - min(raw, 1)`, L1 as `1 / (1 + raw)`.
fn cached_vector_score(scope: Scope<'_>) -> Option<f64> {
    let raw = exact_float(scope.row_column("__vector_score__"))?;
    match arg_str(scope.row_column("__vector_function__"))? {
        "vector_similarity" | "vector_dot" => Some(raw),
        "vector_distance" => Some(1.0 - raw.clamp(0.0, 1.0)),
        "vector_manhattan" => Some(1.0 / (1.0 + raw)),
        _ => None,
    }
}

/// `point({latitude: X, longitude: Y})`: a geographic point; NULL unless both
/// are numbers.
fn point(v: Option<&Value>) -> Value {
    let Some(Value::Map(map)) = v else {
        return Value::Null;
    };
    match (arg_f64(map.get("latitude")), arg_f64(map.get("longitude"))) {
        (Some(lat), Some(lon)) => Value::Geo(GeoValue::Point { lat, lon }),
        _ => Value::Null,
    }
}

/// `point.distance(point1, point2)`: the distance in meters (Haversine).
fn point_distance(args: Args<'_>) -> Value {
    match (args.first(), args.get(1)) {
        (
            Some(Value::Geo(GeoValue::Point {
                lat: lat1,
                lon: lon1,
            })),
            Some(Value::Geo(GeoValue::Point {
                lat: lat2,
                lon: lon2,
            })),
        ) => Value::Float(haversine_distance(*lat1, *lon1, *lat2, *lon2)),
        _ => Value::Null,
    }
}

/// The functions that ask for a part of their argument, for what it is, or
/// for its elements one at a time: no more is copied of an argument that
/// stands inside a document than the answer and one element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadInPlace {
    /// `size(x)` of a list or a text.
    Size,
    /// `isEmpty(x)` of a list, a text or a map.
    IsEmpty,
    /// `valueType(x)`.
    ValueType,
    /// `head(list)`: NULL of an empty one.
    Head,
    /// `last(list)`: NULL of an empty one.
    Last,
    /// `tail(list)`: the empty list of an empty one.
    Tail,
    /// `toStringList(list)`.
    ToStringList,
    /// `toIntegerList(list)`.
    ToIntegerList,
    /// `toFloatList(list)`.
    ToFloatList,
    /// `toBooleanList(list)`.
    ToBooleanList,
}

impl ReadInPlace {
    pub(crate) fn by(function: ScalarFn) -> Option<Self> {
        match function {
            ScalarFn::Size => Some(Self::Size),
            ScalarFn::IsEmpty => Some(Self::IsEmpty),
            ScalarFn::ValueType => Some(Self::ValueType),
            ScalarFn::Head => Some(Self::Head),
            ScalarFn::Last => Some(Self::Last),
            ScalarFn::Tail => Some(Self::Tail),
            ScalarFn::ToStringList => Some(Self::ToStringList),
            ScalarFn::ToIntegerList => Some(Self::ToIntegerList),
            ScalarFn::ToFloatList => Some(Self::ToFloatList),
            ScalarFn::ToBooleanList => Some(Self::ToBooleanList),
            _ => None,
        }
    }

    /// The answer for `argument`.
    pub(crate) fn of<'v, 'b>(
        self,
        argument: Placed<'v, 'b>,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'v, 'b>, EvalError> {
        let element = |argument: Placed<'v, 'b>, at| {
            let element = argument.element(&Value::Int(at))?;
            Ok(element.evaluated(budget)?)
        };
        match self {
            Self::Size => Ok(Evaluated::inline(argument.size(), budget)),
            Self::IsEmpty => Ok(Evaluated::inline(argument.is_empty(), budget)),
            Self::ValueType => {
                let typed = argument.of_its_type(budget)?;
                Ok(Evaluated::text(
                    cypher_value_type(typed.as_value()),
                    budget,
                )?)
            }
            Self::Head => element(argument, 0),
            Self::Last => element(argument, -1),
            Self::Tail => match argument.list_len() {
                Some(len) => argument.slice(len.min(1), len, budget),
                None => Ok(Evaluated::NULL),
            },
            Self::ToStringList => converted_list(&argument, None, budget),
            Self::ToIntegerList => converted_list(&argument, Some(to_integer), budget),
            Self::ToFloatList => converted_list(&argument, Some(to_float), budget),
            Self::ToBooleanList => converted_list(&argument, Some(to_boolean), budget),
        }
    }

    /// [`Self::of`] the first of `arguments`, NULL when there is none.
    fn of_first<'v, 'b>(
        self,
        arguments: Arguments<'v, 'b>,
        budget: &'b QueryBudget,
    ) -> Result<Evaluated<'v, 'b>, EvalError> {
        let first = arguments.into_iter().next().unwrap_or(Evaluated::NULL);
        self.of(Placed::Value(first), budget)
    }
}

/// `range(start, end [, step])`: inclusive both ends; step defaults to 1. A
/// zero step has no answer (NULL); stepping past i64 ends the range.
fn range<'v, 'b>(args: Args<'_>, budget: &'b QueryBudget) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let (Some(start), Some(end)) = (arg_int(args.first()), arg_int(args.get(1))) else {
        return Ok(Evaluated::NULL);
    };
    let step = arg_int(args.get(2)).unwrap_or(1);
    if step == 0 {
        return Ok(Evaluated::NULL);
    }
    let steps = (i128::from(end) - i128::from(start)) / i128::from(step);
    let ahead = (step > 0 && start <= end) || (step < 0 && start >= end);
    let count = if ahead { steps.unsigned_abs() + 1 } else { 0 };
    // Each number is between `start` and `end`; what follows the last one may
    // not be an integer, and is not looked at.
    let numbers = core::iter::successors(ahead.then_some(start), |i| {
        i.checked_add(step)
            .filter(|next| if step > 0 { *next <= end } else { *next >= end })
    });
    plain_list(count, numbers.map(Value::Int), budget)
}

/// `abs(x)`, keeping Int vs Float. The magnitude of the least integer does
/// not fit an integer and is an overflow.
fn abs(v: Option<&Value>) -> Result<Value, EvalError> {
    Ok(match v {
        Some(Value::Int(n)) => Value::Int(checked(n.checked_abs())?),
        Some(Value::Float(f)) => Value::Float(f.abs()),
        _ => Value::Null,
    })
}

/// `sign(x)`: -1, 0 or 1 as an Int.
fn sign(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Int(n)) => Value::Int(n.signum()),
        Some(Value::Float(f)) if *f > 0.0 => Value::Int(1),
        Some(Value::Float(f)) if *f < 0.0 => Value::Int(-1),
        Some(Value::Float(_)) => Value::Int(0),
        _ => Value::Null,
    }
}

/// `isNaN(x)`; an integer never is.
fn is_nan(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Float(f)) => Value::Bool(f.is_nan()),
        Some(Value::Int(_)) => Value::Bool(false),
        _ => Value::Null,
    }
}

/// `toInteger` conversion: Int passes through; Float truncates toward zero;
/// a numeric string parses (via Float then truncate, so "3.7" → 3); Bool →
/// 1/0. Anything else (including a non-numeric string) → NULL.
fn to_integer(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Int(n)) => Value::Int(*n),
        Some(Value::Float(f)) if f.is_finite() => Value::Int(*f as i64),
        Some(Value::Bool(b)) => Value::Int(i64::from(*b)),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| s.trim().parse::<f64>().ok().map(|f| f as i64))
            .map_or(Value::Null, Value::Int),
        _ => Value::Null,
    }
}

/// `toFloat` conversion: Float passes through; Int widens; a numeric string
/// parses; Bool is not convertible (Neo4j) → NULL. Anything else → NULL.
fn to_float(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Float(f)) => Value::Float(*f),
        Some(Value::Int(n)) => Value::Float(*n as f64),
        Some(Value::String(s)) => s.trim().parse::<f64>().map_or(Value::Null, Value::Float),
        _ => Value::Null,
    }
}

/// `toBoolean` conversion: Bool passes through; "true"/"false" (any case,
/// trimmed) parse; an integer is truthy iff non-zero (Neo4j 5). Anything else
/// → NULL.
fn to_boolean(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Bool(b)) => Value::Bool(*b),
        Some(Value::Int(n)) => Value::Bool(*n != 0),
        Some(Value::String(s)) => match s.trim() {
            word if word.eq_ignore_ascii_case("true") => Value::Bool(true),
            word if word.eq_ignore_ascii_case("false") => Value::Bool(false),
            _ => Value::Null,
        },
        _ => Value::Null,
    }
}

/// Every element of `list` through `convert`, which gives a number or a truth
/// value, or as a text without one; NULL for an element that does not convert.
/// Non-list input → NULL.
fn converted_list<'v, 'b>(
    list: &Placed<'_, 'b>,
    convert: Option<fn(Option<&Value>) -> Value>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let Some(count) = list.list_len() else {
        return Ok(Evaluated::NULL);
    };
    let mut converted = ListBuilder::with_slots(count, budget)?;
    let mut work = coordinode_core::budget::BatchedWork::new(budget);
    for at in 0..count {
        work.add(1)?;
        let item = list.read_element(at, &mut work)?;
        converted.push(match convert {
            Some(convert) => Evaluated::inline(convert(Some(item.as_value())), budget),
            None => text_functions::to_string(item, budget)?,
        })?;
    }
    work.finish()?;
    Ok(converted.finish())
}

/// Generate a random version-4 UUID string (`randomUUID()`). Built from 128
/// random bits with the version (4) and variant (RFC 4122) nibbles set.
fn random_uuid_v4() -> String {
    let mut b = rand::random::<u128>().to_be_bytes();
    b[6] = (b[6] & 0x0f) | 0x40; // version 4
    b[8] = (b[8] & 0x3f) | 0x80; // variant 10xx
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

/// Cypher `valueType(v)` type-name string. Scalars carry the `NOT NULL`
/// suffix (a concrete value is never null); `NULL` itself is `"NULL"`.
/// Compound and engine-specific values (list, map, and our temporal / vector /
/// path / spatial variants) use a simplified label rather than Neo4j's fully
/// elaborated nested form.
fn cypher_value_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NULL",
        Value::Bool(_) => "BOOLEAN NOT NULL",
        Value::Int(_) => "INTEGER NOT NULL",
        Value::Float(_) => "FLOAT NOT NULL",
        Value::String(_) => "STRING NOT NULL",
        Value::Array(_) | Value::Document(rmpv::Value::Array(_)) => "LIST<ANY> NOT NULL",
        Value::Map(_) | Value::Document(_) => "MAP NOT NULL",
        _ => "ANY NOT NULL",
    }
}

/// Haversine distance between two WGS84 points, in meters.
fn haversine_distance(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_M: f64 = 6_371_000.0;
    let d_lat = (lat2 - lat1).to_radians();
    let d_lon = (lon2 - lon1).to_radians();
    let lat1_rad = lat1.to_radians();
    let lat2_rad = lat2.to_radians();
    let a =
        (d_lat / 2.0).sin().powi(2) + lat1_rad.cos() * lat2_rad.cos() * (d_lon / 2.0).sin().powi(2);
    let c = 2.0 * a.sqrt().asin();
    EARTH_RADIUS_M * c
}

/// Check if a value is truthy (for WHERE filter evaluation).
pub fn is_truthy(val: &Value) -> bool {
    match val {
        Value::Bool(b) => *b,
        Value::Null => false,
        _ => true,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
