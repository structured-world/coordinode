//! Scalar value evaluation helpers shared by the neutral expression evaluator.
//!
//! Holds the Value-level operator implementations (`eval_binary_op`,
//! `eval_unary_op`), the scalar-function dispatch over the function catalog
//! (`dispatch_scalar_function`), and the score-requirement analysis used by
//! the Project / Sort executor guards.

use coordinode_core::graph::types::{GeoValue, Value};
use coordinode_vector::hnsw::VectorDomainError;

use super::row::Row;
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

    /// The statement's budget does not cover a comparison of documents.
    #[error(transparent)]
    Budget(#[from] coordinode_core::budget::BudgetStop),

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
fn temporal_bounds(var: Option<&str>, row: &Row) -> Option<(i64, Option<i64>)> {
    let var = var?;
    let valid_from = epoch_time(row.get(&format!("{var}.valid_from")))?;
    let valid_to = match row.get(&format!("{var}.valid_to")) {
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

/// Evaluate a binary operation.
///
/// Returns `Err` only for arithmetic that has no answer; every other
/// combination the operator does not handle yields NULL, per Cypher.
pub(crate) fn eval_binary_op(left: &Value, op: BinOp, right: &Value) -> Result<Value, EvalError> {
    let value = match op {
        // Arithmetic
        BinOp::Add => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Value::Int(checked(a.checked_add(*b))?),
            (Value::Float(a), Value::Float(b)) => Value::Float(a + b),
            (Value::Int(a), Value::Float(b)) => Value::Float(*a as f64 + b),
            (Value::Float(a), Value::Int(b)) => Value::Float(a + *b as f64),
            (Value::String(a), Value::String(b)) => Value::String(format!("{a}{b}")),
            // List concatenation / append / prepend (Cypher `+`).
            (Value::Array(a), Value::Array(b)) => {
                let mut out = a.clone();
                out.extend(b.iter().cloned());
                Value::Array(out)
            }
            (Value::Array(a), other) => {
                let mut out = a.clone();
                out.push(other.clone());
                Value::Array(out)
            }
            (other, Value::Array(b)) => {
                let mut out = Vec::with_capacity(b.len() + 1);
                out.push(other.clone());
                out.extend(b.iter().cloned());
                Value::Array(out)
            }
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
            _ => Value::Bool(left.same_value(right)),
        },
        BinOp::Neq => match (left, right) {
            (Value::Null, _) | (_, Value::Null) => Value::Null,
            _ => Value::Bool(!left.same_value(right)),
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

/// Compare two values for ordering.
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
        rmpv::Value::String(s) => Value::String(s.as_str().unwrap_or_default().to_string()),
        // Compound types stay as Document for continued traversal
        rmpv::Value::Map(_) | rmpv::Value::Array(_) => Value::Document(v.clone()),
        rmpv::Value::Binary(b) => Value::Binary(b.clone()),
        rmpv::Value::Ext(_, _) => Value::Document(v.clone()),
    }
}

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

/// Coerce a Value to Vec<f32> for vector operations.
/// Accepts both Value::Vector and Value::Array (of Float/Int values).
fn coerce_to_vector(val: Option<&Value>) -> Option<Vec<f32>> {
    match val {
        Some(Value::Vector(v)) => Some(v.clone()),
        Some(Value::Array(arr)) => {
            let mut vec = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    Value::Float(f) => vec.push(*f as f32),
                    Value::Int(i) => vec.push(*i as f32),
                    _ => return None,
                }
            }
            Some(vec)
        }
        _ => None,
    }
}

/// Coerce two values to vector pairs for distance/similarity functions.
fn coerce_vector_pair(
    a: Option<&Value>,
    b: Option<&Value>,
) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
    (coerce_to_vector(a), coerce_to_vector(b))
}

/// Coerce to a multi-vector (matrix of f32 rows) used by ColBERT-style
/// late-interaction scoring. Accepts `Value::MultiVector` directly, or a
/// `Value::Array` of `Value::Vector` / nested `Value::Array<Float|Int>`.
/// Returns `None` on any row that doesn't coerce; the shape is the scorer's
/// to judge.
fn coerce_to_multi_vector(val: Option<&Value>) -> Option<Vec<Vec<f32>>> {
    match val {
        Some(Value::MultiVector(rows)) => Some(rows.clone()),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|item| coerce_to_vector(Some(item)))
            .collect(),
        _ => None,
    }
}

/// Dispatch a scalar function on already-evaluated argument values.
///
/// `first_arg_var` is the bare-variable name of the first argument when it is a
/// variable reference (entity-introspection functions like `type` / `labels` /
/// `startNode` / `properties` resolve it against the row). Dialect-neutral, so
/// the cypher and neutral expression evaluators share this dispatch.
///
/// The name resolves through the function catalog, the same table
/// `dbms.functions()` lists, so a name is either listed and evaluated here or
/// refused as unknown.
pub(crate) fn dispatch_scalar_function(
    name: &str,
    evaluated: Vec<Value>,
    first_arg_var: Option<&str>,
    row: &Row,
) -> Result<Value, EvalError> {
    let function =
        ScalarFn::resolve(name).ok_or_else(|| EvalError::UnknownFunction(name.to_string()))?;
    eval_scalar_function(function, evaluated, first_arg_var, row)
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
fn pairwise_vector_function(function: ScalarFn, args: &[Value]) -> Result<Value, EvalError> {
    let (Some(a), Some(b)) = coerce_vector_pair(args.first(), args.get(1)) else {
        return Ok(Value::Null);
    };
    match vector_score(function, &a, &b) {
        Some(score) => Ok(Value::Float(score?)),
        None => Ok(Value::Null),
    }
}

/// Evaluate a resolved scalar function. Every catalog function has an arm, so
/// adding one to the catalog without an implementation does not compile.
fn eval_scalar_function(
    function: ScalarFn,
    evaluated: Vec<Value>,
    first_arg_var: Option<&str>,
    row: &Row,
) -> Result<Value, EvalError> {
    let args = evaluated.as_slice();
    Ok(match function {
        ScalarFn::Coalesce => evaluated
            .into_iter()
            .find(|v| !v.is_null())
            .unwrap_or(Value::Null),
        ScalarFn::ToString => to_string(args.first()),
        ScalarFn::Size => size(args.first()),
        ScalarFn::Length => path_length(args.first()),
        ScalarFn::Nodes => path_nodes(args.first()),
        ScalarFn::Relationships => path_relationships(args.first()),
        // type(r) → relationship type string.
        ScalarFn::Type => variable_column(first_arg_var, "__type__", row),
        // elementId(n) → 13-character Crockford base32 string derived
        // bijectively from the node's u64 NodeId; NULL for an edge, which is
        // addressed by its `(src, tgt)` pair and not by a single id.
        ScalarFn::ElementId => bound_node_id(first_arg_var, row).map_or(Value::Null, |raw| {
            let node_id = coordinode_core::graph::node::NodeId::from_raw(raw as u64);
            Value::String(node_id.to_element_id())
        }),
        // id(n) → raw NodeId u64 (deprecated; prefer elementId).
        // Kept for Neo4j v4 driver compatibility.
        ScalarFn::Id => bound_node_id(first_arg_var, row).map_or(Value::Null, Value::Int),
        ScalarFn::RecordVersion => {
            super::revisions::record_version(first_arg_var, args.first(), row)?
        }
        ScalarFn::Labels => Value::Array(labels(first_arg_var, row)),
        // startNode(r) / endNode(r) → the relationship's source / target node
        // id, matching how `id()` surfaces nodes as integers in this model.
        ScalarFn::StartNode => variable_column(first_arg_var, "__src__", row),
        ScalarFn::EndNode => variable_column(first_arg_var, "__tgt__", row),
        ScalarFn::Properties => properties(first_arg_var, row),
        ScalarFn::Keys => keys(first_arg_var, args.first(), row),
        ScalarFn::NullIf => null_if(args),
        // timestamp() → milliseconds since the Unix epoch as an integer, where
        // now() gives microseconds as a Timestamp value.
        ScalarFn::Timestamp => Value::Int(since_epoch().as_millis() as i64),
        ScalarFn::Now => Value::Timestamp(since_epoch().as_micros() as i64),
        // randomUUID() → a random version-4 UUID string.
        ScalarFn::RandomUuid => Value::String(random_uuid_v4()),
        // valueType(v) → the Cypher type name of the value.
        ScalarFn::ValueType => Value::String(cypher_value_type(args.first())),
        ScalarFn::TemporalActiveAt => Value::Bool(temporal_active_at(first_arg_var, args, row)),
        ScalarFn::TemporalOverlaps => Value::Bool(temporal_overlaps(first_arg_var, args, row)),
        // vector_distance (L2), vector_similarity (cosine), vector_dot,
        // vector_manhattan (L1): NULL for an argument that is not a vector, a
        // domain error for vectors the metric cannot evaluate (different
        // widths, empty, non-finite, zero under cosine).
        ScalarFn::VectorDistance
        | ScalarFn::VectorSimilarity
        | ScalarFn::VectorDot
        | ScalarFn::VectorManhattan => pairwise_vector_function(function, args)?,
        ScalarFn::MaxsimScore => maxsim_score(args)?,
        // text_score(field, query) → retrieves pre-computed BM25 score from __text_score__ column.
        // The score is stored by TextFilter executor during WHERE evaluation.
        ScalarFn::TextScore => {
            // Score was pre-stored in the row by execute_text_filter
            row.get("__text_score__")
                .cloned()
                .unwrap_or(Value::Float(0.0))
        }
        ScalarFn::HybridScore => hybrid_score(args.get(2), row),
        // rrf_score([methods…], query) → Reciprocal Rank Fusion score computed
        // by the `RankFuse` planner operator and cached on the row under the
        // `__rrf_score__` column. When invoked here the value is a pure lookup —
        // the builder rewrote this FunctionCall to a Variable("__rrf_score__")
        // reference for well-formed plans, so this branch only runs as a
        // defensive fallback (guarded by Project/Sort checks).
        ScalarFn::RrfScore => row.get("__rrf_score__").cloned().unwrap_or(Value::Null),
        // doc_score(doc, query [, α, β, γ]) → document-level aggregate cached
        // on the row by `DocScore`. Defensive lookup — well-formed plans get
        // the call rewritten to `Variable("__doc_score__")` before eval.
        ScalarFn::DocScore => row.get("__doc_score__").cloned().unwrap_or(Value::Null),
        // text_match(field, query) is answered by an index search below; the
        // plan leaves the call the column its answer is in. Nothing answers
        // it where there is no plan.
        ScalarFn::TextMatch => match args {
            [answer] => answer.clone(),
            _ => return Err(EvalError::UnknownFunction("text_match".to_owned())),
        },
        // encrypted_match(field, token) → boolean. Used in WHERE clause.
        // When used in RETURN, the row has already been filtered by EncryptedFilter,
        // so if the row is present, it matched. Always returns true for surviving rows.
        ScalarFn::EncryptedMatch => Value::Bool(true),
        // Spatial functions
        ScalarFn::Point => point(args.first()),
        ScalarFn::PointDistance => point_distance(args),
        // List functions. `head` / `last` of an empty list are NULL; `tail` of
        // an empty list is the empty list.
        ScalarFn::Head => list_fn(args, |a| a.first().cloned().unwrap_or(Value::Null)),
        ScalarFn::Last => list_fn(args, |a| a.last().cloned().unwrap_or(Value::Null)),
        ScalarFn::Tail => list_fn(args, |a| Value::Array(a.iter().skip(1).cloned().collect())),
        ScalarFn::IsEmpty => is_empty(args.first()),
        ScalarFn::Range => range(args),
        // String functions. Any string function applied to NULL returns NULL.
        // Length and index arithmetic counts Unicode scalar values, not bytes,
        // so multi-byte input never splits inside a codepoint.
        ScalarFn::ToLower => string_fn(args, str::to_lowercase),
        ScalarFn::ToUpper => string_fn(args, str::to_uppercase),
        ScalarFn::Trim => string_fn(args, |s| s.trim().to_string()),
        ScalarFn::LTrim => string_fn(args, |s| s.trim_start().to_string()),
        ScalarFn::RTrim => string_fn(args, |s| s.trim_end().to_string()),
        ScalarFn::Left => left(args),
        ScalarFn::Right => right(args),
        ScalarFn::Substring => substring(args),
        ScalarFn::Replace => replace(args),
        ScalarFn::Reverse => reverse(args.first()),
        ScalarFn::Split => split(args),
        ScalarFn::CharLength => {
            arg_str(args.first()).map_or(Value::Null, |s| Value::Int(s.chars().count() as i64))
        }
        // toStringOrNull(v): NULL for what does not convert, which is how
        // toString answers here too.
        ScalarFn::ToStringOrNull => to_string(args.first()),
        ScalarFn::ToStringList => map_list(args.first(), |v| to_string(Some(v))),
        ScalarFn::Normalize => normalize(args),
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
        ScalarFn::ToIntegerList => map_list(args.first(), |v| to_integer(Some(v))),
        ScalarFn::ToFloatList => map_list(args.first(), |v| to_float(Some(v))),
        ScalarFn::ToBooleanList => map_list(args.first(), |v| to_boolean(Some(v))),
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
fn float_fn(args: &[Value], f: impl Fn(f64) -> f64) -> Value {
    arg_f64(args.first()).map_or(Value::Null, |x| Value::Float(f(x)))
}

/// Apply a string function to the first argument; NULL unless it is a string.
fn string_fn(args: &[Value], f: impl Fn(&str) -> String) -> Value {
    arg_str(args.first()).map_or(Value::Null, |s| Value::String(f(s)))
}

/// Apply a list function to the first argument; NULL unless it is a list.
fn list_fn(args: &[Value], f: impl Fn(&[Value]) -> Value) -> Value {
    match args.first() {
        Some(Value::Array(items)) => f(items),
        _ => Value::Null,
    }
}

/// Time since the Unix epoch; zero for a clock set before it.
fn since_epoch() -> std::time::Duration {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
}

/// `size(x)`: Unicode characters of a string, elements of a list.
fn size(v: Option<&Value>) -> Value {
    match v {
        Some(Value::String(s)) => Value::Int(s.chars().count() as i64),
        Some(Value::Array(a)) => Value::Int(a.len() as i64),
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
fn path_nodes(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Path(p)) => {
            Value::Array(p.nodes.iter().map(|n| Value::Int(*n as i64)).collect())
        }
        _ => Value::Null,
    }
}

/// `relationships(p)`: the relationships along the path, in order, each a map
/// of `{type, source, target}`, with `discriminator` beside them for a
/// relationship that has one.
fn path_relationships(v: Option<&Value>) -> Value {
    let Some(Value::Path(p)) = v else {
        return Value::Null;
    };
    Value::Array(
        p.rels
            .iter()
            .map(|r| {
                let mut rel = std::collections::BTreeMap::from([
                    ("type".to_string(), Value::String(r.edge_type.clone())),
                    ("source".to_string(), Value::Int(r.source as i64)),
                    ("target".to_string(), Value::Int(r.target as i64)),
                ]);
                if let Some(discriminator) = &r.discriminator {
                    rel.insert("discriminator".to_string(), discriminator.clone());
                }
                Value::Map(rel)
            })
            .collect(),
    )
}

/// The row's column `<var>.<column>`, where the executor binds what it knows
/// of the entity `var` names; NULL without a variable or the column.
fn variable_column(var: Option<&str>, column: &str, row: &Row) -> Value {
    var.and_then(|var| row.get(&format!("{var}.{column}")))
        .cloned()
        .unwrap_or(Value::Null)
}

/// The raw id of the node bound to `var`. A node pattern binds its variable
/// to the id; a relationship's variable has none.
fn bound_node_id(var: Option<&str>, row: &Row) -> Option<i64> {
    arg_int(row.get(var?))
}

/// `labels(n)`: every label of the node. The executor binds a multi-label
/// node's labels as `n.__labels__` and every node's primary label as
/// `n.__label__`.
fn labels(var: Option<&str>, row: &Row) -> Vec<Value> {
    let Some(var) = var else {
        return Vec::new();
    };
    if let Some(Value::Array(all)) = row.get(&format!("{var}.__labels__")) {
        return all.clone();
    }
    match row.get(&format!("{var}.__label__")) {
        Some(Value::String(l)) => vec![Value::String(l.clone())],
        _ => Vec::new(),
    }
}

/// The user properties the row binds for `var`, as `<var>.<prop>` columns,
/// without the internal `__…__` ones (label, type, src/tgt).
fn bound_properties<'r>(var: &str, row: &'r Row) -> impl Iterator<Item = (&'r str, &'r Value)> {
    let prefix = format!("{var}.");
    row.iter()
        .filter_map(move |(column, value)| Some((column.strip_prefix(&prefix)?, value)))
        .filter(|(name, _)| !name.starts_with("__"))
}

/// `properties(x)`: a map of the entity's user properties; NULL when the
/// argument is not a variable.
fn properties(var: Option<&str>, row: &Row) -> Value {
    var.map_or(Value::Null, |var| {
        Value::Map(
            bound_properties(var, row)
                .map(|(name, value)| (name.to_string(), value.clone()))
                .collect(),
        )
    })
}

/// `keys(x)`: the property keys of a node or relationship variable, or the
/// keys of a map `v` when the row binds no property for the variable.
fn keys(var: Option<&str>, v: Option<&Value>, row: &Row) -> Value {
    if let Some(var) = var {
        let bound: Vec<Value> = bound_properties(var, row)
            .map(|(name, _)| Value::String(name.to_string()))
            .collect();
        if !bound.is_empty() {
            return Value::Array(bound);
        }
    }
    match v {
        Some(Value::Map(m)) => Value::Array(m.keys().map(|k| Value::String(k.clone())).collect()),
        _ => Value::Null,
    }
}

/// `nullIf(v1, v2)`: NULL if `v1 == v2`, otherwise `v1`.
fn null_if(args: &[Value]) -> Value {
    match (args.first(), args.get(1)) {
        (Some(a), Some(b)) if a == b => Value::Null,
        (Some(a), _) => a.clone(),
        _ => Value::Null,
    }
}

/// `temporal_active_at(r, t)`: whether the temporal edge bound to `var` was
/// active at time `t` (epoch microseconds), i.e. `r.valid_from <= t AND
/// (r.valid_to IS NULL OR r.valid_to > t)`.
fn temporal_active_at(var: Option<&str>, args: &[Value], row: &Row) -> bool {
    match (temporal_bounds(var, row), epoch_time(args.get(1))) {
        (Some((vf, vt)), Some(t)) => vf <= t && vt.is_none_or(|to| to > t),
        _ => false,
    }
}

/// `temporal_overlaps(r, t_start, t_end)`: whether the validity interval of
/// the temporal edge bound to `var` overlaps `[t_start, t_end)`, i.e.
/// `r.valid_from < t_end AND (r.valid_to IS NULL OR r.valid_to > t_start)`.
fn temporal_overlaps(var: Option<&str>, args: &[Value], row: &Row) -> bool {
    match (
        temporal_bounds(var, row),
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
fn maxsim_score(args: &[Value]) -> Result<Value, EvalError> {
    let doc = coerce_to_multi_vector(args.first());
    let query = coerce_to_multi_vector(args.get(1));
    let (Some(doc), Some(query)) = (doc, query) else {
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
fn hybrid_score(weights: Option<&Value>, row: &Row) -> Value {
    let weight = |name: &str, default: f64| match weights {
        Some(Value::Map(weights)) => match weights.get(name) {
            Some(Value::Float(weight)) => *weight,
            Some(Value::Int(weight)) => *weight as f64,
            _ => default,
        },
        _ => default,
    };
    let text = exact_float(row.get("__text_score__"));
    match (cached_vector_score(row), text) {
        (Some(v), Some(t)) => Value::Float(weight("vector", 0.65) * v + weight("text", 0.35) * t),
        (Some(score), None) | (None, Some(score)) => Value::Float(score),
        (None, None) => Value::Null,
    }
}

/// The vector score cached on the row, turned so that a higher one is
/// better: cosine similarity and the unbounded dot product as they are, L2 as
/// `1 - min(raw, 1)`, L1 as `1 / (1 + raw)`.
fn cached_vector_score(row: &Row) -> Option<f64> {
    let raw = exact_float(row.get("__vector_score__"))?;
    match arg_str(row.get("__vector_function__"))? {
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
fn point_distance(args: &[Value]) -> Value {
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

/// `isEmpty(x)` of a list, a string or a map.
fn is_empty(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Array(a)) => Value::Bool(a.is_empty()),
        Some(Value::String(s)) => Value::Bool(s.is_empty()),
        Some(Value::Map(m)) => Value::Bool(m.is_empty()),
        _ => Value::Null,
    }
}

/// `range(start, end [, step])`: inclusive both ends; step defaults to 1. A
/// zero step has no answer (NULL); stepping past i64 ends the range.
fn range(args: &[Value]) -> Value {
    let (Some(start), Some(end)) = (arg_int(args.first()), arg_int(args.get(1))) else {
        return Value::Null;
    };
    let step = arg_int(args.get(2)).unwrap_or(1);
    if step == 0 {
        return Value::Null;
    }
    let mut out = Vec::new();
    let mut i = start;
    while (step > 0 && i <= end) || (step < 0 && i >= end) {
        out.push(Value::Int(i));
        match i.checked_add(step) {
            Some(next) => i = next,
            None => break,
        }
    }
    Value::Array(out)
}

/// `left(s, len)`: leftmost `len` Unicode chars. Negative len → NULL (Neo4j
/// raises; we follow the project's no-panic NULL contract).
fn left(args: &[Value]) -> Value {
    match (arg_str(args.first()), arg_int(args.get(1))) {
        (Some(s), Some(len)) if len >= 0 => Value::String(s.chars().take(len as usize).collect()),
        _ => Value::Null,
    }
}

/// `right(s, len)`: rightmost `len` Unicode chars; a len past the end returns
/// the whole string, hence the clamp at zero chars skipped.
fn right(args: &[Value]) -> Value {
    match (arg_str(args.first()), arg_int(args.get(1))) {
        (Some(s), Some(len)) if len >= 0 => {
            let skip = s.chars().count().saturating_sub(len as usize);
            Value::String(s.chars().skip(skip).collect())
        }
        _ => Value::Null,
    }
}

/// `substring(s, start[, len])`: 0-indexed start in Unicode chars; omitted
/// len → to end. Out-of-range start → empty string (Neo4j behaviour); a
/// negative start or len → NULL.
fn substring(args: &[Value]) -> Value {
    match (arg_str(args.first()), arg_int(args.get(1))) {
        (Some(s), Some(start)) if start >= 0 => {
            let chars = s.chars().skip(start as usize);
            match arg_int(args.get(2)) {
                Some(len) if len >= 0 => Value::String(chars.take(len as usize).collect()),
                Some(_) => Value::Null,
                None => Value::String(chars.collect()),
            }
        }
        _ => Value::Null,
    }
}

/// `replace(original, search, replacement)`: replace every occurrence.
fn replace(args: &[Value]) -> Value {
    match (
        arg_str(args.first()),
        arg_str(args.get(1)),
        arg_str(args.get(2)),
    ) {
        (Some(s), Some(search), Some(rep)) => Value::String(s.replace(search, rep)),
        _ => Value::Null,
    }
}

/// `reverse(x)`: a string (by Unicode chars) or a list, reversed.
fn reverse(v: Option<&Value>) -> Value {
    match v {
        Some(Value::String(s)) => Value::String(s.chars().rev().collect()),
        Some(Value::Array(a)) => Value::Array(a.iter().rev().cloned().collect()),
        _ => Value::Null,
    }
}

/// `split(original, delimiter)`: the substrings between delimiters, of which
/// there may be one or a list (split on any).
fn split(args: &[Value]) -> Value {
    match (arg_str(args.first()), args.get(1)) {
        (Some(s), Some(Value::String(delim))) => {
            Value::Array(split_on(s, std::slice::from_ref(delim)))
        }
        (Some(s), Some(Value::Array(delims))) => {
            let ds: Vec<String> = delims
                .iter()
                .filter_map(|d| arg_str(Some(d)).map(str::to_owned))
                .collect();
            Value::Array(split_on(s, &ds))
        }
        _ => Value::Null,
    }
}

/// `normalize(s[, form])`: Unicode normalization, default NFC.
fn normalize(args: &[Value]) -> Value {
    let Some(s) = arg_str(args.first()) else {
        return Value::Null;
    };
    let form = arg_str(args.get(1)).map_or_else(|| "NFC".to_string(), str::to_uppercase);
    normalize_unicode(s, &form).map_or(Value::Null, Value::String)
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

/// `toString` conversion of a scalar. Anything else → NULL.
fn to_string(v: Option<&Value>) -> Value {
    match v {
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Int(n)) => Value::String(n.to_string()),
        Some(Value::Float(f)) => Value::String(f.to_string()),
        Some(Value::Bool(b)) => Value::String(b.to_string()),
        _ => Value::Null,
    }
}

/// Split `s` on any of `delims`. An empty delimiter set (or all-empty
/// delimiters) returns the whole string as a single element, matching Neo4j's
/// handling of a degenerate delimiter.
fn split_on(s: &str, delims: &[String]) -> Vec<Value> {
    let active: Vec<&String> = delims.iter().filter(|d| !d.is_empty()).collect();
    if active.is_empty() {
        return vec![Value::String(s.to_string())];
    }
    let mut parts = vec![s.to_string()];
    for d in active {
        parts = parts
            .into_iter()
            .flat_map(|p| p.split(d.as_str()).map(str::to_string).collect::<Vec<_>>())
            .collect();
    }
    parts.into_iter().map(Value::String).collect()
}

/// Apply the requested Unicode normal form. Returns `None` for an unrecognised
/// form name so the caller maps it to NULL.
fn normalize_unicode(s: &str, form: &str) -> Option<String> {
    use unicode_normalization::UnicodeNormalization;
    match form {
        "NFC" => Some(s.nfc().collect()),
        "NFD" => Some(s.nfd().collect()),
        "NFKC" => Some(s.nfkc().collect()),
        "NFKD" => Some(s.nfkd().collect()),
        _ => None,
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
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::Null,
        },
        _ => Value::Null,
    }
}

/// Apply a per-element conversion across a list, preserving length (each
/// unconvertible element becomes NULL). Non-list input → NULL.
fn map_list(v: Option<&Value>, f: impl Fn(&Value) -> Value) -> Value {
    match v {
        Some(Value::Array(items)) => Value::Array(items.iter().map(f).collect()),
        _ => Value::Null,
    }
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
fn cypher_value_type(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "NULL",
        Some(Value::Bool(_)) => "BOOLEAN NOT NULL",
        Some(Value::Int(_)) => "INTEGER NOT NULL",
        Some(Value::Float(_)) => "FLOAT NOT NULL",
        Some(Value::String(_)) => "STRING NOT NULL",
        Some(Value::Array(_)) => "LIST<ANY> NOT NULL",
        Some(Value::Map(_) | Value::Document(_)) => "MAP NOT NULL",
        Some(_) => "ANY NOT NULL",
    }
    .to_string()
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
