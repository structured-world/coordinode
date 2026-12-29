//! Neutral expression evaluator.
//!
//! Evaluates the language-neutral [`plan::Expr`](crate::plan::expr::Expr) against
//! a row, mirroring the cypher evaluator's pure-row semantics but consuming the
//! dialect-independent IR. It reuses the shared value-operation layer
//! (`eval_binary_op` / `eval_unary_op` on neutral operators, the scalar-function
//! dispatch, and the value helpers), so there is one set of evaluation rules
//! regardless of which frontend produced the expression.
//!
//! Graph-subquery forms need the storage engine to run their embedded subplan;
//! like the cypher evaluator they resolve to `Null`/`false` here and are handled
//! by the storage-aware evaluation path.

use coordinode_core::graph::types::Value;

use super::eval::{
    EvalError, dispatch_scalar_function, eval_binary_op, eval_unary_op, rmpv_to_value,
};
use super::members::Declared;
use super::row::Row;
use crate::plan::expr::{BinOp, Expr, MapProjItem, Quantifier, StrOp};

/// `left = right` or `left <> right` where one side reads a document
/// property declaring unordered members: both values compared under that
/// declaration. `None` for any other operator or operand, a NULL included,
/// which the ordinary evaluation answers.
pub(crate) fn equality_under_declaration(
    left: &Expr,
    op: BinOp,
    right: &Expr,
    left_value: &Value,
    right_value: &Value,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Option<Value>, EvalError> {
    let negated = match op {
        BinOp::Eq => false,
        BinOp::Neq => true,
        _ => return Ok(None),
    };
    Ok(env
        .equality(left, right, left_value, right_value, row)?
        .map(|same| Value::Bool(same != negated)))
}

/// `read = constant` or `read <> constant`, either way round, where the
/// constant is a document written in the statement and the other side reads
/// a variable or its property: the constant is compared where it stands,
/// without a copy of it for the row, and when the read is of a property
/// declaring unordered members it is prepared once for the statement.
/// `None` for any other comparison, which the ordinary evaluation answers.
pub(crate) fn constant_comparison(
    left: &Expr,
    op: BinOp,
    right: &Expr,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Option<Value>, EvalError> {
    let negated = match op {
        BinOp::Eq => false,
        BinOp::Neq => true,
        _ => return Ok(None),
    };
    if !env.follows_definitions() {
        return Ok(None);
    }
    let (read, constant, constant_first) = match (left, right) {
        (Expr::Literal(constant), read) => (read, constant, true),
        (read, Expr::Literal(constant)) => (read, constant, false),
        _ => return Ok(None),
    };
    if !super::members::structured(constant) || super::members::read_of(read).is_none() {
        return Ok(None);
    }
    let value = eval_neutral_in(read, row, env)?;
    // The constant's place in the plan names it for the statement.
    let slot = core::ptr::from_ref(constant) as usize;
    Ok(Some(
        match env.equals_constant(read, &value, slot, constant, row)? {
            Some(same) => Value::Bool(same != negated),
            None if constant_first => eval_binary_op(constant, op, &value)?,
            None => eval_binary_op(&value, op, constant)?,
        },
    ))
}

/// Evaluate a neutral expression against a row (pure, no storage access).
///
/// Wired into the evaluation path incrementally; the cypher evaluator currently
/// reaches it via lowering at the boundary, and once the plan carries neutral
/// expressions this becomes the sole pure evaluator.
pub fn eval_neutral(expr: &Expr, row: &Row) -> Result<Value, EvalError> {
    eval_neutral_in(expr, row, &Declared::none())
}

/// [`eval_neutral`] under the definitions `env` holds: a comparison of a
/// document property follows what the property declares.
pub fn eval_neutral_in(expr: &Expr, row: &Row, env: &Declared<'_>) -> Result<Value, EvalError> {
    Ok(match expr {
        Expr::Literal(v) => v.clone(),
        // Parameters are substituted before execution; unresolved → Null.
        Expr::Parameter(_) => Value::Null,
        Expr::Variable(name) => row.get(name).cloned().unwrap_or(Value::Null),
        Expr::Property { base, key } => eval_property(base, key, row, env)?,
        Expr::Binary { left, op, right } => {
            if let Some(value) = constant_comparison(left, *op, right, row, env)? {
                return Ok(value);
            }
            let lv = eval_neutral_in(left, row, env)?;
            let rv = eval_neutral_in(right, row, env)?;
            match equality_under_declaration(left, *op, right, &lv, &rv, row, env)? {
                Some(value) => value,
                None => eval_binary_op(&lv, *op, &rv)?,
            }
        }
        Expr::Unary { op, operand } => {
            let v = eval_neutral_in(operand, row, env)?;
            eval_unary_op(*op, &v)?
        }
        Expr::Call { name, args, .. } => {
            let evaluated: Vec<Value> = args
                .iter()
                .map(|a| eval_neutral_in(a, row, env))
                .collect::<Result<_, _>>()?;
            let first_arg_var = args.first().and_then(|a| match a {
                Expr::Variable(v) => Some(v.as_str()),
                _ => None,
            });
            dispatch_scalar_function(name, evaluated, first_arg_var, row)?
        }
        Expr::List(items) => Value::Array(
            items
                .iter()
                .map(|e| eval_neutral_in(e, row, env))
                .collect::<Result<_, _>>()?,
        ),
        Expr::Map(entries) => {
            let mut map = std::collections::BTreeMap::new();
            for (k, v) in entries {
                map.insert(k.clone(), eval_neutral_in(v, row, env)?);
            }
            Value::Map(map)
        }
        Expr::MapProjection { base, items } => eval_map_projection(base, items, row, env)?,
        Expr::In { item, list } => {
            let val = eval_neutral_in(item, row, env)?;
            let list_val = eval_neutral_in(list, row, env)?;
            if let Value::Array(items) = list_val {
                Value::Bool(items.contains(&val))
            } else {
                Value::Null
            }
        }
        Expr::IsNull { operand, negated } => {
            let v = eval_neutral_in(operand, row, env)?;
            let is_null = v.is_null();
            Value::Bool(if *negated { !is_null } else { is_null })
        }
        Expr::IsTyped {
            operand,
            type_name,
            negated,
        } => {
            let v = eval_neutral_in(operand, row, env)?;
            Value::Bool(is_of_type(&v, type_name) ^ *negated)
        }
        Expr::StringMatch { value, op, pattern } => {
            let s = eval_neutral_in(value, row, env)?;
            let p = eval_neutral_in(pattern, row, env)?;
            match (s.as_str(), p.as_str()) {
                (Some(s), Some(p)) => Value::Bool(string_matches(s, *op, p)),
                _ => Value::Null,
            }
        }
        Expr::Case {
            operand,
            branches,
            otherwise,
        } => eval_case(operand.as_deref(), branches, otherwise.as_deref(), row, env)?,
        Expr::Subscript { base, index } => {
            let b = eval_neutral_in(base, row, env)?;
            let idx = eval_neutral_in(index, row, env)?;
            element_at(&b, &idx)
        }
        Expr::Slice { base, start, end } => match eval_neutral_in(base, row, env)? {
            Value::Array(arr) => {
                let len = arr.len() as i64;
                let s = slice_bound(start.as_deref(), 0, len, row, env)?;
                let e = slice_bound(end.as_deref(), len, len, row, env)?;
                if s >= e {
                    Value::Array(vec![])
                } else {
                    Value::Array(arr[s as usize..e as usize].to_vec())
                }
            }
            _ => Value::Null,
        },
        Expr::ListComprehension {
            var,
            list,
            filter,
            map,
        } => match eval_neutral_in(list, row, env)? {
            Value::Array(items) => {
                eval_comprehension(var, items, filter.as_deref(), map.as_deref(), row, env)?
            }
            _ => Value::Null,
        },
        Expr::ListQuantifier {
            kind,
            var,
            list,
            predicate,
        } => match eval_neutral_in(list, row, env)? {
            Value::Array(items) => eval_quantifier(*kind, var, items, predicate, row, env)?,
            _ => Value::Null,
        },
        Expr::Reduce {
            acc,
            init,
            var,
            list,
            step,
        } => {
            let start = eval_neutral_in(init, row, env)?;
            match eval_neutral_in(list, row, env)? {
                Value::Array(items) => eval_reduce((acc, start), (var, items), step, row, env)?,
                Value::Null => Value::Null,
                _ => start,
            }
        }
        // Graph subqueries need the storage engine (the storage-aware evaluator
        // runs the embedded subplan); the pure evaluator yields Null/false.
        Expr::ExistsSubplan(_) => Value::Bool(false),
        Expr::CountSubplan(_) => Value::Null,
        Expr::CollectSubplan { .. } => Value::Null,
        Expr::PatternComprehension { .. } => Value::Null,
        Expr::Star => Value::Null,
    })
}

/// `CASE [operand] WHEN .. THEN .. [ELSE otherwise] END`: the first branch
/// taken, the later ones never evaluated.
fn eval_case(
    operand: Option<&Expr>,
    branches: &[(Expr, Expr)],
    otherwise: Option<&Expr>,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    // Without an operand a branch is taken when it is true.
    let sought = match operand {
        Some(op) => eval_neutral_in(op, row, env)?,
        None => Value::Bool(true),
    };
    for (when, then) in branches {
        if sought == eval_neutral_in(when, row, env)? {
            return eval_neutral_in(then, row, env);
        }
    }
    match otherwise {
        Some(el) => eval_neutral_in(el, row, env),
        None => Ok(Value::Null),
    }
}

/// `reduce(acc = start, var IN items | step)`.
fn eval_reduce(
    (acc, start): (&str, Value),
    (var, items): (&str, Vec<Value>),
    step: &Expr,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    let mut reduced = start;
    let mut scratch = row.clone();
    for item in items {
        scratch.insert(acc.to_owned(), reduced);
        scratch.insert(var.to_owned(), item);
        reduced = eval_neutral_in(step, &scratch, env)?;
    }
    Ok(reduced)
}

/// The map `base { .prop, alias: expr }` projects.
fn eval_map_projection(
    base: &Expr,
    items: &[MapProjItem],
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    let mut map = std::collections::BTreeMap::new();
    for item in items {
        match item {
            MapProjItem::Property(prop) => {
                map.insert(prop.clone(), eval_property(base, prop, row, env)?);
            }
            MapProjItem::Computed(alias, value_expr) => {
                map.insert(alias.clone(), eval_neutral_in(value_expr, row, env)?);
            }
        }
    }
    Ok(Value::Map(map))
}

/// Whether `value` is of the type a statement names, in any case. A name no
/// type has matches nothing.
fn is_of_type(value: &Value, type_name: &str) -> bool {
    match type_name.to_ascii_uppercase().as_str() {
        "INTEGER" | "INT" => matches!(value, Value::Int(_)),
        "FLOAT" => matches!(value, Value::Float(_)),
        "NUMBER" => matches!(value, Value::Int(_) | Value::Float(_)),
        "STRING" => matches!(value, Value::String(_)),
        "BOOLEAN" | "BOOL" => matches!(value, Value::Bool(_)),
        "NULL" | "NOTHING" => matches!(value, Value::Null),
        "LIST" => matches!(value, Value::Array(_)),
        "MAP" => matches!(value, Value::Map(_) | Value::Document(_)),
        _ => false,
    }
}

/// Whether `text` matches `pattern` under `op`. A regular expression covers
/// the whole text, and one that does not parse matches nothing.
fn string_matches(text: &str, op: StrOp, pattern: &str) -> bool {
    match op {
        StrOp::StartsWith => text.starts_with(pattern),
        StrOp::EndsWith => text.ends_with(pattern),
        StrOp::Contains => text.contains(pattern),
        StrOp::Regex => regex::Regex::new(&format!("^(?:{pattern})$"))
            .map(|re| re.is_match(text))
            .unwrap_or(false),
    }
}

/// `base[index]`: a list's element, counted from the end when `index` is
/// negative, or a map's entry. NULL when there is none.
fn element_at(base: &Value, index: &Value) -> Value {
    match (base, index) {
        (Value::Array(arr), Value::Int(i)) => {
            let len = arr.len() as i64;
            let real_idx = if *i < 0 { len + i } else { *i };
            if real_idx >= 0 && real_idx < len {
                arr[real_idx as usize].clone()
            } else {
                Value::Null
            }
        }
        (Value::Map(map), Value::String(key)) => map.get(key).cloned().unwrap_or(Value::Null),
        _ => Value::Null,
    }
}

/// Where a slice's `bound` falls in a list of `len`, a negative one counted
/// from the end; `default` when it is absent or not an integer.
fn slice_bound(
    bound: Option<&Expr>,
    default: i64,
    len: i64,
    row: &Row,
    env: &Declared<'_>,
) -> Result<i64, EvalError> {
    let Some(bound) = bound else {
        return Ok(default);
    };
    Ok(match eval_neutral_in(bound, row, env)? {
        Value::Int(i) => {
            let idx = if i < 0 { len + i } else { i };
            idx.clamp(0, len)
        }
        _ => default,
    })
}

/// `[var IN items WHERE filter | map]`: the items `filter` keeps, each as
/// `map` makes it.
fn eval_comprehension(
    var: &str,
    items: Vec<Value>,
    filter: Option<&Expr>,
    map: Option<&Expr>,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    let mut scratch = row.clone();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        scratch.insert(var.to_owned(), item.clone());
        let keep = match filter {
            Some(p) => matches!(eval_neutral_in(p, &scratch, env)?, Value::Bool(true)),
            None => true,
        };
        if keep {
            out.push(match map {
                Some(m) => eval_neutral_in(m, &scratch, env)?,
                None => item,
            });
        }
    }
    Ok(Value::Array(out))
}

/// `all/any/none/single(var IN items WHERE predicate)`.
fn eval_quantifier(
    kind: Quantifier,
    var: &str,
    items: Vec<Value>,
    predicate: &Expr,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    let total = items.len();
    let mut scratch = row.clone();
    let mut true_count = 0usize;
    for item in items {
        scratch.insert(var.to_owned(), item);
        if matches!(
            eval_neutral_in(predicate, &scratch, env)?,
            Value::Bool(true)
        ) {
            true_count += 1;
        }
    }
    Ok(Value::Bool(match kind {
        Quantifier::All => true_count == total,
        Quantifier::Any => true_count > 0,
        Quantifier::None => true_count == 0,
        Quantifier::Single => true_count == 1,
    }))
}

/// Property access `base.key`, mirroring the cypher evaluator: collect the full
/// dot-notation path and try progressively-longer row-key prefixes, extracting
/// from a Document/Map for any remaining path.
fn eval_property(
    base: &Expr,
    key: &str,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    // `var.key`, the common read, without building the path.
    if let Expr::Variable(var_name) = base {
        return Ok(match super::row::property(row, var_name, key) {
            Some(val) => val.clone(),
            None => member_of_bound(var_name, key, row),
        });
    }
    eval_property_path(base, key, row, env, true)
}

/// [`eval_property`] for a row already found to have no column of the whole
/// path `base.key`: what a shorter path of it, or its variable, is bound to
/// may still hold it.
pub(super) fn eval_property_without_column(
    base: &Expr,
    key: &str,
    row: &Row,
    env: &Declared<'_>,
) -> Result<Value, EvalError> {
    if let Expr::Variable(var_name) = base {
        return Ok(member_of_bound(var_name, key, row));
    }
    eval_property_path(base, key, row, env, false)
}

/// `key` of the map or document bound to `variable`; NULL when neither is.
fn member_of_bound(variable: &str, key: &str, row: &Row) -> Value {
    match row.get(variable) {
        Some(Value::Document(doc)) => rmpv_to_value(
            &coordinode_core::graph::document::extract_at_path(doc, &[key]),
        ),
        Some(Value::Map(map)) => map.get(key).cloned().unwrap_or(Value::Null),
        _ => Value::Null,
    }
}

/// `base.key` for a `base` that is no plain variable, out of what the row
/// binds along the path, the longest binding first. The column of the whole
/// path is looked up only if `own_column`: otherwise the caller did, and the
/// row has none.
fn eval_property_path(
    base: &Expr,
    key: &str,
    row: &Row,
    env: &Declared<'_>,
    own_column: bool,
) -> Result<Value, EvalError> {
    if let Some((var_name, full_path)) = collect_property_path(base, key) {
        let longest = full_path.len() - usize::from(!own_column);
        for split in (0..=longest).rev() {
            let row_key = if split == 0 {
                var_name.clone()
            } else {
                format!("{var_name}.{}", full_path[..split].join("."))
            };
            if let Some(val) = row.get(&row_key) {
                let remaining = &full_path[split..];
                if remaining.is_empty() {
                    return Ok(val.clone());
                }
                match val {
                    Value::Document(doc) => {
                        let path_refs: Vec<&str> = remaining.iter().map(String::as_str).collect();
                        let extracted =
                            coordinode_core::graph::document::extract_at_path(doc, &path_refs);
                        return Ok(rmpv_to_value(&extracted));
                    }
                    Value::Map(map) if remaining.len() == 1 => {
                        return Ok(map
                            .get(remaining[0].as_str())
                            .cloned()
                            .unwrap_or(Value::Null));
                    }
                    _ => continue,
                }
            }
        }
        Ok(Value::Null)
    } else {
        // Non-variable base (function result, etc.): evaluate then index.
        Ok(match eval_neutral_in(base, row, env)? {
            Value::Map(map) => map.get(key).cloned().unwrap_or(Value::Null),
            Value::Document(ref doc) => {
                let extracted = coordinode_core::graph::document::extract_at_path(doc, &[key]);
                rmpv_to_value(&extracted)
            }
            _ => Value::Null,
        })
    }
}

/// Collect a pure `base.key` dot-path into `(variable, path)`, or `None` if the
/// chain is not a plain variable/property chain.
fn collect_property_path(base: &Expr, outer_key: &str) -> Option<(String, Vec<String>)> {
    let mut path = vec![outer_key.to_string()];
    let mut current = base;
    loop {
        match current {
            Expr::Variable(name) => {
                path.reverse();
                return Some((name.clone(), path));
            }
            Expr::Property { base, key } => {
                path.push(key.clone());
                current = base;
            }
            _ => return None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
