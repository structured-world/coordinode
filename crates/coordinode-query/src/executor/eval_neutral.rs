//! Neutral expression evaluator.
//!
//! Evaluates the language-neutral [`plan::Expr`](crate::plan::expr::Expr) against
//! a row, mirroring the cypher evaluator's pure-row semantics but consuming the
//! dialect-independent IR. It reuses the shared value-operation layer
//! (`eval_binary_op` / `eval_unary_op` on neutral operators, the scalar-function
//! dispatch, and the value helpers), so there is one set of evaluation rules
//! regardless of which frontend produced the expression.
//!
//! A value the expression only reads is never copied, and what it makes is
//! charged to the statement's budget before it is made.
//!
//! Graph-subquery forms need the storage engine to run their embedded subplan,
//! which the environment of the evaluation has or lacks. Everything around
//! them is evaluated here either way, wherever in the expression they stand.

use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
use coordinode_core::graph::types::Value;
use coordinode_search::encrypted::{SEARCH_TOKEN_LEN, SearchToken};

use super::eval::{
    Arguments, EvalError, ReadInPlace, dispatch_scalar_function, eval_binary_op, eval_unary_op,
    reads_columns, reads_identity,
};
use super::evaluated::{
    BoundColumns, Evaluated, ListBuilder, Local, MapBuilder, Placed, Scope, list_len, lookup_bytes,
};
use super::kinds::{Kind, KindList, told_place_of, told_value_of};
use super::members::{Declared, NOTHING_DECLARED, fields_below, same_within, variable_read};
use super::row::Row;
use super::text_functions;
use crate::function::ScalarFn;
use crate::plan::expr::{Accumulated, BinOp, Elements, Expr, MapProjItem, Quantifier, StrOp};
use crate::plan::origin::Told;

/// What an expression is evaluated with beside what its scope binds: the
/// budget it charges, the definitions it compares under, and the storage, if
/// any, its subqueries and the elements of its lists are read from.
pub(crate) trait Environment<'b> {
    /// Why an evaluation is refused.
    type Refusal: From<EvalError> + From<BudgetStop>;

    fn budget(&self) -> &'b QueryBudget;

    fn declared(&self) -> Declared<'_, 'b>;

    /// What pays for telling the elements of a list apart where the plan does
    /// not; `None` when no part of one is ever read.
    fn tells_elements(&self) -> Option<&'b Arc<QueryBudget>>;

    /// The value of the subquery `expr` for `scope`.
    fn subquery<'v>(
        &mut self,
        expr: &Expr,
        scope: Scope<'_>,
    ) -> Result<Evaluated<'v, 'b>, Self::Refusal>;

    /// The columns of the node or relationship that `element`, bound to
    /// `variable`, identifies: of a temporal node in the `version` that
    /// starts there, when it was taken from a row binding one.
    fn columns_of(
        &mut self,
        variable: &str,
        element: &Value,
        version: Option<i64>,
    ) -> Result<Option<BoundColumns>, Self::Refusal>;

    /// Where the version of the temporal node `variable` binds in `scope`
    /// starts; `None` when the columns there tell of none.
    fn version_bound(
        &mut self,
        variable: &str,
        scope: Scope<'_>,
    ) -> Result<Option<i64>, Self::Refusal>;

    /// Whether the encrypted index on `property` of the label of the node
    /// `variable` binds in `scope`, which has the property, holds `token` for
    /// that node.
    fn encrypted_match(
        &mut self,
        named: (&str, &str),
        token: &SearchToken,
        scope: Scope<'_>,
    ) -> Result<bool, Self::Refusal>;
}

/// Without storage a subquery matches nothing and an element is its value.
impl<'b> Environment<'b> for Declared<'_, 'b> {
    type Refusal = EvalError;

    fn budget(&self) -> &'b QueryBudget {
        Declared::budget(self)
    }

    fn declared(&self) -> Declared<'_, 'b> {
        *self
    }

    fn tells_elements(&self) -> Option<&'b Arc<QueryBudget>> {
        None
    }

    fn subquery<'v>(&mut self, expr: &Expr, _: Scope<'_>) -> Result<Evaluated<'v, 'b>, EvalError> {
        Ok(match expr {
            Expr::ExistsSubplan(_) => Evaluated::inline(Value::Bool(false), Declared::budget(self)),
            _ => Evaluated::NULL,
        })
    }

    fn columns_of(
        &mut self,
        _: &str,
        _: &Value,
        _: Option<i64>,
    ) -> Result<Option<BoundColumns>, EvalError> {
        Ok(None)
    }

    fn version_bound(&mut self, _: &str, _: Scope<'_>) -> Result<Option<i64>, EvalError> {
        Ok(None)
    }

    fn encrypted_match(
        &mut self,
        _: (&str, &str),
        _: &SearchToken,
        _: Scope<'_>,
    ) -> Result<bool, EvalError> {
        Err(EvalError::EncryptedMatchUnanswered)
    }
}

/// Reads the columns of what `local` identifies, before a part of it is
/// asked for: an element nobody asks that of costs no read.
pub(crate) fn read_element<'b, E: Environment<'b>>(
    variable: &str,
    local: Option<&Local<'_>>,
    env: &mut E,
) -> Result<(), E::Refusal> {
    if let Some(local) = local.filter(|local| local.unread()) {
        let version = local.found().and_then(Kind::version);
        local.keep_columns(env.columns_of(variable, local.value(), version)?);
    }
    Ok(())
}

/// `left = right` or `left <> right` where one side reads a document
/// property declaring unordered members: both values compared under that
/// declaration. `None` for any other operator or operand, a NULL included,
/// which the ordinary evaluation answers.
fn equality_under_declaration(
    left: &Expr,
    op: BinOp,
    right: &Expr,
    left_value: &Value,
    right_value: &Value,
    scope: Scope<'_>,
    env: &Declared<'_, '_>,
) -> Result<Option<Value>, EvalError> {
    let negated = match op {
        BinOp::Eq => false,
        BinOp::Neq => true,
        _ => return Ok(None),
    };
    Ok(env
        .equality(left, right, left_value, right_value, scope)?
        .map(|same| Value::Bool(same != negated)))
}

/// `read = constant` or `read <> constant`, either way round, where the
/// constant is a document written in the statement and the other side reads
/// a variable or its property: when the read is of a property declaring
/// unordered members the constant is prepared once for the statement.
/// `None` for any other comparison, which the ordinary evaluation answers.
fn constant_comparison<'b, E: Environment<'b>>(
    left: &Expr,
    op: BinOp,
    right: &Expr,
    scope: Scope<'_>,
    env: &mut E,
) -> Result<Option<Value>, E::Refusal> {
    let negated = match op {
        BinOp::Eq => false,
        BinOp::Neq => true,
        _ => return Ok(None),
    };
    if !env.declared().follows_definitions() {
        return Ok(None);
    }
    let (read, constant, constant_first) = match (left, right) {
        (Expr::Literal(constant), read) => (read, constant, true),
        (read, Expr::Literal(constant)) => (read, constant, false),
        _ => return Ok(None),
    };
    if !super::members::structured(constant) || variable_read(read).is_none() {
        return Ok(None);
    }
    let value = value_of(read, scope, env)?;
    let value = value.as_value();
    // The constant's place in the plan names it for the statement.
    let slot = core::ptr::from_ref(constant) as usize;
    let declared = env.declared();
    Ok(Some(
        match declared.equals_constant(read, value, slot, constant, scope)? {
            Some(same) => Value::Bool(same != negated),
            None if constant_first => eval_binary_op(constant, op, value, declared.budget())?,
            None => eval_binary_op(value, op, constant, declared.budget())?,
        },
    ))
}

/// Evaluate a neutral expression against a row (pure, no storage access),
/// outside any statement's budget.
pub fn eval_neutral(expr: &Expr, row: &Row) -> Result<Value, EvalError> {
    let scope = Scope::from(row);
    // What most callers read needs no budget to be copied out.
    match expr {
        Expr::Literal(value) => return Ok(value.clone()),
        Expr::Variable(name) => return Ok(row.get(name).cloned().unwrap_or(Value::Null)),
        Expr::Property { base, key } => {
            if let Expr::Variable(variable) = base.as_ref() {
                return Ok(scope.read_path(variable, &[key]).to_value());
            }
        }
        _ => {}
    }
    let budget = QueryBudget::new(u64::MAX);
    eval_neutral_in(expr, row, &Declared::nothing(&budget))
}

/// [`eval_neutral`] under the definitions `env` holds, where a comparison of a
/// document property follows what the property declares, and on its budget.
/// What pays for the value ends with the call: its keeper charges it anew.
pub fn eval_neutral_in(expr: &Expr, row: &Row, env: &Declared<'_, '_>) -> Result<Value, EvalError> {
    let mut paid = env.budget().empty_charge();
    evaluate(expr, row.into(), env)?.into_value(&mut paid)
}

/// The value of `expr` over what `scope` binds, under the definitions and on
/// the budget of `env`, without storage.
pub(crate) fn evaluate<'v, 'b>(
    expr: &'v Expr,
    scope: Scope<'v>,
    env: &Declared<'_, 'b>,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let mut env = *env;
    value_of(expr, scope, &mut env)
}

/// The value of `expr` over what `scope` binds, with what `env` has.
pub(crate) fn value_of<'v, 'b, E: Environment<'b>>(
    expr: &'v Expr,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let budget = env.budget();
    let inline = |value| Ok(Evaluated::inline(value, budget));
    match expr {
        Expr::Literal(value) => Ok(Evaluated::Borrowed(value)),
        Expr::Variable(name) => Ok(Evaluated::read(scope.get(name))),
        Expr::Property { base, key } => property_of(base, key, scope, env),
        Expr::Binary { left, op, right } => {
            if let Some(value) = constant_comparison(left, *op, right, scope, env)? {
                return inline(value);
            }
            let lv = value_of(left, scope, env)?;
            // An operand that decides AND or OR leaves the other unevaluated.
            // A NULL one does not (three-valued logic).
            match (op, lv.as_value()) {
                (BinOp::And, Value::Bool(false)) => return inline(Value::Bool(false)),
                (BinOp::Or, Value::Bool(true)) => return inline(Value::Bool(true)),
                _ => {}
            }
            let rv = value_of(right, scope, env)?;
            let (l, r) = (lv.as_value(), rv.as_value());
            match equality_under_declaration(left, *op, right, l, r, scope, &env.declared())? {
                Some(value) => inline(value),
                None => Ok(binary(lv, *op, rv, budget)?),
            }
        }
        Expr::Unary { op, operand } => inline(eval_unary_op(
            *op,
            value_of(operand, scope, env)?.as_value(),
        )?),
        Expr::Call { name, args, .. } => call(name, args, scope, env),
        Expr::List(items) => {
            let mut list = ListBuilder::with_slots(items.len(), budget)?;
            for item in items {
                list.push(value_of(item, scope, env)?)?;
            }
            Ok(list.finish())
        }
        Expr::Map(entries) => {
            let mut map = MapBuilder::new(budget);
            for (key, value) in entries {
                map.put(key, value_of(value, scope, env)?)?;
            }
            Ok(map.finish())
        }
        Expr::MapProjection { base, items } => {
            let mut map = MapBuilder::new(budget);
            for item in items {
                match item {
                    MapProjItem::Property(key) => {
                        map.put(key, property_of(base, key, scope, env)?)?;
                    }
                    MapProjItem::Computed(alias, value) => {
                        map.put(alias, value_of(value, scope, env)?)?;
                    }
                }
            }
            Ok(map.finish())
        }
        Expr::In { item, list } => {
            let sought = value_of(item, scope, env)?;
            let list = place_of(list, scope, env)?;
            let Some(count) = list.list_len() else {
                return Ok(Evaluated::NULL);
            };
            let sought = sought.as_value();
            let mut found = false;
            let mut work = BatchedWork::new(budget);
            for at in 0..count {
                work.add(1)?;
                found = match list.text_at(at) {
                    // Only a text equals a text: compared without a copy.
                    Some(text) => sought.as_str() == Some(text),
                    None => {
                        let item = list.read_element(at, &mut work)?;
                        same_within(item.as_value(), sought, NOTHING_DECLARED, budget)?
                    }
                };
                if found {
                    break;
                }
            }
            work.hand_over()?;
            inline(Value::Bool(found))
        }
        Expr::IsNull { operand, negated } => {
            let is_null = value_of(operand, scope, env)?.as_value().is_null();
            inline(Value::Bool(is_null != *negated))
        }
        Expr::IsTyped {
            operand,
            type_name,
            negated,
        } => {
            let typed = place_of(operand, scope, env)?.of_its_type(budget)?;
            let is_typed = is_of_type(typed.as_value(), type_name);
            inline(Value::Bool(is_typed != *negated))
        }
        Expr::StringMatch { value, op, pattern } => {
            let text = value_of(value, scope, env)?;
            let given = value_of(pattern, scope, env)?;
            let (Some(text), Some(given)) = (text.as_value().as_str(), given.as_value().as_str())
            else {
                return Ok(Evaluated::NULL);
            };
            inline(Value::Bool(match op {
                StrOp::StartsWith => text.starts_with(given),
                StrOp::EndsWith => text.ends_with(given),
                StrOp::Contains => text.contains(given),
                StrOp::Regex => {
                    // A constant's place in the plan names it for the statement.
                    let slot = matches!(**pattern, Expr::Literal(_))
                        .then(|| core::ptr::from_ref(&**pattern) as usize);
                    env.declared().covered_by(text, given, slot)?
                }
            }))
        }
        Expr::Case {
            operand,
            branches,
            otherwise,
        } => case(
            operand.as_deref(),
            branches,
            otherwise.as_deref(),
            scope,
            env,
        ),
        Expr::Subscript { .. } => Ok(place_of(expr, scope, env)?.evaluated(budget)?),
        Expr::Slice { base, start, end } => {
            let list = place_of(base, scope, env)?;
            let Some(len) = list.list_len() else {
                return Ok(Evaluated::NULL);
            };
            let (from, to) = slice_bounds((start.as_deref(), end.as_deref()), len, scope, env)?;
            Ok(list.slice(from, to, budget)?)
        }
        Expr::ListComprehension {
            var,
            list,
            filter,
            map,
            elements,
        } => {
            let list = listed(list, elements, scope, env)?;
            let mapped = Mapped {
                filter: filter.as_deref(),
                map: map.as_deref(),
                told: None,
            };
            comprehension((var, elements), list, mapped, scope, env)
        }
        Expr::ListQuantifier {
            kind,
            var,
            list,
            predicate,
            elements,
        } => {
            let list = listed(list, elements, scope, env)?;
            let holds = quantified(*kind, (var, elements), list, predicate, scope, env)?;
            inline(holds.map_or(Value::Null, Value::Bool))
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
            let parts = Reduction {
                acc,
                init,
                var,
                list,
                step,
                elements,
                accumulated: accumulated.as_deref(),
            };
            Ok(reduction(parts, scope, env)?.0)
        }
        Expr::ExistsSubplan(_)
        | Expr::CountSubplan(_)
        | Expr::CollectSubplan { .. }
        | Expr::PatternComprehension { .. } => env.subquery(expr, scope),
        // Parameters are substituted before execution; unresolved → Null.
        Expr::Parameter(_) | Expr::Star => Ok(Evaluated::NULL),
    }
}

/// `left op right`. The result of `+` on strings or lists is charged before
/// it is made; every other operator's answer allocates nothing, and what
/// comparing two documents takes is given back with it.
pub(crate) fn binary<'v, 'b>(
    left: Evaluated<'_, 'b>,
    op: BinOp,
    right: Evaluated<'_, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    match (op, left.as_value(), right.as_value()) {
        (BinOp::Add, Value::String(a), Value::String(b)) => Ok(Evaluated::joined(a, b, budget)?),
        // List concatenation / append / prepend (Cypher `+`).
        (BinOp::Add, l, r) if list_len(l).is_some() || list_len(r).is_some() => {
            // How many elements a side adds to a list.
            let adds = |side| list_len(side).unwrap_or(1);
            let mut list = ListBuilder::with_slots(adds(l) + adds(r), budget)?;
            list.append(left)?;
            list.append(right)?;
            Ok(list.finish())
        }
        (_, l, r) => Ok(Evaluated::inline(eval_binary_op(l, op, r, budget)?, budget)),
    }
}

/// `name(args)`.
fn call<'v, 'b, E: Environment<'b>>(
    function_name: &str,
    args: &'v [Expr],
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let function = ScalarFn::resolve(function_name);
    if let (Some(read), [argument]) = (function.and_then(ReadInPlace::by), args) {
        let argument = place_of(argument, scope, env)?;
        return Ok(read.of(argument, env.budget())?);
    }
    called((function_name, function), args, scope, env, |arg, env| {
        value_of(arg, scope, env)
    })
}

/// [`call`] of the function resolved with its name, each argument, in order,
/// as `given` evaluates it.
pub(crate) fn called<'v, 'b, E: Environment<'b>>(
    (function_name, function): (&str, Option<ScalarFn>),
    args: &'v [Expr],
    scope: Scope<'v>,
    env: &mut E,
    mut given: impl FnMut(&'v Expr, &mut E) -> Result<Evaluated<'v, 'b>, E::Refusal>,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let budget = env.budget();
    if let (Some(ScalarFn::Split), [original, delimiters]) = (function, args) {
        let original = given(original, env)?;
        // A list of them is read where it stands.
        let delimiters = place_of(delimiters, scope, env)?;
        return Ok(text_functions::split(original, &delimiters, budget)?);
    }
    if function == Some(ScalarFn::EncryptedMatch) {
        return encrypted_match(args, scope, env, given);
    }
    let mut evaluated = Arguments::new();
    // Held until the call is over; more arguments than fit on the stack are
    // as many as the statement writes out.
    let mut paid = budget.empty_charge();
    if args.len() > evaluated.inline_size() {
        paid.grow((args.len() * core::mem::size_of::<Evaluated<'_, '_>>()) as u64)?;
        evaluated.reserve_exact(args.len());
    }
    for arg in args {
        evaluated.push(given(arg, env)?);
    }
    let first_arg_var = match args.first() {
        Some(Expr::Variable(name)) => {
            // Only a function of an entity asks for its columns, and one of
            // which relationship it is has them from the element.
            let local = scope.local_entry(name).filter(|local| local.unread());
            if local.is_some() && reads_columns(function_name) && !reads_identity(function_name) {
                read_element(name, local, env)?;
            }
            Some(name.as_str())
        }
        _ => None,
    };
    Ok(dispatch_scalar_function(
        (function_name, function),
        evaluated,
        first_arg_var,
        scope,
        budget,
    )?)
}

/// `encrypted_match(variable.property, token)`: whether the index holds the
/// token for the node; NULL for a node without the value or a NULL token.
fn encrypted_match<'v, 'b, E: Environment<'b>>(
    args: &'v [Expr],
    scope: Scope<'v>,
    env: &mut E,
    mut given: impl FnMut(&'v Expr, &mut E) -> Result<Evaluated<'v, 'b>, E::Refusal>,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let [field, token] = args else {
        return Err(EvalError::EncryptedMatchShape.into());
    };
    let named = variable_property(field).ok_or(EvalError::EncryptedMatchShape)?;
    let value = given(field, env)?;
    let Some(token) = search_token(given(token, env)?.as_value())? else {
        return Ok(Evaluated::NULL);
    };
    if value.as_value().is_null() {
        return Ok(Evaluated::NULL);
    }
    let matches = env.encrypted_match(named, &token, scope)?;
    Ok(Evaluated::inline(Value::Bool(matches), env.budget()))
}

/// The variable and the property of `variable.property`.
pub(crate) fn variable_property(expr: &Expr) -> Option<(&str, &str)> {
    let Expr::Property { base, key } = expr else {
        return None;
    };
    match base.as_ref() {
        Expr::Variable(variable) => Some((variable, key)),
        _ => None,
    }
}

/// The search token `value` is: its 32 bytes, as they are or in hexadecimal.
/// `None` for NULL.
pub(crate) fn search_token(value: &Value) -> Result<Option<SearchToken>, EvalError> {
    let token = match value {
        Value::Null => return Ok(None),
        Value::Binary(bytes) => SearchToken::from_bytes(bytes),
        // Digits alone are a token in hexadecimal, whatever their number: one
        // cut in half is not 32 bytes of text.
        Value::String(text) if text.bytes().all(|digit| digit.is_ascii_hexdigit()) => {
            token_of_digits(text.as_bytes())
        }
        Value::String(text) => SearchToken::from_bytes(text.as_bytes()),
        _ => None,
    };
    token.map(Some).ok_or(EvalError::EncryptedMatchToken)
}

fn token_of_digits(digits: &[u8]) -> Option<SearchToken> {
    let (pairs, []) = digits.as_chunks::<2>() else {
        return None;
    };
    let pairs: &[[u8; 2]; SEARCH_TOKEN_LEN] = pairs.try_into().ok()?;
    let mut bytes = [0; SEARCH_TOKEN_LEN];
    for (byte, [high, low]) in bytes.iter_mut().zip(pairs) {
        let digit = |digit: u8| char::from(digit).to_digit(16);
        *byte = u8::try_from((digit(*high)? << 4) | digit(*low)?).ok()?;
    }
    SearchToken::from_bytes(&bytes)
}

/// `CASE [operand] WHEN .. THEN .. [ELSE otherwise] END`: the first branch
/// taken, the later ones never evaluated.
fn case<'v, 'b, E: Environment<'b>>(
    operand: Option<&'v Expr>,
    branches: &'v [(Expr, Expr)],
    otherwise: Option<&'v Expr>,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    match taken(operand, branches, scope, env)? {
        Some(at) => value_of(&branches[at].1, scope, env),
        None => otherwise.map_or(Ok(Evaluated::NULL), |otherwise| {
            value_of(otherwise, scope, env)
        }),
    }
}

/// Which of the `branches` of a CASE is taken.
pub(crate) fn taken<'b, E: Environment<'b>>(
    operand: Option<&Expr>,
    branches: &[(Expr, Expr)],
    scope: Scope<'_>,
    env: &mut E,
) -> Result<Option<usize>, E::Refusal> {
    // Without an operand a branch is taken when it is true.
    let sought = match operand {
        Some(operand) => value_of(operand, scope, env)?,
        None => Evaluated::Borrowed(&Value::Bool(true)),
    };
    for (at, (when, _)) in branches.iter().enumerate() {
        let when = value_of(when, scope, env)?;
        if same_within(
            sought.as_value(),
            when.as_value(),
            NOTHING_DECLARED,
            env.budget(),
        )? {
            return Ok(Some(at));
        }
    }
    Ok(None)
}

/// The `list` a variable is bound to the elements of, left where it stands,
/// with the kinds of those where the plan leaves them to be found and `env`
/// reads parts of them.
pub(crate) fn listed<'v, 'b, E: Environment<'b>>(
    list: &'v Expr,
    elements: &Elements,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<(Placed<'v, 'b>, Option<Kind>), E::Refusal> {
    match (elements.list.as_deref(), env.tells_elements()) {
        (Some(told), Some(budget)) => {
            let (list, kind) = told_place_of(list, told, scope, env, budget)?;
            Ok((list, Some(kind)))
        }
        _ => Ok((place_of(list, scope, env)?, None)),
    }
}

/// `reduce(acc = init, var IN list | step)`.
pub(crate) struct Reduction<'v> {
    pub(crate) acc: &'v str,
    pub(crate) init: &'v Expr,
    pub(crate) var: &'v str,
    pub(crate) list: &'v Expr,
    pub(crate) step: &'v Expr,
    pub(crate) elements: &'v Elements,
    pub(crate) accumulated: Option<&'v Accumulated>,
}

/// The value `parts` reduce to, with its kind where each step tells it anew.
pub(crate) fn reduction<'v, 'b, E: Environment<'b>>(
    parts: Reduction<'v>,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<(Evaluated<'v, 'b>, Option<Kind>), E::Refusal> {
    let Reduction {
        acc,
        var,
        step,
        elements,
        ..
    } = parts;
    let told = parts.accumulated.zip(env.tells_elements());
    let (mut reduced, mut kind) = match told {
        Some((told, budget)) => {
            let (start, kind) = told_value_of(parts.init, &told.init, scope, env, budget)?;
            (start, Some(kind))
        }
        None => (value_of(parts.init, scope, env)?, None),
    };
    let (list, of_list) = listed(parts.list, elements, scope, env)?;
    let count = match list.list_len() {
        Some(count) => count,
        None if list.is_null() => return Ok((Evaluated::NULL, None)),
        None => return Ok((reduced, kind)),
    };
    let mut work = BatchedWork::new(env.budget());
    for at in 0..count {
        work.add(1)?;
        let next = {
            let item = list.read_element(at, &mut work)?;
            let so_far = match (&kind, told) {
                (Some(kind), Some((told, _))) => scope.bind_accumulated(
                    acc,
                    reduced.as_value(),
                    kind.clone(),
                    told.asked_by_subquery,
                ),
                _ => scope.bind(acc, reduced.as_value()),
            };
            let outer = scope.within(&so_far);
            let found = of_list.as_ref().map(|kind| kind.element(at));
            let element = outer.bind_element(var, item.as_value(), elements, found);
            let inner = outer.within(&element);
            let next = match told {
                Some((told, budget)) => {
                    let (next, found) = told_value_of(step, &told.step, inner, env, budget)?;
                    kind = Some(found);
                    next
                }
                None => value_of(step, inner, env)?,
            };
            match next {
                // The step kept what was reduced so far.
                Evaluated::Borrowed(kept) if core::ptr::eq(kept, reduced.as_value()) => None,
                next => Some(next.into_owned(env.budget())?),
            }
        };
        if let Some(next) = next {
            reduced = next;
        }
    }
    work.finish()?;
    Ok((reduced, kind))
}

/// Whether `value` is of the type a statement names, in any case. A name no
/// type has matches nothing.
fn is_of_type(value: &Value, type_name: &str) -> bool {
    let named = |names: &[&str]| {
        names
            .iter()
            .any(|name| type_name.eq_ignore_ascii_case(name))
    };
    match value {
        Value::Int(_) => named(&["INTEGER", "INT", "NUMBER"]),
        Value::Float(_) => named(&["FLOAT", "NUMBER"]),
        Value::String(_) => named(&["STRING"]),
        Value::Bool(_) => named(&["BOOLEAN", "BOOL"]),
        Value::Null => named(&["NULL", "NOTHING"]),
        Value::Array(_) | Value::Document(rmpv::Value::Array(_)) => named(&["LIST"]),
        Value::Map(_) | Value::Document(_) => named(&["MAP"]),
        _ => false,
    }
}

/// Where `index` falls in a list of `len`, a negative one counted from the
/// end; `None` before its start.
pub(crate) fn from_either_end(index: i64, len: usize) -> Option<usize> {
    // A list in memory is shorter than i64::MAX, and a sum of a length and a
    // negative index stays in range.
    let at = if index < 0 { len as i64 + index } else { index };
    usize::try_from(at).ok()
}

/// The places `[start..end]` takes out of a list of `len`: from the first of
/// the two to before the second, both within it.
pub(crate) fn slice_bounds<'b, E: Environment<'b>>(
    (start, end): (Option<&Expr>, Option<&Expr>),
    len: usize,
    scope: Scope<'_>,
    env: &mut E,
) -> Result<(usize, usize), E::Refusal> {
    let from = slice_bound(start, 0, len, scope, env)?;
    let to = slice_bound(end, len, len, scope, env)?;
    Ok((from, to.max(from)))
}

/// Where a slice's `bound` falls in a list of `len`, a negative one counted
/// from the end; `default` when it is absent or not an integer.
fn slice_bound<'b, E: Environment<'b>>(
    bound: Option<&Expr>,
    default: usize,
    len: usize,
    scope: Scope<'_>,
    env: &mut E,
) -> Result<usize, E::Refusal> {
    let Some(bound) = bound else {
        return Ok(default);
    };
    Ok(match value_of(bound, scope, env)?.as_value() {
        Value::Int(index) => from_either_end(*index, len).unwrap_or(0).min(len),
        _ => default,
    })
}

/// What a comprehension makes of the elements of its list.
pub(crate) struct Mapped<'e, 'k, 'b> {
    pub(crate) filter: Option<&'e Expr>,
    pub(crate) map: Option<&'e Expr>,
    /// Where the kinds of what it makes go, when they are asked for, with
    /// what the plan tells of `map` and what pays for finding them.
    pub(crate) told: Option<(&'k Told, &'k mut KindList, &'b Arc<QueryBudget>)>,
}

/// `[var IN list WHERE filter | map]`: the elements `filter` keeps, each as
/// `map` makes it. NULL when `list` is not one.
pub(crate) fn comprehension<'v, 'b, E: Environment<'b>>(
    (var, elements): (&str, &Elements),
    (mut list, of_list): (Placed<'v, 'b>, Option<Kind>),
    mapped: Mapped<'_, '_, 'b>,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let Mapped {
        filter,
        map,
        mut told,
    } = mapped;
    let Some(count) = list.list_len() else {
        return Ok(Evaluated::NULL);
    };
    let mut out = match filter {
        None => ListBuilder::with_slots(count, env.budget())?,
        Some(_) => ListBuilder::new(env.budget()),
    };
    let mut work = BatchedWork::new(env.budget());
    for at in 0..count {
        work.add(1)?;
        // Out of a made list the element moves, so it is never held twice.
        let item = list.take_element(at, &mut work)?;
        let found = of_list.as_ref().map(|kind| kind.element(at));
        let bound = scope.bind_element(var, item.as_value(), elements, found);
        let inner = scope.within(&bound);
        if let Some(filter) = filter
            && !matches!(value_of(filter, inner, env)?.as_value(), Value::Bool(true))
        {
            continue;
        }
        match (map, &mut told) {
            (Some(map), None) => out.push(value_of(map, inner, env)?)?,
            (Some(map), Some((told, kinds, budget))) => {
                let (made, kind) = told_value_of(map, told, inner, env, budget)?;
                out.push(made)?;
                kinds.push(kind, 1)?;
            }
            (None, told) => {
                if let Some((_, kinds, _)) = told {
                    kinds.push(bound.found().cloned().unwrap_or(Kind::VALUE), 1)?;
                }
                out.push(item)?;
            }
        }
    }
    work.finish()?;
    Ok(out.finish())
}

/// `all/any/none/single(var IN list WHERE predicate)`; `None` when `list` is
/// not one.
fn quantified<'b, E: Environment<'b>>(
    kind: Quantifier,
    (var, elements): (&str, &Elements),
    (list, of_list): (Placed<'_, 'b>, Option<Kind>),
    predicate: &Expr,
    scope: Scope<'_>,
    env: &mut E,
) -> Result<Option<bool>, E::Refusal> {
    let Some(count) = list.list_len() else {
        return Ok(None);
    };
    let mut work = BatchedWork::new(env.budget());
    let mut true_count = 0usize;
    for at in 0..count {
        work.add(1)?;
        let item = list.read_element(at, &mut work)?;
        let found = of_list.as_ref().map(|kind| kind.element(at));
        let bound = scope.bind_element(var, item.as_value(), elements, found);
        let verdict = value_of(predicate, scope.within(&bound), env)?;
        let holds = matches!(verdict.as_value(), Value::Bool(true));
        true_count += usize::from(holds);
        // The elements after one that decides are not read.
        let decided = match kind {
            Quantifier::All => !holds,
            Quantifier::Any | Quantifier::None => holds,
            Quantifier::Single => true_count > 1,
        };
        if decided {
            break;
        }
    }
    work.finish()?;
    Ok(Some(match kind {
        Quantifier::All => true_count == count,
        Quantifier::Any => true_count > 0,
        Quantifier::None => true_count == 0,
        Quantifier::Single => true_count == 1,
    }))
}

/// `base.key`: a column, or a part of a document or map one holds, when
/// `base` is a variable or a path from one; the entry of the value `base`
/// evaluates to otherwise.
pub(crate) fn property_of<'v, 'b, E: Environment<'b>>(
    base: &'v Expr,
    key: &'v str,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Evaluated<'v, 'b>, E::Refusal> {
    let budget = env.budget();
    Ok(place_of_property(base, key, scope, env)?.evaluated(budget)?)
}

/// [`value_of`] with the value left where it stands, for a caller that keeps
/// a part of it, or none.
pub(crate) fn place_of<'v, 'b, E: Environment<'b>>(
    expr: &'v Expr,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Placed<'v, 'b>, E::Refusal> {
    match expr {
        Expr::Property { base, key } => place_of_property(base, key, scope, env),
        Expr::Subscript { base, index } => {
            let base = place_of(base, scope, env)?;
            let index = value_of(index, scope, env)?;
            Ok(base.element(index.as_value())?)
        }
        _ => Ok(Placed::Value(value_of(expr, scope, env)?)),
    }
}

/// [`property_of`] left where it stands.
fn place_of_property<'v, 'b, E: Environment<'b>>(
    base: &'v Expr,
    key: &'v str,
    scope: Scope<'v>,
    env: &mut E,
) -> Result<Placed<'v, 'b>, E::Refusal> {
    if let Expr::Variable(variable) = base {
        // The common read: one field, found without naming anything.
        read_element(variable, scope.local_entry(variable), env)?;
        return Ok(scope.read_path(variable, &[key]).into());
    }
    // Pays for naming what is read, until it is found.
    let mut looked_up = env.budget().empty_charge();
    let (read, fields) = fields_below(base, key, &mut looked_up)?;
    if let Expr::Variable(variable) = read {
        read_element(variable, scope.local_entry(variable), env)?;
        looked_up.grow(lookup_bytes(variable, &fields))?;
        return Ok(scope.read_path(variable, &fields).into());
    }
    let mut placed = place_of(read, scope, env)?;
    for field in fields {
        placed = placed.entry(field)?;
    }
    Ok(placed)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
