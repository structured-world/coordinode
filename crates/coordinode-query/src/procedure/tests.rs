use super::*;
use coordinode_core::budget::QueryBudget;

fn slow_queries() -> ProcedureSignature {
    ProcedureSignature::new("db.test.slow", ProcedureMode::Read, "test")
        .input(FieldSignature::new("limit", ValueType::Integer).with_default(Value::Int(20)))
        .input(FieldSignature::new("ratio", ValueType::Float).with_default(Value::Float(0.5)))
        .output("query", ValueType::String)
        .output("count", ValueType::Integer)
}

fn required() -> ProcedureSignature {
    ProcedureSignature::new("db.test.required", ProcedureMode::Write, "test").input(
        FieldSignature::new("ids", ValueType::List(Box::new(ValueType::Integer))),
    )
}

/// `given` bound to `signature` with room for all of it.
fn bound(signature: &ProcedureSignature, given: &[Value]) -> Result<Vec<Value>, ProcedureError> {
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let bound = bind_arguments(
        signature,
        given.len(),
        |at| Ok(Evaluated::Borrowed(&given[at])),
        &mut paid,
    )
    .map_err(refusal)?;
    let beyond: u64 = bound.iter().map(beyond_slot).sum();
    assert_eq!(paid.bytes(), slots_bytes(signature.inputs.len()) + beyond);
    Ok(bound)
}

/// The output columns bound, each as its place, its variable and whether it
/// takes its value.
fn yielded<'y>(
    signature: &'y ProcedureSignature,
    yields: Option<&'y [YieldColumn]>,
    standalone: bool,
) -> Result<Vec<(usize, &'y str, bool)>, ProcedureError> {
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let bindings = bind_yields(signature, yields, standalone, &mut paid).map_err(refusal)?;
    let held = bindings.capacity() * core::mem::size_of::<YieldBinding<'_>>();
    assert_eq!(paid.bytes(), held as u64);
    Ok(bindings
        .iter()
        .map(|binding| (binding.at, binding.variable, binding.takes))
        .collect())
}

/// The procedure's own refusal in `error`.
fn refusal(error: ExecutionError) -> ProcedureError {
    match error {
        ExecutionError::Procedure(refused) => refused,
        other => panic!("not a procedure's refusal: {other}"),
    }
}

/// The listed signature spells inputs with defaults, types and outputs.
#[test]
fn signature_renders_inputs_defaults_and_outputs() {
    assert_eq!(
        slow_queries().to_string(),
        "db.test.slow(limit = 20 :: INTEGER, ratio = 0.5 :: FLOAT) :: \
         (query :: STRING, count :: INTEGER)"
    );
    assert_eq!(
        required().to_string(),
        "db.test.required(ids :: LIST<INTEGER>) :: VOID"
    );
}

/// Omitted trailing arguments take their defaults.
#[test]
fn missing_arguments_with_defaults_are_filled() {
    let bound = bound(&slow_queries(), &[Value::Int(5)]).unwrap();
    assert_eq!(bound, vec![Value::Int(5), Value::Float(0.5)]);
}

/// An integer passed for a FLOAT input is widened.
#[test]
fn integers_widen_to_float_inputs() {
    let bound = bound(&slow_queries(), &[Value::Int(5), Value::Int(1)]).unwrap();
    assert_eq!(bound, vec![Value::Int(5), Value::Float(1.0)]);
}

/// A surplus argument is refused, with the counts.
#[test]
fn surplus_arguments_are_refused() {
    let given = [Value::Int(1), Value::Int(2), Value::Int(3)];
    let err = bound(&slow_queries(), &given).unwrap_err();
    assert_eq!(
        err,
        ProcedureError::TooManyArguments {
            procedure: "db.test.slow".into(),
            declared: 2,
            given: 3,
        }
    );
}

/// A required argument left out is refused by name.
#[test]
fn missing_required_argument_is_refused() {
    let err = bound(&required(), &[]).unwrap_err();
    assert!(matches!(
        err,
        ProcedureError::MissingArgument { ref argument, .. } if argument == "ids"
    ));
}

/// A value of the wrong type is refused, naming both types; inside a list
/// every element is checked.
#[test]
fn wrong_types_are_refused() {
    let err = bound(&slow_queries(), &[Value::String("ten".into())]).unwrap_err();
    assert_eq!(
        err,
        ProcedureError::ArgumentType {
            procedure: "db.test.slow".into(),
            argument: "limit".into(),
            expected: "INTEGER".into(),
            found: "STRING".into(),
        }
    );
    let mixed = Value::Array(vec![Value::Int(1), Value::String("x".into())]);
    let err = bound(&required(), &[mixed]).unwrap_err();
    assert!(
        matches!(err, ProcedureError::ArgumentType { ref expected, .. } if expected == "LIST<INTEGER>")
    );
}

/// NULL fits any declared type; the procedure decides what it means.
#[test]
fn null_fits_any_type() {
    let bound = bound(&slow_queries(), &[Value::Null, Value::Null]).unwrap();
    assert_eq!(bound, vec![Value::Null, Value::Null]);
}

/// An argument there is no room for refuses the call before it is copied.
#[test]
fn an_argument_past_the_budget_is_refused() {
    let signature = ProcedureSignature::new("db.test.echo", ProcedureMode::Read, "test")
        .input(FieldSignature::new("value", ValueType::Any));
    let value = Value::String("x".repeat(4096));
    let budget = QueryBudget::new(4096);
    let mut paid = budget.empty_charge();
    let refused = bind_arguments(
        &signature,
        1,
        |_| Ok(Evaluated::Borrowed(&value)),
        &mut paid,
    );
    assert!(matches!(
        refused,
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
    assert!(budget.memory_peak() < 4096, "nothing was charged for it");
}

/// What returned rows take is refused when a `u64` does not count it, by the
/// rows alone or by what their values hold, and is never a wrapped number.
#[test]
fn rows_beyond_a_u64_have_no_size() {
    let row = |width: u64| 24 + width * core::mem::size_of::<Value>() as u64;
    assert_eq!(rows_bytes(0, 2, u64::MAX - row(2)), Some(0));
    assert_eq!(rows_bytes(3, 2, 5), Some(3 * (row(2) + 5)));
    assert_eq!(rows_bytes(1, 0, 0), Some(row(0)));
    assert_eq!(rows_bytes(1 << 61, 2, 0), None);
    assert_eq!(rows_bytes(2, 2, u64::MAX / 2), None);
    assert_eq!(rows_bytes(1, 2, u64::MAX), None);
}

/// YIELD resolves columns to positions and binds aliases.
#[test]
fn yields_resolve_columns_and_aliases() {
    let yields = [
        YieldColumn {
            column: "count".into(),
            variable: "c".into(),
            asked: false,
            changed: false,
            told: false,
        },
        YieldColumn {
            column: "query".into(),
            variable: "query".into(),
            asked: false,
            changed: false,
            told: false,
        },
    ];
    let signature = slow_queries();
    let bound = yielded(&signature, Some(&yields), false).unwrap();
    assert_eq!(bound, [(1, "c", true), (0, "query", true)]);
}

/// A column yielded twice gives its value to the last variable; the earlier
/// ones copy it.
#[test]
fn only_the_last_binding_of_a_column_takes_it() {
    let yields =
        [("query", "a"), ("count", "n"), ("query", "b")].map(|(column, variable)| YieldColumn {
            column: column.into(),
            variable: variable.into(),
            asked: false,
            changed: false,
            told: false,
        });
    let signature = slow_queries();
    let bound = yielded(&signature, Some(&yields), false).unwrap();
    assert_eq!(bound, [(0, "a", false), (1, "n", true), (0, "b", true)]);
}

/// Bindings there is no room for are refused.
#[test]
fn bindings_past_the_budget_are_refused() {
    let budget = QueryBudget::new(1);
    let signature = slow_queries();
    let refused = bind_yields(&signature, None, true, &mut budget.empty_charge());
    assert!(matches!(
        refused,
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// Only an output declared a node is told to be one, and only to a statement
/// that has to know.
#[test]
fn a_binding_tells_a_node_by_the_signature() {
    let signature = ProcedureSignature::new("app.pair", ProcedureMode::Read, "A pair.")
        .output("node", ValueType::Node)
        .output("number", ValueType::Integer);
    for told in [true, false] {
        let yields = ["node", "number"].map(|name| YieldColumn {
            column: name.into(),
            variable: name.into(),
            asked: true,
            changed: true,
            told,
        });
        let budget = QueryBudget::new(1 << 20);
        let mut paid = budget.empty_charge();
        let bound = bind_yields(&signature, Some(&yields), false, &mut paid).unwrap();
        let tells: Vec<bool> = bound.iter().map(|binding| binding.tells_node).collect();
        assert_eq!(tells, [told, false]);
    }
}

/// A yielded column the procedure lacks is refused.
#[test]
fn unknown_yield_is_refused() {
    let yields = [YieldColumn {
        column: "nosuch".into(),
        variable: "nosuch".into(),
        asked: false,
        changed: false,
        told: false,
    }];
    let err = yielded(&slow_queries(), Some(&yields), true).unwrap_err();
    assert!(matches!(err, ProcedureError::UnknownOutput { ref column, .. } if column == "nosuch"));
}

/// Without YIELD a standalone call binds every output; inside a query it
/// must name them, unless the procedure has none.
#[test]
fn absent_yield_depends_on_position_and_outputs() {
    let signature = slow_queries();
    let all = yielded(&signature, None, true).unwrap();
    assert_eq!(all, [(0, "query", true), (1, "count", true)]);
    assert!(matches!(
        yielded(&signature, None, false),
        Err(ProcedureError::YieldRequired { .. })
    ));
    assert!(yielded(&required(), None, false).unwrap().is_empty());
}

/// Only WRITE and SCHEMA procedures make a statement a write.
#[test]
fn modes_that_write() {
    assert!(!ProcedureMode::Read.writes());
    assert!(!ProcedureMode::Dbms.writes());
    assert!(ProcedureMode::Write.writes());
    assert!(ProcedureMode::Schema.writes());
}

/// The built-in catalog lists the listings and the advisor, each once.
#[test]
fn builtins_are_registered_once_each() {
    let registry = ProcedureRegistry::with_builtins();
    let names: Vec<&str> = registry
        .iter()
        .map(|p| p.signature().name.as_str())
        .collect();
    assert_eq!(
        names.len(),
        builtin::procedures().len(),
        "a built-in name clashed"
    );
    for name in [
        "dbms.procedures",
        "dbms.functions",
        "db.advisor.suggestions",
        "db.advisor.queryStats",
        "db.advisor.slowQueries",
        "db.advisor.dismiss",
        "db.advisor.reset",
        "db.indexBuilds",
        "db.indexBuild",
        "db.cancelIndexBuild",
    ] {
        assert!(names.contains(&name), "{name} missing");
    }
    assert!(names.windows(2).all(|w| w[0] < w[1]), "name order");
}

struct Named(ProcedureSignature);

impl Procedure for Named {
    fn signature(&self) -> &ProcedureSignature {
        &self.0
    }

    fn call(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        Ok(Vec::new())
    }
}

/// A registration under a taken name is refused and keeps the original.
#[test]
fn duplicate_registration_is_refused() {
    let mut registry = ProcedureRegistry::with_builtins();
    let clash = Named(ProcedureSignature::new(
        "dbms.procedures",
        ProcedureMode::Write,
        "impostor",
    ));
    assert_eq!(
        registry.register(Arc::new(clash)),
        Err(ProcedureError::DuplicateName {
            procedure: "dbms.procedures".into()
        })
    );
    assert_eq!(
        registry.get("dbms.procedures").unwrap().signature().mode,
        ProcedureMode::Dbms
    );

    registry.register(Arc::new(Named(required()))).unwrap();
    assert!(registry.writes("db.test.required"));
    assert!(!registry.writes("dbms.procedures"));
    assert!(!registry.writes("db.nosuch"));
}
