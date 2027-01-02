use super::*;
use crate::cypher::ast::Expr as CExpr;
use crate::cypher::parse;
use crate::plan::expr::{BinOp, Expr as PExpr, MapProjItem, Quantifier, StrOp, UnOp};
use coordinode_core::graph::types::Value;
use coordinode_cypher::syntax::Value as Literal;

fn lit(i: i64) -> CExpr {
    CExpr::Literal(Literal::Int(i))
}

fn lower(e: &CExpr) -> PExpr {
    lower_expr(e).expect("lower")
}

#[test]
fn lowers_atoms() {
    assert_eq!(lower(&lit(7)), PExpr::Literal(Value::Int(7)));
    assert_eq!(
        lower(&CExpr::Parameter("p".into())),
        PExpr::Parameter("p".into())
    );
    assert_eq!(
        lower(&CExpr::Variable("n".into())),
        PExpr::Variable("n".into())
    );
    assert_eq!(lower(&CExpr::Star), PExpr::Star);
}

#[test]
fn lowers_property_access() {
    let e = CExpr::PropertyAccess {
        expr: Box::new(CExpr::Variable("n".into())),
        property: "age".into(),
    };
    match lower(&e) {
        PExpr::Property { base, key } => {
            assert_eq!(*base, PExpr::Variable("n".into()));
            assert_eq!(key, "age");
        }
        other => panic!("expected Property, got {other:?}"),
    }
}

#[test]
fn lowers_every_binary_operator() {
    use crate::cypher::ast::BinaryOperator as B;
    let pairs = [
        (B::Add, BinOp::Add),
        (B::Sub, BinOp::Sub),
        (B::Mul, BinOp::Mul),
        (B::Div, BinOp::Div),
        (B::Modulo, BinOp::Modulo),
        (B::Eq, BinOp::Eq),
        (B::Neq, BinOp::Neq),
        (B::Lt, BinOp::Lt),
        (B::Lte, BinOp::Lte),
        (B::Gt, BinOp::Gt),
        (B::Gte, BinOp::Gte),
        (B::And, BinOp::And),
        (B::Or, BinOp::Or),
        (B::Xor, BinOp::Xor),
    ];
    for (cop, pop) in pairs {
        let e = CExpr::BinaryOp {
            left: Box::new(lit(1)),
            op: cop,
            right: Box::new(lit(2)),
        };
        match lower(&e) {
            PExpr::Binary { op, .. } => assert_eq!(op, pop, "binop {cop:?}"),
            other => panic!("expected Binary, got {other:?}"),
        }
    }
}

#[test]
fn lowers_unary_and_string_and_quantifier_operators() {
    use crate::cypher::ast::{ListPredicateKind, StringOp, UnaryOperator};
    match lower(&CExpr::UnaryOp {
        op: UnaryOperator::Not,
        expr: Box::new(lit(0)),
    }) {
        PExpr::Unary { op: UnOp::Not, .. } => {}
        other => panic!("expected Unary Not, got {other:?}"),
    }
    match lower(&CExpr::StringMatch {
        expr: Box::new(CExpr::Variable("s".into())),
        op: StringOp::Contains,
        pattern: Box::new(CExpr::Literal(Literal::String("x".into()))),
    }) {
        PExpr::StringMatch {
            op: StrOp::Contains,
            ..
        } => {}
        other => panic!("expected StringMatch Contains, got {other:?}"),
    }
    match lower(&CExpr::ListPredicate {
        kind: ListPredicateKind::Single,
        var: "x".into(),
        list: Box::new(CExpr::List(vec![lit(1)])),
        pred: Box::new(CExpr::Variable("x".into())),
    }) {
        PExpr::ListQuantifier {
            kind: Quantifier::Single,
            var,
            ..
        } => assert_eq!(var, "x"),
        other => panic!("expected ListQuantifier Single, got {other:?}"),
    }
}

#[test]
fn lowers_collections_and_map_projection() {
    assert_eq!(
        lower(&CExpr::List(vec![lit(1), lit(2)])),
        PExpr::List(vec![
            PExpr::Literal(Value::Int(1)),
            PExpr::Literal(Value::Int(2))
        ])
    );
    match lower(&CExpr::MapLiteral(vec![("k".into(), lit(9))])) {
        PExpr::Map(entries) => {
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].0, "k");
        }
        other => panic!("expected Map, got {other:?}"),
    }
    let proj = CExpr::MapProjection {
        expr: Box::new(CExpr::Variable("n".into())),
        items: vec![
            crate::cypher::ast::MapProjectionItem::Property("name".into()),
            crate::cypher::ast::MapProjectionItem::Computed("two".into(), lit(2)),
        ],
    };
    match lower(&proj) {
        PExpr::MapProjection { items, .. } => {
            assert!(matches!(items[0], MapProjItem::Property(ref n) if n == "name"));
            assert!(matches!(items[1], MapProjItem::Computed(ref a, _) if a == "two"));
        }
        other => panic!("expected MapProjection, got {other:?}"),
    }
}

#[test]
fn lowers_case_and_comprehension_and_reduce() {
    let case = CExpr::Case {
        operand: None,
        when_clauses: vec![(CExpr::Literal(Literal::Bool(true)), lit(1))],
        else_clause: Some(Box::new(lit(0))),
    };
    match lower(&case) {
        PExpr::Case {
            operand: None,
            branches,
            otherwise: Some(_),
        } => assert_eq!(branches.len(), 1),
        other => panic!("expected Case, got {other:?}"),
    }
    let reduce = CExpr::Reduce {
        acc: "a".into(),
        init: Box::new(lit(0)),
        var: "x".into(),
        list: Box::new(CExpr::List(vec![lit(1)])),
        expr: Box::new(CExpr::Variable("a".into())),
    };
    assert!(matches!(lower(&reduce), PExpr::Reduce { .. }));

    let comp = CExpr::ListComprehension {
        var: "x".into(),
        list: Box::new(CExpr::List(vec![lit(1), lit(2)])),
        pred: Some(Box::new(CExpr::Variable("x".into()))),
        map: Some(Box::new(CExpr::Variable("x".into()))),
    };
    match lower(&comp) {
        PExpr::ListComprehension {
            var,
            filter: Some(_),
            map: Some(_),
            ..
        } => assert_eq!(var, "x"),
        other => panic!("expected ListComprehension, got {other:?}"),
    }
}

#[test]
fn lowers_remaining_scalar_variants() {
    use crate::cypher::ast::StringOp;
    // In
    match lower(&CExpr::In {
        expr: Box::new(lit(1)),
        list: Box::new(CExpr::List(vec![lit(1), lit(2)])),
    }) {
        PExpr::In { .. } => {}
        other => panic!("expected In, got {other:?}"),
    }
    // IsNull (negated) and IsTyped
    match lower(&CExpr::IsNull {
        expr: Box::new(CExpr::Variable("n".into())),
        negated: true,
    }) {
        PExpr::IsNull { negated: true, .. } => {}
        other => panic!("expected IsNull negated, got {other:?}"),
    }
    match lower(&CExpr::IsTyped {
        expr: Box::new(CExpr::Variable("n".into())),
        type_name: "INTEGER".into(),
        negated: false,
    }) {
        PExpr::IsTyped {
            type_name,
            negated: false,
            ..
        } => assert_eq!(type_name, "INTEGER"),
        other => panic!("expected IsTyped, got {other:?}"),
    }
    // Subscript and Slice
    match lower(&CExpr::Subscript {
        expr: Box::new(CExpr::Variable("l".into())),
        index: Box::new(lit(0)),
    }) {
        PExpr::Subscript { .. } => {}
        other => panic!("expected Subscript, got {other:?}"),
    }
    match lower(&CExpr::Slice {
        expr: Box::new(CExpr::Variable("l".into())),
        start: Some(Box::new(lit(1))),
        end: None,
    }) {
        PExpr::Slice {
            start: Some(_),
            end: None,
            ..
        } => {}
        other => panic!("expected Slice, got {other:?}"),
    }
    // FunctionCall (distinct preserved)
    match lower(&CExpr::FunctionCall {
        name: "count".into(),
        args: vec![CExpr::Variable("n".into())],
        distinct: true,
    }) {
        PExpr::Call {
            name,
            distinct: true,
            args,
        } => {
            assert_eq!(name, "count");
            assert_eq!(args.len(), 1);
        }
        other => panic!("expected Call, got {other:?}"),
    }
    // The remaining StringOp variants beyond Contains.
    for (cop, pop) in [
        (StringOp::StartsWith, StrOp::StartsWith),
        (StringOp::EndsWith, StrOp::EndsWith),
        (StringOp::Regex, StrOp::Regex),
    ] {
        match lower(&CExpr::StringMatch {
            expr: Box::new(CExpr::Variable("s".into())),
            op: cop,
            pattern: Box::new(CExpr::Literal(Literal::String("x".into()))),
        }) {
            PExpr::StringMatch { op, .. } => assert_eq!(op, pop),
            other => panic!("expected StringMatch, got {other:?}"),
        }
    }
}

/// Subqueries lower to a pre-built neutral subplan (parsed from real Cypher so
/// the embedded `MatchClause` is realistic, then lowered from the WHERE expr).
#[test]
fn lowers_exists_subquery_to_subplan() {
    let query =
        parse("MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b) } RETURN a").expect("parse");
    let where_expr = match &query.clauses[0] {
        crate::cypher::ast::Clause::Match(mc) => mc.where_clause.as_ref().expect("where present"),
        other => panic!("expected Match clause, got {other:?}"),
    };
    match lower(where_expr) {
        PExpr::ExistsSubplan(_) => {}
        other => panic!("expected ExistsSubplan, got {other:?}"),
    }
}

/// A pattern predicate in WHERE also lowers to an existence subplan.
#[test]
fn lowers_pattern_predicate_to_exists_subplan() {
    let query = parse("MATCH (a:Person) WHERE (a)-[:KNOWS]->(:Person) RETURN a").expect("parse");
    let where_expr = match &query.clauses[0] {
        crate::cypher::ast::Clause::Match(mc) => mc.where_clause.as_ref().expect("where"),
        other => panic!("expected Match, got {other:?}"),
    };
    // The WHERE may be the bare pattern predicate or wrapped; lower and assert
    // it contains an ExistsSubplan at the root or as an operand.
    let lowered = lower(where_expr);
    assert!(
        contains_exists_subplan(&lowered),
        "expected an ExistsSubplan somewhere in {lowered:?}"
    );
}

fn contains_exists_subplan(e: &PExpr) -> bool {
    match e {
        PExpr::ExistsSubplan(_) => true,
        PExpr::Unary { operand, .. } => contains_exists_subplan(operand),
        PExpr::Binary { left, right, .. } => {
            contains_exists_subplan(left) || contains_exists_subplan(right)
        }
        _ => false,
    }
}

/// Count / collect subqueries and pattern comprehensions each lower to their
/// neutral subplan form. Built from a real parsed match clause + pattern so the
/// embedded plan is realistic without hand-constructing AST patterns.
#[test]
fn lowers_count_collect_and_pattern_comprehension() {
    let query = parse("MATCH (a)-[:R]->(b) RETURN a").expect("parse");
    let mc = match &query.clauses[0] {
        crate::cypher::ast::Clause::Match(mc) => mc.clone(),
        other => panic!("expected Match, got {other:?}"),
    };

    let count = CExpr::CountSubquery(Box::new(mc.clone()));
    assert!(
        matches!(lower(&count), PExpr::CountSubplan(_)),
        "COUNT subquery lowers to a count subplan"
    );

    let collect = CExpr::CollectSubquery {
        match_clause: Box::new(mc.clone()),
        expr: Box::new(CExpr::Variable("b".into())),
    };
    match lower(&collect) {
        PExpr::CollectSubplan { projection, .. } => {
            assert_eq!(*projection, PExpr::Variable("b".into()));
        }
        other => panic!("expected CollectSubplan, got {other:?}"),
    }

    let pattern = mc.patterns[0].clone();
    let comprehension = CExpr::PatternComprehension {
        pattern: Box::new(pattern),
        where_clause: None,
        map: Box::new(CExpr::Variable("b".into())),
    };
    match lower(&comprehension) {
        PExpr::PatternComprehension { map, .. } => {
            assert_eq!(*map, PExpr::Variable("b".into()));
        }
        other => panic!("expected PatternComprehension, got {other:?}"),
    }
}

/// Parameter substitution must commute with lowering: binding a parameter in the
/// cypher tree and then lowering yields the same neutral tree as lowering first
/// and binding the parameter on the neutral side. This anchors the neutral
/// `substitute_params` against the cypher one across the boundary.
#[test]
fn substitute_params_commutes_with_lowering() {
    use crate::cypher::ast::BinaryOperator;
    use std::collections::HashMap;

    let mut params = HashMap::new();
    params.insert("p".to_string(), Value::Int(99));
    params.insert("q".to_string(), Value::String("x".into()));
    let literals = HashMap::from([
        ("p".to_string(), Literal::Int(99)),
        ("q".to_string(), Literal::String("x".into())),
    ]);

    let cases = vec![
        CExpr::Parameter("p".into()),
        // Unknown parameter stays unbound on both sides.
        CExpr::Parameter("missing".into()),
        CExpr::BinaryOp {
            left: Box::new(CExpr::Parameter("p".into())),
            op: BinaryOperator::Add,
            right: Box::new(lit(1)),
        },
        CExpr::List(vec![
            CExpr::Parameter("p".into()),
            CExpr::Parameter("q".into()),
        ]),
        CExpr::Case {
            operand: None,
            when_clauses: vec![(
                CExpr::BinaryOp {
                    left: Box::new(CExpr::Parameter("p".into())),
                    op: BinaryOperator::Gt,
                    right: Box::new(lit(0)),
                },
                CExpr::Parameter("q".into()),
            )],
            else_clause: Some(Box::new(CExpr::Parameter("p".into()))),
        },
    ];

    for c in cases {
        // Bind first, then lower.
        let mut bound = c.clone();
        bound.substitute_params(&literals);
        let lower_after_bind = lower(&bound);

        // Lower first, then bind.
        let mut bind_after_lower = lower(&c);
        let budget = coordinode_core::budget::QueryBudget::new(1 << 10);
        let mut paid = budget.empty_charge();
        bind_after_lower
            .substitute_params(&params, &mut paid)
            .expect("room");

        assert_eq!(
            lower_after_bind, bind_after_lower,
            "substitute_params/lowering must commute for {c:?}"
        );
    }
}

/// A value named at several places of an expression is copied to each, and
/// each copy is paid for before it is made: the place there is no room for
/// stays unbound. Bug prevented: a plan held as many copies of a large
/// parameter as it named, none of them counted.
#[test]
fn every_copy_of_a_parameter_is_paid_for_before_it_is_made() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let params =
        std::collections::HashMap::from([("p".to_string(), Value::String("x".repeat(1_000)))]);
    let named = CExpr::List(vec![CExpr::Parameter("p".into()); 3]);

    let enough = QueryBudget::new(3_000);
    let mut paid = enough.empty_charge();
    let mut bound = lower(&named);
    bound
        .substitute_params(&params, &mut paid)
        .expect("room for all three");
    assert_eq!(paid.bytes(), 3_000);

    let tight = QueryBudget::new(2_999);
    let mut paid = tight.empty_charge();
    let mut bound = lower(&named);
    let refused = bound.substitute_params(&params, &mut paid);
    assert_eq!(
        refused,
        Err(BudgetStop::Memory {
            requested: 1_000,
            used: 2_000,
            limit: 2_999,
        })
    );
    let mut left = 0;
    bound.for_each_child_mut(&mut |child| {
        if let crate::plan::expr::ExprChild::Expr(crate::plan::expr::Expr::Parameter(_)) = child {
            left += 1;
        }
    });
    assert_eq!(left, 1);
}
