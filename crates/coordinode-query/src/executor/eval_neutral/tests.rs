//! Direct smoke tests for the neutral evaluator.
//!
//! Comprehensive expression semantics (every operator, string / list / map
//! function, comprehension, quantifier, reduce, case) are covered by
//! `executor::eval::tests`, which drives this same evaluator through
//! `lower_expr` + `eval_neutral` (the production evaluation path). These tests
//! exercise `eval_neutral` directly on neutral `Expr` nodes, independent of the
//! lowering layer.

use super::*;
use crate::plan::expr::{BinOp, Expr};
use coordinode_core::graph::types::Value;

fn row() -> Row {
    let mut r = Row::new();
    r.insert("n".into(), Value::Int(7));
    r.insert("n.name".into(), Value::String("alice".into()));
    r
}

#[test]
fn literal_variable_and_property() {
    let r = row();
    // Unwrapped throughout: these expressions carry no arithmetic that can
    // fail, so an error here is a bug rather than an outcome under test. The
    // failing cases live in the eval module's own tests.
    assert_eq!(
        eval_neutral(&Expr::Literal(Value::Int(42)), &r).unwrap(),
        Value::Int(42)
    );
    assert_eq!(
        eval_neutral(&Expr::Variable("n".into()), &r).unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        eval_neutral(&Expr::Variable("missing".into()), &r).unwrap(),
        Value::Null
    );
    let prop = Expr::Property {
        base: Box::new(Expr::Variable("n".into())),
        key: "name".into(),
    };
    assert_eq!(
        eval_neutral(&prop, &r).unwrap(),
        Value::String("alice".into())
    );
}

#[test]
fn binary_arithmetic_and_comparison() {
    let r = row();
    let add = Expr::Binary {
        left: Box::new(Expr::Variable("n".into())),
        op: BinOp::Add,
        right: Box::new(Expr::Literal(Value::Int(3))),
    };
    assert_eq!(eval_neutral(&add, &r).unwrap(), Value::Int(10));

    let gt = Expr::Binary {
        left: Box::new(Expr::Variable("n".into())),
        op: BinOp::Gt,
        right: Box::new(Expr::Literal(Value::Int(3))),
    };
    assert_eq!(eval_neutral(&gt, &r).unwrap(), Value::Bool(true));
}

/// A search token is its 32 bytes, as binary, as text or in hexadecimal of
/// either case. Digits that make another number of bytes are a token cut
/// short or run together, never the bytes of their text.
#[test]
fn a_search_token_is_32_bytes() {
    let bytes: Vec<u8> = (0xe0..=0xff).collect();
    let digits: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    for given in [
        Value::Binary(bytes.clone()),
        Value::String(digits.clone()),
        Value::String(digits.to_uppercase()),
    ] {
        let token = search_token(&given).unwrap().unwrap();
        assert_eq!(token.as_bytes().as_slice(), bytes, "{given:?}");
    }
    let text = "a text that is of thirty-2 bytes";
    let token = search_token(&Value::String(text.into())).unwrap().unwrap();
    assert_eq!(token.as_bytes().as_slice(), text.as_bytes());

    assert!(search_token(&Value::Null).unwrap().is_none());
    for refused in [
        Value::Binary(bytes[..31].to_vec()),
        Value::Binary(Vec::new()),
        Value::String(String::new()),
        Value::String(digits[..32].into()),
        Value::String(digits[..63].into()),
        Value::String(format!("{digits}00")),
        Value::String("no token".into()),
        Value::Int(7),
    ] {
        let answer = search_token(&refused);
        assert!(
            matches!(answer, Err(EvalError::EncryptedMatchToken)),
            "{refused:?}"
        );
    }
}

/// Without an index to ask, `encrypted_match` is refused: no row passes
/// unchecked.
#[test]
fn encrypted_match_without_storage_is_refused() {
    let call = Expr::Call {
        name: "encrypted_match".into(),
        args: vec![
            Expr::Property {
                base: Box::new(Expr::Variable("n".into())),
                key: "name".into(),
            },
            Expr::Literal(Value::Binary(vec![0; 32])),
        ],
        distinct: false,
    };
    let refused = eval_neutral(&call, &row());
    assert!(matches!(refused, Err(EvalError::EncryptedMatchUnanswered)));
}

#[test]
fn list_and_in() {
    let r = row();
    let list = Expr::List(vec![
        Expr::Literal(Value::Int(1)),
        Expr::Literal(Value::Int(2)),
        Expr::Literal(Value::Int(3)),
    ]);
    assert_eq!(
        eval_neutral(&list, &r).unwrap(),
        Value::Array(vec![Value::Int(1), Value::Int(2), Value::Int(3)])
    );
    let in_present = Expr::In {
        item: Box::new(Expr::Literal(Value::Int(2))),
        list: Box::new(list.clone()),
    };
    assert_eq!(eval_neutral(&in_present, &r).unwrap(), Value::Bool(true));
    let in_absent = Expr::In {
        item: Box::new(Expr::Literal(Value::Int(9))),
        list: Box::new(list),
    };
    assert_eq!(eval_neutral(&in_absent, &r).unwrap(), Value::Bool(false));
}
