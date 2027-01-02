#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::cypher::ast::Clause;
use crate::cypher::parser::parse;
use crate::planner::lower_expr;

/// The expression written `text`.
fn expr(text: &str) -> Expr {
    let query = parse(&format!("RETURN {text} AS out")).unwrap_or_else(|e| panic!("{text}: {e}"));
    match query.clauses.as_slice() {
        [Clause::Return(returned)] => lower_expr(&returned.items[0].expr).expect(text),
        other => panic!("{text}: {other:?}"),
    }
}

/// `text` with `by` put for `read`.
fn with(text: &str, read: &str, by: &str) -> Expr {
    let by = expr(by);
    let substitution = Substitution {
        replacements: vec![Replacement {
            read: expr(read),
            by: Cow::Borrowed(&by),
            movable: true,
        }],
        in_collected: false,
    };
    let mut made = expr(text);
    substitution.make_in(&mut made).expect(text);
    made
}

/// What is put reads the row, whatever local names are around its place: one
/// that would hide it is changed, where it holds and no further.
#[test]
fn a_local_name_does_not_hide_what_is_put() {
    for (text, made) in [
        (
            "[x IN [1] WHERE x = y | x]",
            "[_x IN [1] WHERE _x = x | _x]",
        ),
        ("any(x IN [1] WHERE x = y)", "any(_x IN [1] WHERE _x = x)"),
        // The list and the first value are outside.
        ("[x IN [x, y] | y]", "[_x IN [x, x] | x]"),
        (
            "reduce(x = x, z IN [x] | x + y)",
            "reduce(_x = x, z IN [x] | _x + x)",
        ),
        (
            "reduce(z = y, x IN [y] | z + x + y)",
            "reduce(z = x, _x IN [x] | z + _x + x)",
        ),
        // One inside another: each its own.
        (
            "[x IN [1] | [x IN [x] | x + y]]",
            "[_x IN [1] | [_x IN [_x] | _x + x]]",
        ),
        (
            "[x IN [1] | [z IN [x] | x + y]]",
            "[_x IN [1] | [z IN [_x] | _x + x]]",
        ),
        // The next name that is nobody's there.
        (
            "[x IN [1] | [_x IN [x] | x + y]]",
            "[__x IN [1] | [_x IN [__x] | __x + x]]",
        ),
        // A subquery inside reads the changed name.
        (
            "[x IN [r] WHERE EXISTS { MATCH (x)-->(z) WHERE z.k = 1 } | y]",
            "[_x IN [r] WHERE EXISTS { MATCH (_x)-->(z) WHERE z.k = 1 } | x]",
        ),
    ] {
        assert_eq!(with(text, "y", "x"), expr(made), "{text}");
    }
}

/// Without that, no name is changed, and what a local name hides is not
/// replaced.
#[test]
fn a_local_name_is_left_where_nothing_would_be_hidden() {
    for (text, made) in [
        ("[z IN [1] | y]", "[z IN [1] | x]"),
        ("[x IN [y] | x]", "[x IN [x] | x]"),
        ("[y IN [y] | y]", "[y IN [x] | y]"),
        ("[y IN [1] | [x IN [2] | y]]", "[y IN [1] | [x IN [2] | y]]"),
        (
            "reduce(y = 0, z IN [1] | y + z)",
            "reduce(y = 0, z IN [1] | y + z)",
        ),
    ] {
        assert_eq!(with(text, "y", "x"), expr(made), "{text}");
    }
    // Local in what is put, and so nothing it reads of the row.
    let put = with("[x IN [1] | y]", "y", "[x IN [2] | x]");
    assert_eq!(put, expr("[x IN [1] | [x IN [2] | x]]"));
}

/// A property is replaced as one, of the row's variable and not a local one.
#[test]
fn a_property_is_replaced_whole() {
    let made = with("[k IN [r.n] | r.n + r.m]", "r.n", "y");
    assert_eq!(made, expr("[k IN [y] | y + r.m]"));
    let made = with("[r IN [r.n] | r.n]", "r.n", "y");
    assert_eq!(made, expr("[r IN [y] | r.n]"));
    let made = with("[y IN [5] | r.n + y]", "r.n", "y");
    assert_eq!(made, expr("[_y IN [5] | y + _y]"));
}

/// A place whose replacement may not be evaluated again is named, unless a
/// local name hides it.
#[test]
fn a_place_for_what_is_not_movable_is_told() {
    let made = expr("rand()");
    let substitution = Substitution {
        replacements: vec![Replacement {
            read: expr("y"),
            by: Cow::Borrowed(&made),
            movable: false,
        }],
        in_collected: false,
    };
    let mut read = expr("[x IN [1] | x + y]");
    assert_eq!(substitution.make_in(&mut read), Err("y".to_owned()));
    let mut hidden = expr("[y IN [1] | y]");
    assert_eq!(substitution.make_in(&mut hidden), Ok(()));
    assert_eq!(hidden, expr("[y IN [1] | y]"));
}
