use super::*;

/// A name with a dot is kept without one and shown as written, a leading dot
/// and the mark itself included; one without a dot stays as it is.
#[test]
fn a_dotted_name_is_kept_without_a_dot_and_shown_as_written() {
    for written in ["x.__label__", ".x", "..", "@x.y", "a b.c", "é.ß"] {
        let name = of_variable(written.to_owned());
        assert!(!name.contains('.'), "{written}: {name}");
        assert!(is_dotted(&name), "{written}: {name}");
        // Columns kept beside a value start with a backtick.
        assert!(!name.starts_with('`'), "{written}: {name}");
        assert_eq!(as_written(&name), written);
    }
    for plain in ["x", "@x", "a b", "@"] {
        assert_eq!(of_variable(plain.to_owned()), plain);
        assert!(!is_dotted(plain));
        assert_eq!(as_written(plain), plain);
    }
}

/// Two names never become one.
#[test]
fn different_names_stay_different() {
    let written = ["x.y", "@x.y", ".x.y", "x..y", "x.y.", "@.x.y", "x", "@x"];
    let names: std::collections::BTreeSet<String> = written
        .iter()
        .map(|name| of_variable((*name).to_owned()))
        .collect();
    assert_eq!(names.len(), written.len(), "{names:?}");
}

/// The plan of `text` before any of its names is spelled for an answer.
fn plan_of(text: &str) -> crate::planner::LogicalPlan {
    let query = crate::cypher::parser::parse(text).expect("parse");
    let query = crate::planner::statement_names::as_planned(&query);
    crate::planner::builder::build_subquery_plan(&query).expect("plan")
}

/// Every place a plan names a variable at is reached: after the names are
/// spelled as written, none of the plan's own is left anywhere in it.
#[test]
fn every_name_of_a_plan_is_reached() {
    for text in [
        "MATCH p = (`a.b`:L {k: 1})-[`r.s`:T*1..2]->(`c.d`) WHERE `a.b`.x > 1 \
         WITH `a.b` AS `e.f`, count(`c.d`) AS `n.m`, collect(`c.d`.k + 1) AS `l.l` \
         ORDER BY `n.m` UNWIND `l.l` AS `u.v` RETURN `u.v` AS k",
        "MATCH (`a.b`) WITH [`x.y` IN [1] WHERE `x.y` > 0 | `x.y`] AS `l.l`, `a.b` \
         WHERE any(`q.q` IN `l.l` WHERE `q.q` = 1) \
         RETURN reduce(`s.t` = 0, `i.j` IN `l.l` | `s.t` + `i.j`) AS k",
        "MATCH (`a.b`) WHERE EXISTS { MATCH (`a.b`)-[`r.s`]->(`c.d`) WHERE `c.d`.k = 1 } \
         RETURN COUNT { MATCH (`a.b`)-->(`e.f`) } AS k",
        "MATCH (`a.b`:L) SET `a.b`.k = 1, `a.b`:M, `a.b` += {z: 1} REMOVE `a.b`.k, `a.b`:M \
         WITH `a.b` DETACH DELETE `a.b`",
        "CREATE (`a.b`:L {k: 1})-[`r.s`:T]->(`c.d`:L)",
        "MERGE (`a.b`:L {k: 1}) ON CREATE SET `a.b`.x = 1 ON MATCH SET `a.b`.y = 1",
        "CALL db.labels() YIELD label AS `a.b` WHERE `a.b` <> 'x' RETURN `a.b` AS k",
    ] {
        let mut root = plan_of(text).root;
        let before = format!("{root:?}");
        assert!(before.contains("@a`b"), "{text}: {before}");
        for_each_in_op(&mut root, &mut spell);
        let after = format!("{root:?}");
        assert!(!after.contains("@"), "{text}: {after}");
    }
}

/// An expression holds a dotted name where it reads one, binds one or has a
/// subquery that does, and a literal like one is none.
#[test]
fn an_expression_tells_whether_it_holds_a_dotted_name() {
    let items = |text: &str| match plan_of(text).root {
        LogicalOp::Project { items, .. } => items,
        other => panic!("{text}: {other:?}"),
    };
    for (text, holds) in [
        ("UNWIND [1] AS `a.b` RETURN 1 + `a.b` AS k", true),
        ("RETURN [`a.b` IN [1] | 1] AS k", true),
        ("RETURN reduce(s = 0, `a.b` IN [1] | s) AS k", true),
        ("MATCH (n) RETURN COUNT { MATCH (n)-->(`a.b`) } AS k", true),
        ("MATCH (n) RETURN COUNT { MATCH (n)-->(m) } AS k", false),
        ("RETURN '@a`b' AS k", false),
        ("MATCH (n) RETURN n.`a.b` AS k", false),
    ] {
        assert_eq!(holds_dotted(&items(text)[0].expr), holds, "{text}");
    }
}

/// A name set apart is still told as dotted or not.
#[test]
fn a_name_set_apart_keeps_its_kind() {
    for (written, apart) in [("a.b", "_a.b"), ("a", "_a"), ("@a", "_@a")] {
        let mut name = of_variable(written.to_owned());
        set_apart(&mut name);
        assert_eq!(as_written(&name), apart);
    }
}
