use std::borrow::Cow;

use super::as_planned;
use crate::cypher::parse;

/// A dot in a quoted name of a variable is no dot before a property, wherever
/// the name is given or read; a property, a label and a key keep theirs.
#[test]
fn a_dotted_variable_is_not_a_property() {
    let query = parse(
        "UNWIND [1] AS `x.y` WITH `x.y` AS `z.w`, {`k.l`: 1} AS m \
         MATCH (n:`L.M` {`p.q`: 1}) RETURN `z.w`, m.`k.l`, n.`p.q` AS `n.p`",
    )
    .expect("parse");
    let text = format!("{:?}", as_planned(&query).clauses);
    for name in ["@x`y", "@z`w", "@n`p", "k.l", "L.M", "p.q"] {
        assert!(text.contains(&format!("{name:?}")), "{name}: {text}");
    }
    for name in ["x.y", "z.w", "n.p"] {
        assert!(!text.contains(&format!("{name:?}")), "{name}: {text}");
    }
}

/// Every place a statement may name a variable is reached. Bug prevented: one
/// passed over keeps its dot and no longer names what the others do.
#[test]
fn every_place_a_variable_is_named_is_reached() {
    for statement in [
        "MATCH `v.w` = (`a.b`)-[`r.s`:R* {k: `a.b`.k}]->(b) WHERE (`a.b`)-->() RETURN *",
        "OPTIONAL MATCH (`a.b`) WHERE EXISTS { MATCH (`a.b`)-->(`c.d`) } RETURN `a.b`",
        "MATCH (`a.b`) RETURN COUNT { MATCH (`a.b`)-->() }, [(`a.b`)-->(x) WHERE x.p | `a.b`.q]",
        "WITH 1 AS `a.b` WHERE `a.b` > 0 RETURN `a.b` ORDER BY `a.b` SKIP 1 LIMIT 2",
        "RETURN [`a.b` IN [1] WHERE `a.b` > 0 | `a.b`], all(`c.d` IN [1] WHERE `c.d` > 0)",
        "RETURN reduce(`a.b` = 0, `c.d` IN [1] | `a.b` + `c.d`)",
        "MATCH (`a.b`) RETURN CASE `a.b`.x WHEN 1 THEN `a.b`.y ELSE `a.b`.z END, `a.b` {.x, y: `a.b`.y}",
        "MATCH (`a.b`) SET `a.b`.x = 1, `a.b` += {y: 2}, `a.b`:L REMOVE `a.b`.z",
        "MATCH (`a.b`) DETACH DELETE `a.b`",
        "MERGE (`a.b`:L {k: 1}) ON CREATE SET `a.b`.x = 1 ON MATCH SET `a.b`.y = 2",
        "FOREACH (`a.b` IN [1] | CREATE (`c.d`:L {x: `a.b`}))",
        "MATCH (`a.b`) CALL { WITH `a.b` MATCH (`a.b`)-->(c) RETURN c AS `c.d` } RETURN `c.d`",
        "RETURN 1 AS `a.b` UNION RETURN 2 AS `a.b`",
        "MATCH (`a.b`), (`c.d`) MERGE NODES (`a.b`, `c.d`) INTO `a.b`",
        "MATCH (`a.b`) CLONE NODE `a.b` AS `c.d` RETURN `c.d`",
        "MATCH (`a.b`), (`c.d`) REDIRECT EDGES FROM `a.b` TO `c.d`",
        "MATCH (`a.b`) RETYPE NODE `a.b` TO L SET `a.b`.x = 1",
    ] {
        let query = parse(statement).unwrap_or_else(|e| panic!("{statement}: {e}"));
        let planned = as_planned(&query);
        assert!(matches!(planned, Cow::Owned(_)), "{statement}");
        let text = format!("{planned:?}");
        for name in ["a.b", "c.d", "r.s", "v.w"] {
            assert!(!text.contains(&format!("{name:?}")), "{statement}: {text}");
        }
    }
}

/// A statement with no such name is planned as it is, not copied.
#[test]
fn a_statement_with_no_dotted_variable_is_not_copied() {
    let query = parse("MATCH (n:`L.M` {`p.q`: 1}) WHERE n.x = 1.5 RETURN n.`p.q`").expect("parse");
    assert!(matches!(as_planned(&query), Cow::Borrowed(_)));
}
