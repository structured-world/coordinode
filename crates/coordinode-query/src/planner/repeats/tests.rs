use super::*;
use crate::cypher::ast::{Clause, PatternElement};

/// The guards of the hops of `pattern`, walked from its node `from`.
fn guards(pattern: &str, from: usize) -> Vec<RepeatGuard> {
    let query = crate::cypher::parse(&format!("MATCH {pattern} RETURN 1")).expect("parse");
    let Some(Clause::Match(matching)) = query.clauses.first() else {
        panic!("{pattern}: not a MATCH");
    };
    let written: Vec<WrittenStep<'_>> = matching.patterns[0]
        .elements
        .iter()
        .filter_map(|element| match element {
            PatternElement::Relationship(rel) => Some(rel),
            PatternElement::Node(_) => None,
        })
        .enumerate()
        .collect();
    let (before, after) = written.split_at(from);
    let walked: Vec<_> = after.iter().chain(before.iter().rev()).copied().collect();
    repeat_guards(&walked)
}

fn passing(guards: &[RepeatGuard]) -> Vec<PassedOn> {
    guards.iter().map(|guard| guard.passes_on).collect()
}

/// A pattern whose hops cannot meet pays for nothing: one of a single hop, of
/// several relationships even, and hops of types apart.
#[test]
fn hops_that_cannot_meet_do_nothing() {
    for pattern in [
        "(a)-[:R]->(b)",
        "(a)-[*1..3]-(b)",
        "(a)-[:R]-(b)-[:S]-(c)",
        "(a)-[:R|S]-(b)-[:T*]-(c)-[:U]-(d)",
    ] {
        for guard in guards(pattern, 0) {
            assert_eq!(guard, RepeatGuard::default(), "{pattern}");
        }
    }
}

/// Two hops one after another the same way share only a relationship from a
/// node to itself; any other two, and any after a hop between, can share any.
#[test]
fn a_hop_passes_on_what_a_later_one_can_meet() {
    use PassedOn::{All, Loops, Nothing};
    for (pattern, expected) in [
        ("(a)-[:R]->(b)-[:R]->(c)", vec![Loops, Nothing]),
        ("(a)<-[:R]-(b)<-[:R]-(c)", vec![Loops, Nothing]),
        ("(a)-[:R]->(b)<-[:R]-(c)", vec![All, Nothing]),
        ("(a)-[:R]-(b)-[:R]-(c)", vec![All, Nothing]),
        ("(a)-[:R]->(b)-[:R*]->(c)", vec![All, Nothing]),
        ("(a)-[:R]->(b)-[]->(c)", vec![Loops, Nothing]),
        (
            "(a)-[:R]->(b)-[:R]->(c)-[:R]->(d)",
            vec![All, Loops, Nothing],
        ),
        (
            "(a)-[:R]-(b)-[:S]-(c)-[:R]-(d)",
            vec![All, Nothing, Nothing],
        ),
    ] {
        assert_eq!(passing(&guards(pattern, 0)), expected, "{pattern}");
    }
}

/// What is passed on ends at the last hop that skips any, which can stand
/// before the last one walked; from the middle, the hops are told by where
/// they are written.
#[test]
fn what_is_passed_on_ends_at_the_last_hop_to_skip() {
    let ends = |guards: &[RepeatGuard]| guards.iter().map(|guard| guard.ends).collect::<Vec<_>>();
    let skips = |guards: &[RepeatGuard]| guards.iter().map(|g| g.skips_earlier).collect::<Vec<_>>();
    let walked = guards("(a)-[:R]-(b)-[:R]-(c)-[:S]-(d)", 0);
    assert_eq!(skips(&walked), [false, true, false]);
    assert_eq!(ends(&walked), [false, true, false]);

    // From `b`: the second hop, then the first backwards.
    let walked = guards("(a)-[:R]->(b)-[:R]->(c)", 1);
    assert_eq!(passing(&walked), [PassedOn::Loops, PassedOn::Nothing]);
    assert_eq!(ends(&walked), [false, true]);
}
