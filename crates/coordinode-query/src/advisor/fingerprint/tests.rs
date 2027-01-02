use super::*;
use crate::cypher::parse;

/// Edge type DDL that differs only in what identifies an edge is two
/// statements, not one: the discriminator is part of the normalized form.
#[test]
fn an_edge_type_discriminator_is_part_of_the_fingerprint() {
    let form = |text: &str| normalize(&parse(text).expect("parse"));
    let single = form("CREATE EDGE TYPE K WITH (c: STRING NOT NULL)");
    let discriminated = form("CREATE EDGE TYPE K WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)");
    assert_ne!(single, discriminated);
    assert!(
        discriminated.contains("DISCRIMINATED BY (c)"),
        "{discriminated}"
    );
    assert_eq!(
        discriminated,
        form("CREATE EDGE TYPE K DISCRIMINATED BY (c) WITH (c: STRING NOT NULL)"),
        "the clause position is not a difference"
    );
}

/// Normalization replaces literal values with `$` placeholder.
#[test]
fn normalize_strips_literals() {
    let q1 = parse("MATCH (n:User {id: 42}) RETURN n.name").expect("parse q1");
    let q2 = parse("MATCH (n:User {id: 99}) RETURN n.name").expect("parse q2");

    let n1 = normalize(&q1);
    let n2 = normalize(&q2);

    assert_eq!(
        n1, n2,
        "queries differing only by literal should normalize equally"
    );
    assert!(
        n1.contains('$'),
        "normalized form should contain $ placeholder"
    );
    assert!(
        !n1.contains("42"),
        "normalized form should not contain original literal"
    );
}

/// Different query structures produce different fingerprints.
#[test]
fn different_structure_different_fingerprint() {
    let q1 = parse("MATCH (n:User) RETURN n").expect("parse q1");
    let q2 = parse("MATCH (n:User) RETURN n.name").expect("parse q2");

    let (_, fp1) = normalize_and_fingerprint(&q1);
    let (_, fp2) = normalize_and_fingerprint(&q2);

    assert_ne!(
        fp1, fp2,
        "different structures should have different fingerprints"
    );
}

/// Same structure with different literals produces same fingerprint.
#[test]
fn same_structure_same_fingerprint() {
    let q1 = parse("MATCH (n:User {id: 1}) RETURN n").expect("parse q1");
    let q2 = parse("MATCH (n:User {id: 999}) RETURN n").expect("parse q2");

    let (_, fp1) = normalize_and_fingerprint(&q1);
    let (_, fp2) = normalize_and_fingerprint(&q2);

    assert_eq!(
        fp1, fp2,
        "same structure with different literals = same fingerprint"
    );
}

/// Fingerprint is deterministic across calls.
#[test]
fn fingerprint_is_deterministic() {
    let q = parse("MATCH (n:User) WHERE n.age > 25 RETURN n").expect("parse");
    let (_, fp1) = normalize_and_fingerprint(&q);
    let (_, fp2) = normalize_and_fingerprint(&q);
    assert_eq!(fp1, fp2);
}

/// Parameters preserve their names (they're already normalized).
#[test]
fn parameters_preserved() {
    let q = parse("MATCH (n:User {id: $uid}) RETURN n").expect("parse");
    let canonical = normalize(&q);
    assert!(
        canonical.contains("$uid"),
        "parameter names should be preserved"
    );
}

/// Normalization preserves relationship types and labels.
#[test]
fn labels_and_types_preserved() {
    let q = parse("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b").expect("parse");
    let canonical = normalize(&q);
    assert!(canonical.contains("Person"), "labels preserved");
    assert!(canonical.contains("KNOWS"), "relationship types preserved");
}

/// Variable-length paths are preserved in canonical form.
#[test]
fn variable_length_preserved() {
    let q = parse("MATCH (a)-[:KNOWS*2..5]->(b) RETURN b").expect("parse");
    let canonical = normalize(&q);
    assert!(
        canonical.contains("*2..5"),
        "variable-length bounds preserved"
    );
}

/// Write operations normalize correctly.
#[test]
fn create_normalizes() {
    let q1 = parse("CREATE (n:User {name: 'Alice'})").expect("parse q1");
    let q2 = parse("CREATE (n:User {name: 'Bob'})").expect("parse q2");

    let (_, fp1) = normalize_and_fingerprint(&q1);
    let (_, fp2) = normalize_and_fingerprint(&q2);
    assert_eq!(
        fp1, fp2,
        "CREATE with different literals = same fingerprint"
    );
}

/// A subquery is written as the rest of a statement is: names as the
/// statement has them, literals as `$`, and what tells two of them apart kept.
#[test]
fn a_subquery_keeps_its_pattern_and_its_names() {
    let of = |inner: &str| {
        let query = format!("MATCH (a) WHERE EXISTS {{ MATCH {inner} }} RETURN a");
        normalize_and_fingerprint(&parse(&query).expect(&query)).0
    };
    let bodies = [
        "(a)-[:T]->(b)",
        "(a)<-[:T]-(b)",
        "(a)-[:T]-(b)",
        "(a)-[:U]->(b)",
        "(a)-[:T*1..2]->(b)",
        "(a)-[:T]->(b:L)",
        "(a)-[:T]->(b), (b)-[:T]->(c)",
        "(a)-[:T]->(b) WHERE b.x = 1",
        "(a)-[:T]->(b) WHERE b.x > 1",
        "(a)-[:T]->(b) WHERE (b)-[:T]->(:L)",
        "(a)-[:T]->(b) WHERE (b)-[:U]->(:L)",
        "(a)-[:T]->(`b.x`) WHERE `b.x` = 1",
        "(a)-[:T]->(`b.x`) WHERE b.x = 1",
    ];
    let written: Vec<String> = bodies.iter().map(|body| of(body)).collect();
    for (at, one) in written.iter().enumerate() {
        assert!(!one.contains('@'), "{one}");
        assert!(!written[..at].contains(one), "{one}");
    }
    assert_eq!(
        of("(a)-[:T]->(`b.x`) WHERE `b.x`.k = 1"),
        "MATCH (a) WHERE EXISTS { MATCH (a)-[:T]->(`b.x`) WHERE (`b.x`.k = $) } RETURN a"
    );
    assert_eq!(of("(a)-->(b) WHERE b.x = 1"), of("(a)-->(b) WHERE b.x = 2"));

    let of = |returned: &str| {
        let query = format!("MATCH (a) RETURN {returned} AS k");
        normalize_and_fingerprint(&parse(&query).expect(&query)).0
    };
    assert_eq!(
        of("[(a)-[:T]->(`b.x`) WHERE `b.x`.k = 1 | `b.x`.k]"),
        "MATCH (a) RETURN [(a)-[:T]->(`b.x`) WHERE (`b.x`.k = $) | `b.x`.k] AS k"
    );
    assert_ne!(of("a.x"), of("`a.x`"));
    assert_eq!(
        normalize(&parse("MATCH (a) RETURN a AS `x.y`").expect("a dotted alias")),
        "MATCH (a) RETURN a AS `x.y`"
    );
    assert_eq!(
        of("COUNT { MATCH (a)-[:T]->(`b.x`) }"),
        "MATCH (a) RETURN COUNT { MATCH (a)-[:T]->(`b.x`) } AS k"
    );
}

/// OPTIONAL MATCH is distinguished from MATCH.
#[test]
fn optional_match_distinct() {
    let q1 = parse("MATCH (n:User) RETURN n").expect("parse q1");
    let q2 =
        parse("MATCH (n:User) OPTIONAL MATCH (n)-[:KNOWS]->(m) RETURN n, m").expect("parse q2");

    let (_, fp1) = normalize_and_fingerprint(&q1);
    let (_, fp2) = normalize_and_fingerprint(&q2);
    assert_ne!(fp1, fp2);
}
