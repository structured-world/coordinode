//! Integration tests: a subquery that decides what a clause matches, beside
//! the rows of the clauses before it. It is answered from the graph, for each
//! row whose variables it reads, and by those variables alone: a name it
//! binds itself is its own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// The steps that follow a step `s`: one for 1, none for 2, two for 3.
const AFTER: [&str; 3] = [
    "COUNT { MATCH (s)-[:NEXT]->(:Step) }",
    "size(COLLECT { MATCH (s)-[:NEXT]->(y:Step) RETURN y.i })",
    "size([(s)-[:NEXT]->(y:Step) | y.i])",
];

/// The queries asked of one graph, each with its plan and its answer, judged
/// together: a wrong one does not hide the next.
struct Asked {
    db: Database,
    _dir: tempfile::TempDir,
    seen: Vec<String>,
    wrong: usize,
}

impl Asked {
    /// Three steps, and a node `Made` for 0, 1 and 3: none for the two steps
    /// after step 3.
    fn of_steps() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = Database::open(dir.path()).expect("open db");
        let mut asked = Self {
            db,
            _dir: dir,
            seen: Vec::new(),
            wrong: 0,
        };
        asked.run(
            "CREATE (one:Step {i: 1})-[:NEXT]->(two:Step {i: 2}), \
             (three:Step {i: 3})-[:NEXT]->(one), (three)-[:NEXT]->(two)",
        );
        asked.run("CREATE (:Made {k: 0}), (:Made {k: 1}), (:Made {k: 3})");
        asked
    }

    fn run(&mut self, statement: &str) {
        self.db.execute_cypher(statement).expect(statement);
    }

    /// Asks `query`, which is to return `expected` as `i` and `k`, NULL as
    /// `None`. Its plan is taken first.
    fn ask(&mut self, query: &str, expected: &[(i64, Option<i64>)]) {
        let plan = self.db.explain_cypher(query).expect(query);
        let answer = self.db.execute_cypher(query).map(|rows| {
            rows.iter()
                .map(|row| (row.get("i").cloned(), row.get("k").cloned()))
                .collect::<Vec<_>>()
        });
        let expected: Vec<_> = expected
            .iter()
            .map(|(i, k)| {
                (
                    Some(Value::Int(*i)),
                    Some(k.map_or(Value::Null, Value::Int)),
                )
            })
            .collect();
        let right = matches!(&answer, Ok(rows) if *rows == expected);
        self.wrong += usize::from(!right);
        let verdict = if right { "right" } else { "WRONG" };
        self.seen
            .push(format!("{verdict}: {query}\n{plan}\n{answer:?}\n"));
    }

    /// [`Self::ask`] of a query whose plan is to go by `path`.
    fn ask_by(&mut self, path: &str, query: &str, expected: &[(i64, Option<i64>)]) {
        let plan = self.db.explain_cypher(query).expect(query);
        if !plan.contains(path) {
            self.wrong += 1;
            self.seen.push(format!("NOT BY {path}: {query}\n{plan}\n"));
        }
        self.ask(query, expected);
    }

    /// The work `query` is charged for.
    fn work_of(&self, query: &str) -> u64 {
        let budget = Arc::new(QueryBudget::new(1 << 30));
        let paid = Some(Arc::clone(&budget));
        self.db
            .execute_cypher_paged_as(None, query, None, None, None, None, 1 << 20, paid)
            .expect(query);
        budget.work_done()
    }

    /// Judges what was asked.
    fn judge(self) {
        assert_eq!(self.wrong, 0, "wrong answers in:\n{}", self.seen.join("\n"));
    }
}

/// A MERGE of one node runs for each row its pattern's subquery reads. Bug
/// prevented: it ran once, for no row, so every step got the node of the
/// first count.
#[test]
fn a_merged_node_is_the_one_of_its_row() {
    for after in AFTER {
        let mut asked = Asked::of_steps();
        let merge = format!(
            "MATCH (s:Step) MERGE (n:Each {{k: {after}}}) RETURN s.i AS i, n.k AS k ORDER BY i"
        );
        // The second run finds what the first one made.
        for _ in 0..2 {
            asked.ask(&merge, &[(1, Some(1)), (2, Some(0)), (3, Some(2))]);
        }
        asked.ask(
            "MATCH (n:Each) RETURN 0 AS i, count(n) AS k",
            &[(0, Some(3))],
        );
        asked.judge();
    }
}

/// A MATCH after rows is filtered for each of them, in WHERE and in the
/// pattern alike, found by a scan or by an index; an OPTIONAL one keeps the
/// row it matches nothing for. Bug prevented: the filter was judged once, for
/// no row, so step 2 matched the node of another step.
#[test]
fn a_match_after_rows_is_filtered_for_each_of_them() {
    let mut asked = Asked::of_steps();
    for indexed in [false, true] {
        if indexed {
            asked.run("CREATE INDEX made_k ON :Made(k)");
        }
        let by_key = if indexed { "IndexScan(n" } else { "NodeScan(n" };
        for after in AFTER {
            for (path, pattern) in [
                (by_key, format!("(n:Made) WHERE n.k = {after}")),
                // The index is taken for the key on the left alone.
                ("NodeScan(n", format!("(n:Made) WHERE {after} = n.k")),
                (by_key, format!("(n:Made {{k: {after}}})")),
            ] {
                let tail = "RETURN s.i AS i, n.k AS k ORDER BY i";
                asked.ask_by(
                    path,
                    &format!("MATCH (s:Step) MATCH {pattern} {tail}"),
                    &[(1, Some(1)), (2, Some(0))],
                );
                asked.ask_by(
                    path,
                    &format!("MATCH (s:Step) OPTIONAL MATCH {pattern} {tail}"),
                    &[(1, Some(1)), (2, Some(0)), (3, None)],
                );
            }
        }
    }
    asked.judge();
}

/// A subquery in the pattern of a MATCH is answered from the graph, on a node
/// found by a scan or an index, on the end of a traversal and on what it
/// crosses. Bug prevented: evaluated without the graph it was NULL, and
/// nothing matched.
#[test]
fn a_pattern_property_is_answered_from_the_graph() {
    let mut asked = Asked::of_steps();
    asked.run("CREATE (:From)-[:TO {w: 3}]->(:Tip {k: 3}), (:From)-[:TO {w: 4}]->(:Tip {k: 4})");
    let steps = "COUNT { MATCH (:Step) }";
    for indexed in [false, true] {
        if indexed {
            asked.run("CREATE INDEX made_k ON :Made(k)");
            asked.run("CREATE INDEX tip_k ON :Tip(k)");
        }
        for pattern in [
            format!("(n:Made {{k: {steps}}})"),
            format!("(:From)-[:TO]->(n:Tip {{k: {steps}}})"),
            format!("(:From)-[:TO {{w: {steps}}}]->(n:Tip)"),
            format!("(:From)-[:TO*1..2 {{w: {steps}}}]->(n:Tip)"),
        ] {
            asked.ask(
                &format!("MATCH {pattern} RETURN 0 AS i, n.k AS k"),
                &[(0, Some(3))],
            );
        }
    }
    asked.judge();
}

/// A pattern property reads what the row binds, what its own element binds and
/// what the pattern binds after it. Bug prevented: the last two are not there
/// yet when the element is looked for, and matched nothing.
#[test]
fn a_pattern_property_reads_any_variable_in_reach() {
    let mut asked = Asked::of_steps();
    let own = "COUNT { MATCH (n)-[:NEXT]->(:Step) }";
    for (query, expected) in [
        // Its own: step 1 alone is followed by as many as its number.
        (
            format!("MATCH (n:Step {{i: {own}}}) RETURN n.i AS i, n.i AS k"),
            &[(1, Some(1))][..],
        ),
        // Its own, bound by the clause before.
        (
            format!("MATCH (n:Step) MATCH (n {{i: {own}}}) RETURN n.i AS i, n.i AS k"),
            &[(1, Some(1))],
        ),
        // One the pattern binds later.
        (
            "MATCH (a:Step {i: 2 + COUNT { MATCH (b)-[:NEXT]->(:Step) }})-[:NEXT]->(b:Step) \
             RETURN a.i AS i, b.i AS k"
                .to_owned(),
            &[(3, Some(1))],
        ),
        // One of another pattern of the clause.
        (
            format!("MATCH (n:Step), (m:Made {{k: {own}}}) RETURN n.i AS i, m.k AS k ORDER BY i"),
            &[(1, Some(1)), (2, Some(0))],
        ),
        // The source of a traversal, for its end: of 1->2, 3->1 and 3->2,
        // the last ends in the number of what follows the source.
        (
            "MATCH (s:Step) MATCH (s)-[:NEXT]->(n {i: COUNT { MATCH (s)-[:NEXT]->(:Step) }}) \
             RETURN s.i AS i, n.i AS k"
                .to_owned(),
            &[(3, Some(2))],
        ),
    ] {
        asked.ask(&query, expected);
    }
    asked.judge();
}

/// A relationship and the node it leads to are bound in one step, so a
/// property of the node reads that relationship as WHERE does: two of one
/// source, each with its own count. Bug prevented: the property was worked out
/// for the source, before there was a relationship.
#[test]
fn a_target_property_reads_the_relationship_that_leads_to_it() {
    let mut asked = Asked::of_steps();
    asked.run("CREATE (:X {i: 1}), (:X {i: 2}), (:X {i: 2})");
    // Two lead to the count of their number, the third to another. Each has an
    // end of its own: a pair of nodes has one relationship of a type.
    asked.run(
        "CREATE (s:Hub), (s)-[:R {i: 1}]->(:End1 {k: 1}), \
         (s)-[:R {i: 2}]->(:End1 {k: 2}), (s)-[:R {i: 2}]->(:End1 {k: 1})",
    );
    let count = "COUNT { MATCH (x:X) WHERE x.i = r.i }";
    for pattern in [
        format!("(s:Hub)-[r:R]->(n:End1 {{k: {count}}})"),
        format!("(s:Hub)-[r:R]->(n:End1) WHERE n.k = {count}"),
        // Walked the other way, and on from rows.
        format!("(n:End1 {{k: {count}}})<-[r:R]-(s:Hub)"),
        format!("(s:Hub) MATCH (s)-[r:R]->(n:End1 {{k: {count}}})"),
        format!("(s:Hub) MATCH (n:End1 {{k: {count}}})<-[r:R]-(s)"),
    ] {
        asked.ask(
            &format!("MATCH {pattern} RETURN r.i AS i, n.k AS k ORDER BY i"),
            &[(1, Some(1)), (2, Some(2))],
        );
    }
    asked.judge();
}

/// An element written without a name is asked for such a property all the
/// same, and so is each relationship of several hops; the name it gets inside
/// is in no answer, and is not one of a subquery's or of the next clause's.
#[test]
fn an_unnamed_element_reads_what_is_bound_after_it() {
    let mut asked = Asked::of_steps();
    let of_b = "2 + COUNT { MATCH (b)-[:NEXT]->(:Step) }";
    let first = format!("(:Step {{i: {of_b}}})-[:NEXT]->(b:Step)");
    asked.ask(
        &format!("MATCH {first} RETURN 0 AS i, b.i AS k"),
        &[(0, Some(1))],
    );
    // The same pattern in a subquery, around another unnamed node: step 1
    // alone is led to from such a one.
    let nested = format!(
        "MATCH (:Step {{i: 1 + COUNT {{ MATCH (c)-[:NEXT]->(:Step) }}}})-[:NEXT]->(c:Step) \
         WHERE EXISTS {{ MATCH {first} }} RETURN 0 AS i, c.i AS k"
    );
    asked.ask(&nested, &[(0, Some(2))]);
    // And in the next clause.
    asked.ask(
        &format!(
            "MATCH {first} MATCH (:Step {{i: 1 + COUNT {{ MATCH (c)-[:NEXT]->(:Step) }}}})\
             -[:NEXT]->(c:Step) RETURN b.i AS i, c.i AS k"
        ),
        &[(1, Some(2))],
    );

    asked.run(
        "CREATE (:Go {i: 1})-[:HOP {w: 1}]->(:Go {i: 2})-[:HOP {w: 1}]->(:Go {i: 3})\
         -[:HOP {w: 2}]->(:Go {i: 4})",
    );
    let led_to = "COUNT { MATCH (:Go)-[:HOP]->(b) }";
    // One relationship leads to each node, so `w` is to be 1 all along: the
    // last hop is of 2, and is not made up for by the one before it.
    for (hop, expected) in [
        (format!("(:Go)-[:HOP {{w: {led_to}}}]->(b:Go)"), &[2, 3][..]),
        (
            format!("(:Go)-[:HOP*1..2 {{w: {led_to}}}]->(b:Go)"),
            &[2, 3, 3],
        ),
        (
            format!("(:Go)-[r:HOP*1..2 {{w: {led_to}}}]->(b:Go)"),
            &[2, 3, 3],
        ),
        (format!("p = (:Go)-[:HOP*2 {{w: {led_to}}}]->(b:Go)"), &[3]),
        // The step before is walked over its own relationships.
        (
            format!("(:Go)-[:HOP {{w: 1}}]->(:Go)-[:HOP*1..2 {{w: 1 + {led_to}}}]->(b:Go)"),
            &[4],
        ),
    ] {
        let expected: Vec<_> = expected.iter().map(|k| (0, Some(*k))).collect();
        asked.ask(
            &format!("MATCH {hop} RETURN 0 AS i, b.i AS k ORDER BY k"),
            &expected,
        );
    }

    let rows = asked
        .db
        .execute_cypher(&format!("MATCH {first} RETURN *"))
        .expect("the star");
    assert_eq!(rows.len(), 1);
    let others: Vec<_> = rows[0]
        .keys()
        .filter(|name| *name != "b" && !name.starts_with("b."))
        .collect();
    assert!(others.is_empty(), "{others:?}");
    asked.judge();
}

/// `DISTINCT *` is over the variables a statement names, as `RETURN *` gives
/// them: two unnamed nodes that lead to one `b` make one row of it. Bug
/// prevented: the unnamed node told the rows apart.
#[test]
fn an_unnamed_element_tells_no_rows_apart() {
    let mut asked = Asked::of_steps();
    asked.run(
        "CREATE (b:Sink {i: 1}), (:Src {k: 1})-[:L {w: 1}]->(b), (:Src {k: 1})-[:L {w: 1}]->(b)",
    );
    let led_to = "COUNT { MATCH (b) }";
    let mut wrong = Vec::new();
    let mut sink = None;
    for pattern in [
        "(:Src)-[:L]->(b:Sink)".to_owned(),
        "(b:Sink)<-[:L]-(:Src)".to_owned(),
        format!("(:Src {{k: {led_to}}})-[:L]->(b:Sink)"),
        format!("(:Src)-[:L {{w: {led_to}}}]->(b:Sink)"),
    ] {
        for answer in [
            "RETURN DISTINCT b",
            "RETURN DISTINCT *",
            "WITH DISTINCT * RETURN *",
        ] {
            let query = format!("MATCH {pattern} {answer}");
            let rows = asked.db.execute_cypher(&query).expect(&query);
            // The first answer names `b` alone: every other is the same node.
            let b = rows.first().and_then(|row| row.get("b")).cloned();
            let sink = sink.get_or_insert_with(|| b.clone());
            let names_b = |row: &coordinode_query::executor::row::Row| {
                row.keys().all(|name| name == "b" || name.starts_with("b."))
            };
            if rows.len() != 1 || b.is_none() || b != *sink || !rows.iter().all(names_b) {
                wrong.push(format!("{query}: {rows:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A node created without a name is no variable either: `*` passes on the
/// others alone, and equal rows of them are one. A statement without a RETURN
/// still answers with a row for each it wrote. Bug prevented: the column a
/// CREATE keeps such a node in was answered with, and told the rows apart.
#[test]
fn a_node_created_without_a_name_is_not_among_all() {
    let mut asked = Asked::of_steps();
    asked.run("CREATE (:Sink {i: 1})");
    let twice = "MATCH (b:Sink) UNWIND [1, 1] AS x CREATE";
    let mut wrong = Vec::new();
    for (query, count) in [
        (format!("{twice} (:Src)-[:L]->(b) RETURN *"), 2),
        (format!("{twice} (b)<-[:L]-(:Src) RETURN DISTINCT *"), 1),
        (format!("{twice} (:Src) RETURN DISTINCT *"), 1),
        (format!("{twice} (:Src) WITH DISTINCT * RETURN *"), 1),
    ] {
        let rows = asked.db.execute_cypher(&query).expect(&query);
        let named = |row: &coordinode_query::executor::row::Row| {
            row.contains_key("b")
                && row.contains_key("x")
                && row
                    .keys()
                    .all(|name| name == "b" || name == "x" || name.starts_with("b."))
        };
        if rows.len() != count || !rows.iter().all(named) {
            wrong.push(format!("{query}: {rows:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let written = "UNWIND [1, 1] AS x CREATE (:Src)";
    assert_eq!(asked.db.execute_cypher(written).expect(written).len(), 2);
}

/// A subquery scans for itself: a LIMIT over the statement does not cut it.
/// Bug prevented: its scan took the limit of the scan that delivers the rows.
#[test]
fn a_subquery_is_not_cut_by_the_limit_of_its_statement() {
    let mut asked = Asked::of_steps();
    for indexed in [false, true] {
        if indexed {
            asked.run("CREATE INDEX made_k ON :Made(k)");
        }
        asked.ask(
            "MATCH (n:Made {k: COUNT { MATCH (:Step) }}) RETURN 0 AS i, n.k AS k LIMIT 1",
            &[(0, Some(3))],
        );
    }
    asked.judge();
}

/// A subquery scans for itself and leaves the place of a cursor to the scan
/// that delivers the rows: every row comes once and the pages end. Bug
/// prevented: the subquery's scan took that place.
#[test]
fn a_subquery_leaves_the_place_of_a_cursor() {
    let asked = Asked::of_steps();
    for (condition, expected) in [
        (
            "WHERE COUNT { MATCH (x:Step) WHERE x.i >= n.k } = 3",
            vec![0, 1],
        ),
        ("WHERE n.k <> COUNT { MATCH (:Step) }", vec![0, 1]),
        ("{k: COUNT { MATCH (:Step) }}", vec![3]),
    ] {
        let query = if condition.starts_with('{') {
            format!("MATCH (n:Made {condition}) RETURN n.k AS k")
        } else {
            format!("MATCH (n:Made) {condition} RETURN n.k AS k")
        };
        let (mut read_ts, mut resume, mut found) = (None, None, Vec::new());
        let mut exhausted = false;
        // More pages than nodes: a cursor that goes back never ends.
        for _ in 0..10 {
            let page = asked
                .db
                .execute_cypher_paged(&query, None, read_ts, resume, 1)
                .expect(&query);
            found.extend(page.rows.iter().map(|row| row.get("k").cloned()));
            (read_ts, resume) = (Some(page.read_ts), page.last_key);
            exhausted = page.exhausted;
            if exhausted {
                break;
            }
        }
        assert!(exhausted, "{query}: found {found:?} and goes on");
        found.sort_by_key(|k| format!("{k:?}"));
        let expected: Vec<_> = expected.into_iter().map(|k| Some(Value::Int(k))).collect();
        assert_eq!(found, expected, "{query}");
    }
}

/// A subquery that reads nothing of the rows is not answered again for each of
/// them: by the work the statement is charged for, it runs as often for three
/// rows as for one, and in a pattern once.
#[test]
fn a_subquery_of_its_own_is_not_answered_for_each_row() {
    let mut asked = Asked::of_steps();
    asked.run("UNWIND range(1, 2000) AS x CREATE (:Many {i: x})");
    let once = asked.work_of("RETURN COUNT { MATCH (x:Many) } AS k");
    assert!(once >= 2000, "{once}");
    let work = |rows: &str, of_made: &str| {
        asked.work_of(&format!("MATCH (s:Step{rows}) MATCH {of_made} RETURN n.k"))
    };
    let one = " {i: 1}";

    let in_pattern = "(n:Made {k: COUNT { MATCH (x:Many) }})";
    let for_all = work("", in_pattern);
    assert!(
        (once..2 * once).contains(&for_all),
        "{for_all} of {once}: once is neither never nor for each row"
    );

    let in_where = "(n:Made) WHERE n.k = COUNT { MATCH (x:Many) }";
    let (for_one, for_all) = (work(one, in_where), work("", in_where));
    assert!(
        for_all < for_one + once,
        "{for_all} over {for_one} of {once}"
    );

    // One that reads the row is answered for each, so the work tells.
    let reads_row = "(n:Made {k: COUNT { MATCH (x:Many) WHERE x.i = s.i }})";
    let (for_one, for_all) = (work(one, reads_row), work("", reads_row));
    assert!(
        for_all > 2 * for_one + for_one / 2,
        "{for_all} for three, {for_one} for one"
    );
}

/// A name a subquery or a list binds itself is not the row's of that name, so
/// what such a filter asks for is the same for every row.
#[test]
fn a_name_bound_inside_is_not_the_one_of_the_row() {
    let mut asked = Asked::of_steps();
    for one in [
        // `s` is an element of the list, not the step.
        "size([s IN [7] WHERE s > 5])",
        // `s` is the step around it, `x` is not.
        "size([x IN [s.i] WHERE x > 0])",
        // A subquery of names of its own.
        "COUNT { MATCH (x:Step) WHERE x.i = 1 }",
        // `s` is what the inner list binds, inside a subquery.
        "COUNT { MATCH (x:Step) WHERE x.i IN [s IN [1] | s] }",
    ] {
        asked.ask(
            &format!(
                "MATCH (s:Step) MATCH (n:Made) WHERE n.k = {one} RETURN s.i AS i, n.k AS k ORDER BY i"
            ),
            &[(1, Some(1)), (2, Some(1)), (3, Some(1))],
        );
    }
    asked.judge();
}
