//! What the rule-based planner leaves on the table, one mechanism at a time.
//!
//! Each case loads a small dataset with a known answer, then runs the plan
//! the planner picks for the query as written beside equivalent queries
//! that force each other eligible access path. Every run is checked against
//! the answer computed from the generator, so a faster alternative that
//! returns something else would fail rather than win. Reported per
//! statement, planning included: p50, p99, the ratio of the planner's plan
//! to the best measured alternative (its regret), and the planner's own row
//! estimate from EXPLAIN against the rows actually returned.
//!
//! Cases:
//! - `anchor`: a pattern whose selective end is written last. The planner
//!   starts at the first node of the pattern as written.
//! - `conjunction`: two indexed equalities in one WHERE, in both orders,
//!   rare and common fields swapped, correlated and disjoint, and a unique
//!   key beside a common field.
//! - `skew`: one parameterized form whose best index changes with the
//!   values (a heavy-hitter value against a rare one).
//!
//! Before timing, every alternative must bind the same identities with the
//! same multiplicity as the query as written.
//! - `history`: a temporal label corrected again and again: the label's
//!   counter, which the planner reads as its population, against the nodes
//!   current now, and the cost of the current scan as history deepens.
//! - `pushdown`: a graph-to-vector filter after a point lookup: the
//!   candidate count the push-down rule estimates against the traversal's.
//!
//! Run: cargo bench -p coordinode-embed --bench planner_regret
//! One case alone: `PLANNER_REGRET=anchor` (or conjunction, history, pushdown).

#![allow(clippy::expect_used, clippy::print_stdout)]

use std::time::{Duration, Instant};

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// Timed statements per plan.
const RUNS: usize = 30;

/// Statements per load batch.
const BATCH: usize = 5_000;

fn at(sorted: &[Duration], per_mille: usize) -> Duration {
    sorted[(sorted.len() - 1) * per_mille / 1000]
}

/// The answer of a `RETURN count(...) AS n` statement.
fn count(rows: &[coordinode_query::executor::Row]) -> i64 {
    rows.first()
        .and_then(|row| match row.get("n") {
            Some(Value::Int(n)) => Some(*n),
            _ => None,
        })
        .expect("an integer count in column n")
}

/// Run `query` `RUNS` times after one unmeasured run, checking each answer
/// is `expect`; return the sorted samples.
fn measure(db: &Database, query: &str, expect: i64) -> Vec<Duration> {
    let run = || {
        let start = Instant::now();
        let rows = db
            .execute_cypher_shared(query, None, None, None, None)
            .expect("statement")
            .rows;
        let took = start.elapsed();
        assert_eq!(count(&rows), expect, "wrong answer from {query}");
        took
    };
    run();
    let mut samples: Vec<Duration> = (0..RUNS).map(|_| run()).collect();
    samples.sort_unstable();
    samples
}

/// The planner's estimate of the rows `query` counts: the first line of
/// EXPLAIN for the same match returning its rows instead of their count
/// (the count itself is always estimated as one row).
fn estimated_rows(db: &Database, query: &str) -> String {
    let rows = match query.split_once(" RETURN count(") {
        Some((matched, _)) => format!("{matched} RETURN 1 AS one"),
        None => query.to_string(),
    };
    let explain = db.explain_cypher(&rows).expect("explain");
    explain
        .lines()
        .next()
        .and_then(|line| line.split("Estimated rows: ").nth(1))
        .and_then(|rest| rest.split(' ').next())
        .unwrap_or("?")
        .to_string()
}

/// The access path EXPLAIN shows for `query`: its operator lines.
fn plan_shape(db: &Database, query: &str) -> String {
    let explain = db.explain_cypher(query).expect("explain");
    explain
        .lines()
        .skip_while(|line| !line.is_empty())
        .skip(1)
        .take_while(|line| !line.is_empty())
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" <- ")
}

/// The rows `query` counts, as the sorted multiset of their `key` values:
/// the same match returning `<counted>.<key>` for each row instead of the
/// count, so two plans that agree here bind the same identities the same
/// number of times (a parallel edge yields its row twice).
fn identities(db: &Database, query: &str, key: &str) -> Vec<i64> {
    let (matched, rest) = query
        .split_once(" RETURN count(")
        .expect("a counting statement");
    let counted = rest.split(')').next().expect("count(<variable>)");
    let rows = db
        .execute_cypher_shared(
            &format!("{matched} RETURN {counted}.{key} AS id"),
            None,
            None,
            None,
            None,
        )
        .expect("identity statement")
        .rows;
    let mut ids: Vec<i64> = rows
        .iter()
        .map(|row| match row.get("id") {
            Some(Value::Int(id)) => Some(*id),
            _ => None,
        })
        .collect::<Option<_>>()
        .expect("an integer identity per row");
    ids.sort_unstable();
    ids
}

/// Measure the planner's plan (`chosen`, the query as written) against
/// equivalent `alternatives`, all with answer `expect`, and print the regret.
/// Before timing, every alternative must bind the same `key` identities with
/// the same multiplicity as `chosen`.
fn compare(
    db: &Database,
    case: &str,
    chosen: &str,
    alternatives: &[(&str, &str)],
    expect: i64,
    key: &str,
) {
    println!("-- {case} (answer {expect})");
    let reference = identities(db, chosen, key);
    assert_eq!(reference.len() as i64, expect, "identities of {chosen}");
    for (name, query) in alternatives {
        assert_eq!(
            identities(db, query, key),
            reference,
            "{name} binds other rows than the query as written"
        );
    }
    let mut best = Duration::MAX;
    let mut chosen_p50 = Duration::ZERO;
    for (name, query) in std::iter::once(&("as written", chosen)).chain(alternatives) {
        let samples = measure(db, query, expect);
        let p50 = at(&samples, 500);
        if *name == "as written" {
            chosen_p50 = p50;
        }
        best = best.min(p50);
        println!(
            "  {name:<22} p50={p50:>10.3?} p99={:>10.3?}  est.rows={:>8}  plan: {}",
            at(&samples, 990),
            estimated_rows(db, query),
            plan_shape(db, query),
        );
    }
    println!(
        "  regret (as written / best p50) = {:.2}",
        chosen_p50.as_secs_f64() / best.as_secs_f64()
    );
}

fn load(db: &mut Database, total: usize, statement: impl Fn(usize, usize) -> String) {
    for start in (0..total).step_by(BATCH) {
        let end = (start + BATCH).min(total) - 1;
        db.execute_cypher(&statement(start, end)).expect("load");
    }
}

/// A pattern whose selective end is written last, and the same pattern
/// written from that end. 50 000 `:Big` nodes each point at one of 1 000
/// `:Small`; every tenth points at the hub `id: 0`, the rest spread evenly.
fn anchor() {
    const BIG: usize = 50_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE UNIQUE INDEX small_id ON :Small(id)",
        "CREATE UNIQUE INDEX big_id ON :Big(id)",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    load(&mut db, 1_000, |s, e| {
        format!("UNWIND range({s}, {e}) AS i CREATE (:Small {{id: i}})")
    });
    load(&mut db, BIG, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i \
             MATCH (b:Small {{id: CASE WHEN i % 10 = 0 THEN 0 ELSE i % 1000 END}}) \
             CREATE (:Big {{id: i}})-[:R]->(b)"
        )
    });
    // Hub: every tenth Big. Leaf 7: i % 1000 = 7, never a multiple of ten.
    for (x, expect) in [(0, (BIG / 10) as i64), (7, (BIG / 1000) as i64)] {
        compare(
            &db,
            &format!("anchor written last, small id {x}"),
            &format!("MATCH (a:Big)-[:R]->(b:Small {{id: {x}}}) RETURN count(a) AS n"),
            &[(
                "written from small",
                &format!("MATCH (b:Small {{id: {x}}})<-[:R]-(a:Big) RETURN count(a) AS n"),
            )],
            expect,
            "id",
        );
    }
    // The selective end written first: the planner's text order is right.
    compare(
        &db,
        "anchor written first, big id 12345",
        "MATCH (a:Big {id: 12345})-[:R]->(b:Small) RETURN count(b) AS n",
        &[(
            "written from small",
            "MATCH (b:Small)<-[:R]-(a:Big {id: 12345}) RETURN count(b) AS n",
        )],
        1,
        "id",
    );
}

/// `n.p = v AND n.q = w` on `label`, written in both predicate orders,
/// against the index on each field followed by the other as a filter. A rule
/// that takes the first indexed conjunct as written runs one of the two
/// index plans, depending on the order.
fn conjunct_pair(
    db: &Database,
    case: &str,
    label: &str,
    (p, v): (&str, i64),
    (q, w): (&str, i64),
    expect: i64,
) {
    let tail = "RETURN count(n) AS n";
    compare(
        db,
        case,
        &format!("MATCH (n:{label}) WHERE n.{p} = {v} AND n.{q} = {w} {tail}"),
        &[
            (
                "written q first",
                &format!("MATCH (n:{label}) WHERE n.{q} = {w} AND n.{p} = {v} {tail}"),
            ),
            (
                "index on p (p first)",
                &format!("MATCH (n:{label} {{{p}: {v}}}) WHERE n.{q} = {w} {tail}"),
            ),
            (
                "index on q (q first)",
                &format!("MATCH (n:{label} {{{q}: {w}}}) WHERE n.{p} = {v} {tail}"),
            ),
        ],
        expect,
        "i",
    );
}

/// Two indexed equalities in one WHERE, in both orders and with the rare and
/// the common field swapped. On `:L`, `a` takes 1 000 values (0.1% each), `b`
/// two (50% each) and `u` is unique; `:M` swaps the roles of `a` and `b`.
/// `a = 7` implies `b = 1` (i odd): correlated with `b = 1`, disjoint from
/// `b = 0`.
fn conjunction() {
    const N: usize = 50_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE INDEX l_a ON :L(a)",
        "CREATE INDEX l_b ON :L(b)",
        "CREATE UNIQUE INDEX l_u ON :L(u)",
        "CREATE INDEX m_a ON :M(a)",
        "CREATE INDEX m_b ON :M(b)",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i \
             CREATE (:L {{i: i, a: i % 1000, b: i % 2, u: i}}), \
                    (:M {{i: i, a: i % 2, b: i % 1000}})"
        )
    });
    let per_value = (N / 1000) as i64;
    for (common, expect, shape) in [(1, per_value, "correlated"), (0, 0, "disjoint")] {
        conjunct_pair(
            &db,
            &format!("L: p = rare a 7, q = common b {common} ({shape})"),
            "L",
            ("a", 7),
            ("b", common),
            expect,
        );
        conjunct_pair(
            &db,
            &format!("M: p = common a {common}, q = rare b 7 ({shape})"),
            "M",
            ("a", common),
            ("b", 7),
            expect,
        );
    }
    // A unique key beside a common field: 12345 is odd.
    for (common, expect) in [(1, 1), (0, 0)] {
        conjunct_pair(
            &db,
            &format!("L: p = common b {common}, q = unique u 12345"),
            "L",
            ("b", common),
            ("u", 12345),
            expect,
        );
    }
}

/// One parameterized form whose best index depends on the values: `s` holds
/// 0 on every even node and the node's own number on every odd one, `t`
/// takes 100 values (1% each). `s = 0 AND t = 4` is best read through `t`
/// (500 candidates, all even, against 25 000); `s = 12345 AND t = 45`
/// through `s` (one candidate against 500).
fn skew() {
    const N: usize = 50_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in ["CREATE INDEX k_s ON :K(s)", "CREATE INDEX k_t ON :K(t)"] {
        db.execute_cypher(ddl).expect("index");
    }
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i \
             CREATE (:K {{i: i, s: CASE WHEN i % 2 = 0 THEN 0 ELSE i END, t: i % 100}})"
        )
    });
    conjunct_pair(
        &db,
        "K: s = heavy hitter 0, t = 4",
        "K",
        ("s", 0),
        ("t", 4),
        (N / 100) as i64,
    );
    conjunct_pair(&db, "K: s = 12345, t = 45", "K", ("s", 12345), ("t", 45), 1);
}

/// A temporal label whose every node is corrected `depth` times: the label
/// counter the planner reads against the nodes current now, and the current
/// scan's latency as the history behind it grows.
fn history() {
    const N: usize = 2_000;
    const FUTURE: i64 = 4_000_000_000_000_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE NODE TYPE T TEMPORAL WITH (id: INT, valid_from: INT, valid_to: INT)")
        .expect("type");
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i CREATE (:T {{id: i, valid_from: 0, valid_to: {FUTURE}}})"
        )
    });
    let mut depth = 0usize;
    println!("-- history: {N} temporal nodes, each corrected `depth` times");
    for target in [0usize, 4, 16] {
        while depth < target {
            let end = FUTURE + (depth % 2) as i64;
            db.execute_cypher(&format!("MATCH (n:T) SET n.valid_to = {end}"))
                .expect("correction");
            depth += 1;
        }
        let counter = db
            .label_counts()
            .expect("label counts")
            .get("T")
            .copied()
            .unwrap_or(0);
        let query = "MATCH (n:T) RETURN count(n) AS n";
        let samples = measure(&db, query, N as i64);
        println!(
            "  depth {depth:>3}: label counter={counter:>7} current={N} \
             est.rows={:>7} count scan p50={:>10.3?} p99={:>10.3?}",
            estimated_rows(&db, query),
            at(&samples, 500),
            at(&samples, 990),
        );
    }
}

/// A graph-to-vector filter after a point lookup: 1 000 users each own 20
/// of 20 000 documents. The push-down rule's candidate estimate against the
/// 20 the traversal yields.
fn pushdown() {
    const USERS: usize = 1_000;
    const PER_USER: usize = 20;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE UNIQUE INDEX user_id ON :User(id)",
        "CREATE VECTOR INDEX doc_e ON :Doc(e) OPTIONS {metric: \"euclidean\", dimensions: 4}",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    load(&mut db, USERS, |s, e| {
        format!("UNWIND range({s}, {e}) AS i CREATE (:User {{id: i}})")
    });
    load(&mut db, USERS * PER_USER, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i MATCH (u:User {{id: i / {PER_USER}}}) \
             CREATE (u)-[:OWNS]->(:Doc {{i: i, e: [toFloat(i % 7), toFloat(i % 5), 1.0, 0.0]}})"
        )
    });
    let query = "MATCH (u:User {id: 3})-[:OWNS]->(d:Doc) \
                 WHERE vector_distance(d.e, [0.0, 0.0, 1.0, 0.0]) < 100.0 RETURN count(d) AS n";
    let stats = db.compute_stats();
    let plan = db.explain_plan(query, stats.as_ref()).expect("plan");
    let samples = measure(&db, query, PER_USER as i64);
    println!("-- pushdown: point lookup, {PER_USER} candidates after the traversal");
    println!(
        "  decision: {}",
        plan.explain_push_down_json()
            .unwrap_or_else(|| "none (no push-down decision in the plan)".into())
    );
    println!(
        "  p50={:>10.3?} p99={:>10.3?}  plan: {}",
        at(&samples, 500),
        at(&samples, 990),
        plan_shape(&db, query),
    );
}

fn main() {
    let only = std::env::var("PLANNER_REGRET").ok();
    let wants = |case: &str| only.as_deref().is_none_or(|o| o == case);
    if wants("anchor") {
        anchor();
    }
    if wants("conjunction") {
        conjunction();
    }
    if wants("skew") {
        skew();
    }
    if wants("history") {
        history();
    }
    if wants("pushdown") {
        pushdown();
    }
}
