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
//! - `scope`: fragments of a topic inside a user's authorized groups,
//!   written from the user and from the topic, narrow and wide scopes.
//! - `layers`: two indexed properties of a selected layer on a temporal
//!   label as corrections deepen one layer's history, now and at a past
//!   instant.
//! - `deep_history`: one identity with hundreds of versions among shallow
//!   ones: point reads now and in the past, an instant across all
//!   identities, and the planner's estimates.
//! - `joins`: two lists joined on a skewed hub, as one path from either end;
//!   the two-pattern form sharing the hub variable is checked against the
//!   generator and reported, timed only when its answer is right.
//!
//! Run: cargo bench -p coordinode-embed --bench planner_regret
//! One case alone: `PLANNER_REGRET=anchor` (or conjunction, skew, history,
//! pushdown, scope, layers, deep_history, joins).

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
        "CREATE INDEX big_g ON :Big(g)",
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
             CREATE (:Big {{id: i, g: CASE WHEN i % 2 = 0 THEN 0 ELSE i END}})-[:R]->(b)"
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
    // Both ends eligible, the cheaper one changing with the values: `g` is 0
    // on every even Big and the node's own number on every odd one. `g = 0`
    // with the hub (5 000 candidates from the hub against 25 000 from `g`)
    // is best started at Small; `g = 12345` with its leaf 345 (one candidate
    // against 50) at Big.
    for (g, small) in [(0usize, 0usize), (12_345, 345)] {
        let expect = (0..BIG)
            .filter(|&i| {
                let gi = if i % 2 == 0 { 0 } else { i };
                let si = if i % 10 == 0 { 0 } else { i % 1000 };
                gi == g && si == small
            })
            .count() as i64;
        compare(
            &db,
            &format!("both ends eligible, big g {g}, small id {small}"),
            &format!(
                "MATCH (a:Big {{g: {g}}})-[:R]->(b:Small {{id: {small}}}) RETURN count(a) AS n"
            ),
            &[(
                "written from small",
                &format!(
                    "MATCH (b:Small {{id: {small}}})<-[:R]-(a:Big {{g: {g}}}) RETURN count(a) AS n"
                ),
            )],
            expect,
            "id",
        );
    }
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

/// The topic of fragment `i` in [`scope`]: 7 on ten fragments, otherwise
/// `i % 5` (10 000 each).
fn topic(i: usize) -> usize {
    if i % 5_000 == 7 { 7 } else { i % 5 }
}

/// Retrieval inside an authorized scope: 50 000 fragments in 1 000 groups of
/// 50; user 0 is a member of group 0 only, user 1 of every group. Fragments
/// of a topic visible to a user, written from the user and from the topic.
/// A narrow scope with a common topic is best read from the user, a wide
/// scope with a rare topic from the topic index.
fn scope() {
    const FRAGMENTS: usize = 50_000;
    const PER_GROUP: usize = 50;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE UNIQUE INDEX user_id ON :User(id)",
        "CREATE UNIQUE INDEX group_id ON :Group(id)",
        "CREATE INDEX fragment_topic ON :Fragment(topic)",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    let groups = FRAGMENTS / PER_GROUP;
    db.execute_cypher(&format!(
        "UNWIND range(0, {}) AS i CREATE (:Group {{id: i}})",
        groups - 1
    ))
    .expect("groups");
    db.execute_cypher("CREATE (:User {id: 0}), (:User {id: 1})")
        .expect("users");
    db.execute_cypher("MATCH (u:User {id: 0}), (g:Group {id: 0}) CREATE (u)-[:MEMBER]->(g)")
        .expect("narrow member");
    db.execute_cypher("MATCH (u:User {id: 1}), (g:Group) CREATE (u)-[:MEMBER]->(g)")
        .expect("wide member");
    load(&mut db, FRAGMENTS, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i MATCH (g:Group {{id: i / {PER_GROUP}}}) \
             CREATE (:Fragment {{i: i, topic: CASE WHEN i % 5000 = 7 THEN 7 ELSE i % 5 END}})-[:IN_GROUP]->(g)"
        )
    });
    for (user, t) in [(0usize, 1usize), (1, 7), (1, 1), (0, 7)] {
        let visible = |i: usize| user == 1 || i / PER_GROUP == 0;
        let expect = (0..FRAGMENTS)
            .filter(|&i| visible(i) && topic(i) == t)
            .count() as i64;
        compare(
            &db,
            &format!("scope: user {user}, topic {t}"),
            &format!(
                "MATCH (u:User {{id: {user}}})-[:MEMBER]->(:Group)<-[:IN_GROUP]-(f:Fragment) \
                 WHERE f.topic = {t} RETURN count(f) AS n"
            ),
            &[(
                "written from topic",
                &format!(
                    "MATCH (f:Fragment {{topic: {t}}})-[:IN_GROUP]->(:Group)<-[:MEMBER]-(u:User {{id: {user}}}) \
                     RETURN count(f) AS n"
                ),
            )],
            expect,
            "i",
        );
    }
}

/// Selected-layer facts on a temporal label, two indexed properties, as
/// history deepens on one layer: 20 000 facts, `layer = i % 10`,
/// `p = i % 1000` (so `p = 13` implies `layer = 3`). Every fact of layer 3 is
/// corrected `depth` times; each correction is a new version, and the
/// indexes hold an entry per version. Checked now and at an instant before
/// every correction.
fn layers() {
    const N: usize = 20_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher(
        "CREATE NODE TYPE Fact TEMPORAL WITH \
         (i: INT, layer: INT, p: INT, q: INT, valid_from: INT, valid_to: INT)",
    )
    .expect("type");
    for ddl in [
        "CREATE INDEX fact_layer ON :Fact(layer)",
        "CREATE INDEX fact_p ON :Fact(p)",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i \
             CREATE (:Fact {{i: i, layer: i % 10, p: i % 1000, q: 0, valid_from: 0}})"
        )
    });
    let matches = |layer: usize, p: usize| {
        (0..N).filter(|&i| i % 10 == layer && i % 1000 == p).count() as i64
    };
    let mut depth = 0usize;
    for target in [0usize, 8] {
        while depth < target {
            db.execute_cypher(&format!(
                "MATCH (n:Fact {{layer: 3}}) SET n.q = {}",
                depth + 1
            ))
            .expect("correction");
            depth += 1;
        }
        for layer in [3usize, 4] {
            conjunct_pair(
                &db,
                &format!("layers depth {depth}: layer {layer}, p 13, now"),
                "Fact",
                ("layer", layer as i64),
                ("p", 13),
                matches(layer, 13),
            );
        }
        // The same facts at an instant before any correction.
        let past = "AND temporal_active_at(n, 1) RETURN count(n) AS n";
        compare(
            &db,
            &format!("layers depth {depth}: layer 3, p 13, at instant 1"),
            &format!("MATCH (n:Fact) WHERE n.layer = 3 AND n.p = 13 {past}"),
            &[
                (
                    "written p first",
                    &format!("MATCH (n:Fact) WHERE n.p = 13 AND n.layer = 3 {past}"),
                ),
                (
                    "index on layer",
                    &format!("MATCH (n:Fact {{layer: 3}}) WHERE n.p = 13 {past}"),
                ),
                (
                    "index on p",
                    &format!("MATCH (n:Fact {{p: 13}}) WHERE n.layer = 3 {past}"),
                ),
            ],
            matches(3, 13),
            "i",
        );
    }
}

/// One identity with a deep history among many shallow ones: 1 000
/// identities, identity 7 updated `depth` times (a version each). The point
/// read now and at an instant before every update, the same instant across
/// every identity, and the current scan, against the planner's estimates.
fn deep_history() {
    const N: usize = 1_000;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher(
        "CREATE NODE TYPE D TEMPORAL WITH (id: INT, v: INT, valid_from: INT, valid_to: INT)",
    )
    .expect("type");
    db.execute_cypher("CREATE UNIQUE INDEX d_id ON :D(id)")
        .expect("index");
    load(&mut db, N, |s, e| {
        format!("UNWIND range({s}, {e}) AS i CREATE (:D {{id: i, v: 0, valid_from: 0}})")
    });
    println!("-- deep history: {N} temporal identities, identity 7 updated `depth` times");
    let mut depth = 0usize;
    for target in [0usize, 16, 256] {
        while depth < target {
            db.execute_cypher(&format!("MATCH (n:D {{id: 7}}) SET n.v = {}", depth + 1))
                .expect("update");
            depth += 1;
        }
        for (name, query, expect) in [
            ("point now", "MATCH (n:D {id: 7}) RETURN count(n) AS n", 1),
            (
                "point at instant 1",
                "MATCH (n:D {id: 7}) WHERE temporal_active_at(n, 1) RETURN count(n) AS n",
                1,
            ),
            (
                "all at instant 1",
                "MATCH (n:D) WHERE temporal_active_at(n, 1) RETURN count(n) AS n",
                N as i64,
            ),
            ("all now", "MATCH (n:D) RETURN count(n) AS n", N as i64),
        ] {
            let samples = measure(&db, query, expect);
            println!(
                "  depth {depth:>3} {name:<18} p50={:>10.3?} p99={:>10.3?} est.rows={:>7} actual={expect}",
                at(&samples, 500),
                at(&samples, 990),
                estimated_rows(&db, query),
            );
        }
    }
}

/// The hub of `:A` node `i` in [`joins`]: hub 0 for nine in ten, the other
/// tenth spread over hubs 1..=49.
fn hub_a(i: usize) -> usize {
    if i.is_multiple_of(10) {
        1 + (i / 10) % 49
    } else {
        0
    }
}

/// Two patterns joined on a skewed hub: 1 000 `:A` point at 50 hubs, 900 of
/// them at hub 0; 1 000 `:B` spread evenly (`i % 50`). `k = i % 100` on both
/// selects ten nodes. Written as two patterns in both orders and as one path
/// from either end.
fn joins() {
    const N: usize = 1_000;
    const HUBS: usize = 50;
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE UNIQUE INDEX h_id ON :H(id)",
        "CREATE INDEX a_k ON :A(k)",
        "CREATE INDEX b_k ON :B(k)",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    db.execute_cypher(&format!(
        "UNWIND range(0, {}) AS i CREATE (:H {{id: i}})",
        HUBS - 1
    ))
    .expect("hubs");
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i \
             MATCH (h:H {{id: CASE WHEN i % 10 = 0 THEN 1 + (i / 10) % 49 ELSE 0 END}}) \
             CREATE (:A {{i: i, k: i % 100}})-[:R]->(h)"
        )
    });
    load(&mut db, N, |s, e| {
        format!(
            "UNWIND range({s}, {e}) AS i MATCH (h:H {{id: i % {HUBS}}}) \
             CREATE (:B {{i: i, k: i % 100}})-[:R]->(h)"
        )
    });
    for (x, y) in [(1usize, 0usize), (0, 1), (1, 5)] {
        let expect: i64 = (0..N)
            .filter(|&a| a % 100 == x)
            .map(|a| {
                (0..N)
                    .filter(|&b| b % 100 == y && b % HUBS == hub_a(a))
                    .count() as i64
            })
            .sum();
        // The two-pattern forms are reported, not timed: a result that
        // differs from the generator's is a failed run, kept visible and out
        // of the ratios.
        for (name, query) in [
            (
                "two patterns",
                format!(
                    "MATCH (a:A {{k: {x}}})-[:R]->(h:H), (b:B {{k: {y}}})-[:R]->(h) RETURN count(b) AS n"
                ),
            ),
            (
                "two patterns swapped",
                format!(
                    "MATCH (b:B {{k: {y}}})-[:R]->(h:H), (a:A {{k: {x}}})-[:R]->(h) RETURN count(b) AS n"
                ),
            ),
        ] {
            let rows = db
                .execute_cypher_shared(&query, None, None, None, None)
                .expect("statement")
                .rows;
            let got = count(&rows);
            println!(
                "-- joins: a.k {x}, b.k {y}, {name}: {got} rows, expected {expect}{}",
                if got == expect {
                    ""
                } else {
                    "  FAILED (not timed)"
                }
            );
        }
        compare(
            &db,
            &format!("joins: a.k {x}, b.k {y}"),
            &format!(
                "MATCH (a:A {{k: {x}}})-[:R]->(h:H)<-[:R]-(b:B {{k: {y}}}) RETURN count(b) AS n"
            ),
            &[(
                "written from b",
                &format!(
                    "MATCH (b:B {{k: {y}}})-[:R]->(h:H)<-[:R]-(a:A {{k: {x}}}) RETURN count(b) AS n"
                ),
            )],
            expect,
            "i",
        );
    }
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
    if wants("scope") {
        scope();
    }
    if wants("layers") {
        layers();
    }
    if wants("deep_history") {
        deep_history();
    }
    if wants("joins") {
        joins();
    }
}
