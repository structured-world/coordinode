//! The lifecycle of an asynchronous vector-index build: who owns it, when it
//! stops, and what it is allowed to write.
//!
//! A build outliving the statement that started it used to write the index
//! definition from a detached thread — progress checkpoints every thousand
//! nodes, then a terminal state. Any later statement touching that index drew
//! its read snapshot before those writes landed, so conflict detection read
//! them as a concurrent transaction and rejected the statement. Both tests
//! here exercise that boundary from the two directions it can be crossed.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_embed::Database;
use coordinode_query::index::vector_build::BEFORE_HAND_OVER;

/// How long the scan of a few hundred vectors is given. Only stops a build
/// that never gets through it from hanging the run.
const SCANNED: std::time::Duration = std::time::Duration::from_secs(60);

/// Back-to-back CREATE / DROP of the same index must never collide with its
/// own build. The loop is what makes it a test: the failure is a race, and a
/// single pass hits it only when the machine is loaded enough for the build's
/// write to slip past the next statement's snapshot.
#[test]
fn create_drop_cycle_never_conflicts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");

    for i in 0..500 {
        let name = format!("idx_{i}");
        db.execute_cypher(&format!(
            "CREATE VECTOR INDEX {name} ON :Item(embedding) OPTIONS {{metric: \"cosine\"}}"
        ))
        .unwrap_or_else(|e| panic!("create #{i}: {e:?}"));
        db.execute_cypher(&format!("DROP VECTOR INDEX {name}"))
            .unwrap_or_else(|e| panic!("drop #{i}: {e:?}"));
    }
}

/// Dropping an index whose build is still running must cancel that build, and
/// the cancelled build must not resurrect the definition it was working on:
/// reopening the database has to find the index gone.
#[test]
fn drop_cancels_a_running_build_and_it_stays_dropped() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open db");

        // Enough vectors that the backfill is still scanning when the DROP
        // arrives — a build that finished first would prove nothing.
        db.execute_cypher(
            "UNWIND range(1, 4000) AS i \
             CREATE (:Item {embedding: [toFloat(i), 1.0, 2.0]})",
        )
        .expect("seed vectors");

        db.execute_cypher(
            "CREATE VECTOR INDEX live_build ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
        )
        .expect("create vector index");

        // Held, the build cannot finish, so it is running when looked at
        // however fast the machine is.
        {
            let registry = db.vector_index_registry();
            let graph = registry.get("Item", "embedding").expect("the index");
            let _hold = graph.read().expect("the graph");
            assert!(
                !db.index_builds().is_empty(),
                "the build should still be running for this test to mean anything"
            );
        }

        db.execute_cypher("DROP VECTOR INDEX live_build")
            .expect("drop while building");

        assert!(
            db.index_builds().is_empty(),
            "DROP returned while its index's build was still running"
        );

        // A cancelled build that was going to write anyway would do it within
        // this window; the reopen below is what catches it if it did.
        std::thread::sleep(std::time::Duration::from_millis(300));
    }

    let mut reopened = Database::open(dir.path()).expect("reopen db");
    // Re-creating under the same name proves the old definition is really
    // gone: a resurrected one would still occupy (label, property).
    reopened
        .execute_cypher(
            "CREATE VECTOR INDEX live_build ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
        )
        .expect("re-create after the cancelled build");
}

/// Deterministic 8-dimensional vector for row `i`, each coordinate an
/// independent uniform draw (splitmix64). Coordinates derived from one hash
/// of `i` put the rows on a low-dimensional curve, where an approximate
/// index misses its own points for reasons that have nothing to do with
/// what is tested here.
fn spread_vector(i: usize) -> String {
    (0..8u64)
        .map(|d| {
            let mut z = (i as u64)
                .wrapping_mul(8)
                .wrapping_add(d)
                .wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            format!("{:.6}", (z >> 11) as f64 / (1u64 << 53) as f64)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The rows one statement wrote and the commit it was acknowledged with.
struct Batch {
    rows: std::ops::Range<usize>,
    commit_ts: u64,
}

/// Write the rows of `range` in one statement, which runs as
/// [`Database::execute_cypher`] runs it, and hold it to its own count.
fn create_items(db: &mut Database, range: std::ops::Range<usize>) -> Batch {
    let rows = range
        .clone()
        .map(|i| format!("{{ext_id: {i}, embedding: [{}]}}", spread_vector(i)))
        .collect::<Vec<_>>()
        .join(", ");
    let written = db
        .execute_cypher_full(
            &format!(
                "UNWIND [{rows}] AS row \
                 CREATE (:Item {{ext_id: row.ext_id, embedding: row.embedding}})"
            ),
            None,
            None,
            None,
            None,
        )
        .expect("create items")
        .write_stats;
    assert_eq!(
        written.nodes_created,
        range.len() as u64,
        "nodes created for the rows {range:?}, committed at {:?}",
        written.commit_ts
    );
    Batch {
        rows: range,
        commit_ts: written.commit_ts.expect("the commit of a write"),
    }
}

/// The rows and node ids `result` holds, by row.
fn rows_and_ids(result: &[coordinode_query::executor::row::Row]) -> Vec<(usize, u64)> {
    let mut ids: Vec<(usize, u64)> = result
        .iter()
        .map(|r| {
            let field = |name: &str| r.get(name).and_then(|v| v.as_int()).expect(name);
            (
                usize::try_from(field("row")).expect("rows are not negative"),
                u64::try_from(field("id")).expect("node ids are not negative"),
            )
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// The node id of every item written as a row from `from` on, by row, in one
/// scan of the label, and the timestamp that scan read at. The statement runs
/// as [`Database::execute_cypher`] runs it, under the handle's own defaults.
fn node_ids_from(db: &mut Database, from: usize) -> (Vec<(usize, u64)>, u64) {
    let read = db
        .execute_cypher_full(
            &format!("MATCH (n:Item) WHERE n.ext_id >= {from} RETURN n.ext_id AS row, id(n) AS id"),
            None,
            None,
            None,
            None,
        )
        .expect("look up items");
    let read_ts = read.write_stats.read_ts.expect("the view read");
    (rows_and_ids(&read.rows), read_ts)
}

/// Why the label scan that returned `found` at `read_ts` lacks some of the
/// rows of `written`: whether each batch it lacks was acknowledged with a
/// commit above the view, or with one in it and was missed. That much rests on
/// the scan and the acknowledgements alone; the reads repeated after it are
/// for the failure's message, and one that is refused says nothing of what is
/// stored.
fn describe_missing_rows(
    db: &Database,
    written: &[Batch],
    found: &[(usize, u64)],
    read_ts: u64,
) -> String {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel, Readiness};
    use coordinode_embed::DatabaseError;

    let from = written.first().map_or(0, |batch| batch.rows.start);
    let missing_of = |rows: &[(usize, u64)]| -> Vec<usize> {
        written
            .iter()
            .flat_map(|batch| batch.rows.clone())
            .filter(|row| rows.binary_search_by_key(row, |&(r, _)| r).is_err())
            .collect()
    };
    let missing = missing_of(found);
    let batches: Vec<String> = written
        .iter()
        .filter_map(|Batch { rows, commit_ts }| {
            let lacking = missing.iter().filter(|row| rows.contains(row)).count();
            let side = if *commit_ts > read_ts {
                "above the view"
            } else {
                "within the view"
            };
            (lacking > 0).then(|| {
                format!(
                    "{lacking} of the {} rows {rows:?}, committed at {commit_ts}, {side}",
                    rows.len()
                )
            })
        })
        .collect();
    let repeated: Vec<usize> = found
        .windows(2)
        .filter(|pair| pair[0].0 == pair[1].0)
        .map(|pair| pair[0].0)
        .collect();

    // None of these waits for a view that is not there.
    let missing_in = |pattern: &str, at: Option<u64>| -> Result<Vec<usize>, DatabaseError> {
        let concern = ReadConcern {
            level: at.map_or(ReadConcernLevel::Local, |_| ReadConcernLevel::Snapshot),
            at_timestamp: at,
            readiness: Readiness::Immediate,
            ..ReadConcern::default()
        };
        db.execute_cypher_shared(
            &format!(
                "MATCH {pattern} WHERE n.ext_id >= {from} RETURN n.ext_id AS row, id(n) AS id"
            ),
            None,
            None,
            Some(&concern),
            None,
        )
        .map(|read| missing_of(&rows_and_ids(&read.rows)))
    };
    // Without a label every record of the shard is read, no posting is.
    let records_at_view = missing_in("(n)", Some(read_ts));
    let label_at_view = missing_in("(n:Item)", Some(read_ts));
    let label_now = missing_in("(n:Item)", None);
    format!(
        "the label scan read at {read_ts} and lacks: {batches:#?}\n\
         missing rows: {missing:?}\n\
         repeated rows: {repeated:?}\n\
         missing at the same view, reading every record: {records_at_view:?}\n\
         missing at the same view, reading the label again: {label_at_view:?}\n\
         missing at a new view, reading the label: {label_now:?}"
    )
}

/// Statements that keep committing for the whole length of a build, each in
/// its own transaction, some before the handover and some after: every
/// vector they wrote is in the index's graph once the worker has folded what
/// applied. Membership is checked on the graph itself: a nearest-neighbour
/// search is approximate and misses a point now and then (1 in 24,900 seen)
/// for reasons unrelated to whether the build kept the write.
#[test]
fn every_write_across_a_build_is_in_the_index() {
    writes_across_a_build_are_in_the_index(1000);
}

/// The same at scale: a build long enough for many statements to commit on
/// both sides of the handover.
#[test]
fn every_write_across_a_long_build_is_in_the_index() {
    writes_across_a_build_are_in_the_index(6000);
}

fn writes_across_a_build_are_in_the_index(n: usize) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");
    for start in (0..n).step_by(500) {
        create_items(&mut db, start..start + 500);
    }
    let (scanned, finish) = super::helpers::hold_at(&BEFORE_HAND_OVER);
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
         OPTIONS {m: 16, ef_construction: 100, metric: \"euclidean\", dimensions: 8, \
         online_during_build: \"partial-recall\"}",
    )
    .expect("create vector index");

    let mut late = n;
    let mut written = Vec::new();
    // Writes land while the build scans, then with the scan done and the
    // build stopped before its handover, so some come between the two
    // however fast the machine builds; the rest go on until the build is
    // done. A build that ends without stopping there leaves nothing to wait
    // for.
    while scanned.try_recv().is_err() {
        assert!(
            !db.index_builds().is_empty(),
            "the build ended before its handover"
        );
        written.push(create_items(&mut db, late..late + 20));
        late += 20;
    }
    let health = db
        .vector_index_registry()
        .health_handle("Item", "embedding")
        .expect("the build's health");
    assert!(
        health.snapshot().is_rebuilding(),
        "the build is not held before its handover"
    );
    for _ in 0..2 {
        written.push(create_items(&mut db, late..late + 20));
        late += 20;
    }
    drop(finish);
    while !db.index_builds().is_empty() {
        written.push(create_items(&mut db, late..late + 20));
        late += 20;
    }

    let (ids, read_ts) = node_ids_from(&mut db, n);
    assert!(
        ids.iter().map(|&(row, _)| row).eq(n..late),
        "{} rows read of {} written across the build:\n{}",
        ids.len(),
        late - n,
        describe_missing_rows(&db, &written, &ids, read_ts)
    );
    let registry = db.vector_index_registry();
    // The embedded database keeps its nodes on shard 1.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !registry.delta(1).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the vector worker did not fold the applied writes within 60 s"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let handle = registry.get("Item", "embedding").expect("the index");
    let graph = handle.read().expect("the graph");
    let missing: Vec<usize> = ids
        .iter()
        .filter(|&&(_, id)| !graph.contains(id))
        .map(|&(i, _)| i)
        .collect();
    drop(graph);
    assert!(
        missing.is_empty(),
        "{} of {} vectors written across the build are not in the index: {missing:?}",
        missing.len(),
        late - n
    );
    let plan = db
        .explain_cypher(&format!(
            "MATCH (n:Item) WITH *, vector_distance(n.embedding, [{}]) AS d \
             ORDER BY d ASC LIMIT 1 RETURN n.ext_id",
            spread_vector(0)
        ))
        .expect("explain");
    assert!(
        plan.contains("HnswScan"),
        "searched without the index:\n{plan}"
    );
}

/// The bound on waiting for a building index belongs to the caller: the
/// session's bound applies to a query that names none, and a query's own hint
/// wins over it. The build is held, not raced: it stops before its handover,
/// so it cannot turn ready while the test holds it. Held, a read under the
/// session's zero bound is refused at once, and one with its own bound is
/// refused only after waiting that bound out; let go, the read with its own
/// bound is served.
#[test]
fn a_query_hint_bounds_the_wait_over_the_session() {
    const HINTED: std::time::Duration = std::time::Duration::from_millis(300);
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");
    create_items(&mut db, 0..500);
    db.execute_cypher("SET vector_build_wait = '0ms'")
        .expect("session bound");
    let (scanned, finish) = super::helpers::hold_at(&BEFORE_HAND_OVER);
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
         OPTIONS {m: 16, ef_construction: 100, metric: \"euclidean\", dimensions: 8}",
    )
    .expect("create vector index");
    let search = format!(
        "MATCH (n:Item) WITH *, vector_distance(n.embedding, [{}]) AS d \
         ORDER BY d ASC LIMIT 1 RETURN n.ext_id AS ext_id",
        spread_vector(7)
    );
    let health = db
        .vector_index_registry()
        .health_handle("Item", "embedding")
        .expect("the build's health");

    scanned.recv_timeout(SCANNED).expect("the build scanned");
    assert!(
        health.snapshot().is_rebuilding(),
        "the build is not held before its handover"
    );
    let refused = db.execute_cypher(&search);
    assert!(
        refused.is_err(),
        "the session's zero bound refuses the building index: {refused:?}"
    );
    let asked = std::time::Instant::now();
    let outwaited = db.execute_cypher(&format!("{search} /*+ vector_build_wait('300ms') */"));
    assert!(
        outwaited.is_err(),
        "a held build cannot be served within the query's bound: {outwaited:?}"
    );
    assert!(
        asked.elapsed() >= HINTED,
        "the query's own bound was waited out, not the session's zero ({:?})",
        asked.elapsed()
    );
    drop(finish);

    let served = db
        .execute_cypher(&format!("{search} /*+ vector_build_wait('10m') */"))
        .expect("the query's own bound waits for the build");
    assert_eq!(
        served
            .first()
            .and_then(|row| row.get("ext_id"))
            .and_then(|v| v.as_int()),
        Some(7)
    );
}

/// Writes that land WHILE the index is building must end up in it.
///
/// While a build runs the writer leaves the index alone: batching the vectors
/// through the build is much cheaper per vector than encoding and linking one
/// at a time. What makes that safe is the build's tap of applied writes, which
/// delivers everything that lands after the scan's snapshot and is folded in
/// until nothing is left, and only then hands maintenance back to the
/// writers. Without it those writes would simply be missing from the graph.
#[test]
fn writes_during_a_build_are_drained_into_the_index() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");

    db.execute_cypher(
        "UNWIND range(1, 500) AS i CREATE (:Doc {tag: 'seed', embedding: [toFloat(i), 0.0, 0.0]})",
    )
    .expect("seed vectors");

    let (scanned, finish) = super::helpers::hold_at(&BEFORE_HAND_OVER);
    db.execute_cypher(
        "CREATE VECTOR INDEX doc_emb ON :Doc(embedding) OPTIONS {metric: \"cosine\", online_during_build: \"block\"}",
    )
    .expect("create vector index");

    // The scan is over and its tap open when the late vectors land, however
    // fast the machine is: only the tap can place them. The build waits at a
    // step of its own, not for a lock on its graph: the write reads that graph
    // to be admitted, and would wait behind a build waiting to change it.
    let registry = db.vector_index_registry();
    let graph = registry.get("Doc", "embedding").expect("the index");
    let health = registry
        .health_handle("Doc", "embedding")
        .expect("the build's health");
    scanned.recv_timeout(SCANNED).expect("the build scanned");
    assert!(
        health.snapshot().is_rebuilding(),
        "the build is not held before its handover"
    );
    db.execute_cypher(
        "UNWIND range(1, 200) AS i \
         CREATE (:Doc {tag: 'late', embedding: [0.0, toFloat(i), 0.0]})",
    )
    .expect("write during build");
    drop(finish);

    // The build's own end; the bound only stops a hung build from hanging
    // the run.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(600);
    while health.snapshot().is_rebuilding() {
        assert!(
            std::time::Instant::now() < deadline,
            "the build never ended"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    // Every late vector is in the graph itself, looked up by node, and a
    // search of the graph reaches them: the nearest to the direction they
    // all share is a late node, which no seed vector (all along the first
    // axis) can be. A search answered from the label's records would prove
    // nothing about the graph.
    let late: std::collections::HashSet<u64> = db
        .execute_cypher("MATCH (n:Doc {tag: 'late'}) RETURN id(n) AS id")
        .expect("late nodes")
        .iter()
        .filter_map(|row| row.get("id").and_then(|v| v.as_int()))
        .map(|id| id as u64)
        .collect();
    assert_eq!(late.len(), 200);
    let graph = graph.read().expect("the graph");
    assert_eq!(
        graph.len(),
        700,
        "every seed and late vector is in the graph"
    );
    assert!(
        late.iter().all(|id| graph.contains(*id)),
        "a vector written during the build was not folded into the index"
    );
    let hits = graph
        .search(&[0.0, 1.0, 0.0], 1)
        .expect("an evaluable query");
    assert!(
        hits.first().is_some_and(|hit| late.contains(&hit.id)),
        "the graph's search does not reach the late vectors: {hits:?}"
    );
}
