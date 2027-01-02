//! Integration tests: VectorIndexRegistry + CREATE/DROP VECTOR INDEX DDL.
//!
//! Tests the full vector index lifecycle through Database:
//! - CREATE VECTOR INDEX DDL registers an HNSW index and backfills existing nodes
//! - EXPLAIN after CREATE shows "HnswScan(<name>)"
//! - EXPLAIN without index shows "BruteForce"
//! - EXPLAIN: label/property mismatch does NOT use the index
//! - DROP VECTOR INDEX removes the index
//! - After DROP, EXPLAIN reverts to "BruteForce"
//! - Duplicate CREATE on same (label, property) returns error
//! - DROP then re-CREATE works
//! - SET updates HNSW — updated vector is searchable
//! - DETACH DELETE removes node from HNSW
//! - REMOVE property removes from HNSW
//! - Persistence: index survives Database close+reopen

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel, Readiness};
use coordinode_embed::Database;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

/// Whether the vector worker has taken every applied commit. Says nothing of
/// the graphs: a commit is taken as well when the graph's build is left to
/// put it in, or when the graph was filled before its label had an identity
/// and is yet to be filled anew.
pub(super) fn commits_taken(db: &Database) -> bool {
    // The embedded database keeps its nodes on shard 1.
    db.vector_index_registry().delta(1).is_empty()
}

/// The vector indexes whose graph is not whole for the interpretation of
/// their label in force, with what each holds and its health.
///
/// What a graph is filled for is read before its health: a build puts the
/// health back to rebuilding before it records what it fills the graph for,
/// so an index ready after that record was seen is one whose build ended.
fn unfilled(db: &Database) -> Vec<String> {
    use coordinode_query::index::{membership::label_carriers, selection::Held};
    let registry = db.vector_index_registry();
    registry
        .all_definitions()
        .iter()
        .filter_map(|def| {
            let held = registry.held(&def.label, def.property());
            let health = registry.health_snapshot(&def.label, def.property());
            let in_force = label_carriers(db.engine(), &def.label).expect("carriers");
            // An index without a record follows the interpretation in force.
            let current = held
                .as_ref()
                .is_none_or(|held| *held == Held::built(in_force));
            let whole = current && health.as_ref().is_some_and(|health| health.is_ready());
            (!whole).then(|| format!("{def}: holds {held:?}, {health:?}"))
        })
        .collect()
}

/// Wait until every vector graph is whole and has every applied commit, for
/// a test whose subject is the graph itself: a search does not need it, it
/// answers what the graph lacks from the store exactly.
pub(super) fn await_folded(db: &Database) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        // The commits last: one a build was left to put in is taken before
        // that build ends, one landing after it is folded by the worker.
        let unfilled = unfilled(db);
        let taken = commits_taken(db);
        if unfilled.is_empty() && taken {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "within 120 s: every commit taken {taken}, graphs not whole {unfilled:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

// ── Writes the index has not folded ──────────────────────────────────

/// Hold the vector indexes' coverage on a subscription whose events are
/// never released, as a worker that has folded nothing since this call
/// would; the real worker's folds are waited out so they cannot overwrite
/// what a test plants in the graph afterwards.
struct HeldCoverage {
    _held: coordinode_storage::engine::applied::AppliedSubscription,
    worker: std::sync::Arc<coordinode_query::index::IndexCoverage>,
}

impl HeldCoverage {
    fn hold(db: &Database, capacity: usize) -> Self {
        let registry = db.vector_index_registry();
        let worker = registry.coverage().expect("the worker's coverage");
        let held = db.engine().subscribe_applied_retained(
            coordinode_storage::engine::partition::Partition::Node,
            capacity,
        );
        registry.set_coverage(std::sync::Arc::new(
            coordinode_query::index::IndexCoverage::new(held.position()),
        ));
        Self {
            _held: held,
            worker,
        }
    }

    /// Wait until the graphs are whole and the real worker has folded every
    /// commit: a build still running would leave out, or write over, what a
    /// test plants.
    fn await_worker(&self, db: &Database) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let unfilled = unfilled(db);
            if unfilled.is_empty() && self.worker.delta(1).is_empty() {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the worker never folded; graphs not whole {unfilled:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

/// The bound of a statement over every write acknowledged by now.
pub(super) fn over_writes(db: &Database) -> ReadConcern {
    ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(db.causal_receipt()),
        ..ReadConcern::default()
    }
}

/// Run `query` over every write acknowledged before it. A statement without a
/// bound may stand on a view below a commit still in flight, an index build's
/// among them, and leave out writes acknowledged after that one began.
pub(super) fn after_writes(
    db: &Database,
    query: &str,
) -> Result<Vec<std::collections::BTreeMap<String, Value>>, DatabaseError> {
    db.execute_cypher_shared(query, None, None, Some(&over_writes(db)), None)
        .map(|result| result.rows)
}

fn embed_id(db: &mut Database, name: &str) -> coordinode_core::graph::node::NodeId {
    let rows = after_writes(
        db,
        &format!("MATCH (n:Embed {{name: '{name}'}}) RETURN id(n) AS id"),
    )
    .expect("id");
    match rows[0].get("id") {
        Some(Value::Int(id)) => coordinode_core::graph::node::NodeId::from_raw(*id as u64),
        other => panic!("no id for {name}: {other:?}"),
    }
}

/// The nearest names to `[1, 0, 0]` by the index's access path, with the
/// distance the query computed.
fn nearest(db: &mut Database, k: usize) -> Vec<(String, f64)> {
    let query = format!(
        "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT {k} RETURN n.name AS name, d"
    );
    let plan = db.explain_cypher(&query).expect("explain");
    // The operator itself: a `VectorTopK` names the same strategy inside its
    // own line.
    assert!(
        plan.lines()
            .any(|line| line.trim_start().starts_with("HnswScan(")),
        "not the index path:\n{plan}"
    );
    after_writes(db, &query)
        .expect("search")
        .into_iter()
        .map(|row| {
            let name = match row.get("name") {
                Some(Value::String(s)) => s.clone(),
                other => panic!("name: {other:?}"),
            };
            let d = match row.get("d") {
                Some(Value::Float(d)) => *d,
                other => panic!("distance: {other:?}"),
            };
            (name, d)
        })
        .collect()
}

fn names(found: &[(String, f64)]) -> Vec<&str> {
    found.iter().map(|(n, _)| n.as_str()).collect()
}

/// An index search never waits for the vector worker: the nodes written by
/// commits it has not folded are read from the store and ranked by their
/// exact distance beside the index's hits, their index entries left out. The
/// graph here holds stale vectors for each of them, as a lagging worker
/// leaves it: a moved node, a deleted one, and none for a new one.
#[test]
fn an_index_search_answers_unfolded_writes_from_the_store() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    for (name, v) in [
        ("moved", "[1.0, 0.0, 0.0]"),
        ("doomed", "[0.95, 0.05, 0.0]"),
        ("stay", "[0.5, 0.5, 0.0]"),
    ] {
        db.execute_cypher(&format!("CREATE (:Embed {{name: '{name}', vec: {v}}})"))
            .expect("create");
    }
    let (moved, doomed) = (embed_id(&mut db, "moved"), embed_id(&mut db, "doomed"));

    let held = HeldCoverage::hold(&db, 1024);
    after_writes(
        &db,
        "MATCH (n:Embed {name: 'moved'}) SET n.vec = [0.0, 0.0, 1.0]",
    )
    .expect("move");
    after_writes(&db, "MATCH (n:Embed {name: 'doomed'}) DETACH DELETE n").expect("delete");
    db.execute_cypher("CREATE (:Embed {name: 'fresh', vec: [0.9, 0.0, 0.0]})")
        .expect("create fresh");
    held.await_worker(&db);
    db.vector_index_registry()
        .on_vectors_written(
            "Embed",
            "vec",
            vec![
                (moved, vec![1.0, 0.0, 0.0]),
                (doomed, vec![0.95, 0.05, 0.0]),
            ],
        )
        .unwrap();

    let found = nearest(&mut db, 3);
    assert_eq!(names(&found), ["fresh", "stay", "moved"], "{found:?}");
    assert!((found[0].1 - 0.1).abs() < 1e-6, "{found:?}");
    assert!(
        (found[2].1 - 2f64.sqrt()).abs() < 1e-6,
        "moved is ranked where it is now"
    );
}

/// `LIMIT 0` through the index is an empty page, as it is without one: the
/// index holds a hit here, and none of it is asked for.
#[test]
fn an_index_search_for_no_rows_answers_an_empty_page() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    db.execute_cypher("CREATE (:Embed {name: 'only', vec: [1.0, 0.0, 0.0]})")
        .expect("create");
    await_folded(&db);
    assert_eq!(names(&nearest(&mut db, 1)), ["only"]);
    assert!(nearest(&mut db, 0).is_empty());
}

/// An ordinary read leaves out a write acknowledged before it while an
/// earlier commit is in flight; the same read bounded by that write is not
/// ready until both are complete, and then finds it.
#[test]
fn a_read_bounded_by_a_write_finds_it_past_an_earlier_commit_in_flight() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'first'})")
        .expect("seed");
    let pending = std::sync::Arc::clone(db.engine().pending_commits());
    let oracle = db.engine().oracle().expect("the store's clock");
    let (_, earlier) = pending
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("an earlier commit in flight");
    db.execute_cypher("CREATE (:Embed {name: 'moved'})")
        .expect("create");
    let seek = "MATCH (n:Embed {name: 'moved'}) RETURN id(n) AS id";
    let unbounded = db.execute_cypher(seek).expect("an ordinary read");
    assert!(unbounded.is_empty(), "the view stands below both commits");

    // Refused rather than waited for, so no timing decides what this shows.
    let immediate = ReadConcern {
        readiness: Readiness::Immediate,
        ..over_writes(&db)
    };
    let refused = db.execute_cypher_shared(seek, None, None, Some(&immediate), None);
    assert!(
        matches!(refused, Err(DatabaseError::ReadNotReady { .. })),
        "the bound needs both commits: {refused:?}"
    );

    drop(earlier);
    let bounded = after_writes(&db, seek).expect("bounded by the write");
    assert_eq!(bounded.len(), 1);
}

/// A filtered top-k over enough rows to use the index answers the rows of
/// nodes written since the index's position by their exact distance, not by
/// what the graph holds for them.
#[test]
fn a_filtered_top_k_ranks_unfolded_writes_by_their_rows() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    // Enough far-away rows that the filtered top-k takes the index path.
    db.execute_cypher(
        "UNWIND range(1, 1000) AS i \
         CREATE (:Embed {name: 'far' + toString(i), kind: 'k', vec: [0.0, 5.0 + i * 0.001, 0.0]})",
    )
    .expect("bulk create");
    db.execute_cypher("CREATE (:Embed {name: 'moved', kind: 'k', vec: [1.0, 0.0, 0.0]})")
        .expect("create moved");
    let moved = embed_id(&mut db, "moved");
    let held = HeldCoverage::hold(&db, 4096);
    after_writes(
        &db,
        "MATCH (n:Embed {name: 'moved'}) SET n.vec = [0.0, 0.0, 1.0]",
    )
    .expect("move");
    db.execute_cypher("CREATE (:Embed {name: 'fresh', kind: 'k', vec: [0.9, 0.0, 0.0]})")
        .expect("create fresh");
    held.await_worker(&db);
    db.vector_index_registry()
        .on_vectors_written("Embed", "vec", vec![(moved, vec![1.0, 0.0, 0.0])])
        .unwrap();

    let rows = after_writes(
        &db,
        "MATCH (n:Embed) WHERE n.kind = 'k' \
         WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 3 RETURN n.name AS name",
    )
    .expect("search");
    let found: Vec<String> = rows
        .into_iter()
        .filter_map(|row| match row.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    // The graph still places `moved` at distance 0; its row says 1.414,
    // behind the new node and ahead of the nearest index hit (5.1).
    assert_eq!(found, ["fresh", "moved", "far1"]);
}

/// A transaction's index search ranks its own uncommitted vectors where they
/// are now; a search outside it, and after rollback, ranks the committed ones.
#[test]
fn a_transaction_ranks_its_own_uncommitted_vectors() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    db.execute_cypher("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})")
        .expect("create near");
    db.execute_cypher("CREATE (:Embed {name: 'far', vec: [0.0, 1.0, 0.0]})")
        .expect("create far");
    await_folded(&db);

    let query = "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                 ORDER BY d LIMIT 1 RETURN n.name AS name";
    let first = |rows: Vec<std::collections::BTreeMap<String, Value>>| match rows[0].get("name") {
        Some(Value::String(s)) => s.clone(),
        other => panic!("name: {other:?}"),
    };

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        "MATCH (n:Embed {name: 'near'}) SET n.vec = [0.0, 0.0, 5.0]",
        None,
    )
    .expect("move near away");
    db.execute_in_transaction(
        tx,
        "CREATE (:Embed {name: 'new', vec: [0.9, 0.0, 0.0]})",
        None,
    )
    .expect("create new");
    let inside = first(
        db.execute_in_transaction(tx, query, None)
            .expect("search inside"),
    );
    assert_eq!(inside, "new");
    let outside = first(db.execute_cypher(query).expect("search outside"));
    if outside != "near" {
        panic!(
            "the search outside the open transaction ranked {outside:?} first, not \"near\"; {}",
            ranking_evidence(&mut db)
        );
    }

    db.rollback_transaction(tx).expect("rollback");
    let after = first(db.execute_cypher(query).expect("search after"));
    if after != "near" {
        panic!(
            "the search after rollback ranked {after:?} first, not \"near\"; {}",
            ranking_evidence(&mut db)
        );
    }
}

/// An index created over a label no node carries yet is built under no
/// carriers; the label's first node makes the worker rebuild it under the
/// carriers now in force. The build its CREATE started, held here between
/// handing the index over and folding what its tap delivered, must not fold
/// that node out of the graph the rebuild put it in: a search would then
/// miss a committed node.
#[test]
fn a_rebuild_is_not_undone_by_the_build_it_replaces() {
    a_first_node_stays_indexed_past_a_build_held_at(
        &coordinode_query::index::vector_build::BEFORE_TAKE,
    );
}

/// A type comes to imply the indexed label while the index's CREATE build is
/// held before it hands the index over: the type's stored nodes the change
/// adds to the index must be in it once the build ended, not left to a
/// build that judges them by the carriers it began with.
#[test]
fn a_change_followed_during_a_build_keeps_its_gained_nodes() {
    use coordinode_query::index::vector_build::BEFORE_HAND_OVER;
    let (mut db, _dir) = open_db();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})",
        "CREATE (:Task {title: 'task', emb: [1.0, 0.0]})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let (reached_tx, reached) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_HAND_OVER.lock() = Some(Box::new(move |token| {
        reached_tx.send(()).expect("test waits");
        while !token.is_cancelled()
            && matches!(
                released.recv_timeout(std::time::Duration::from_millis(10)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            )
        {}
    }));
    db.execute_cypher(r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#)
        .expect("create index");
    reached
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the CREATE build reaches its hand-over");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("Task comes to imply Thing");
    drop(release);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !db.vector_index_registry().running_builds().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the CREATE build never ended"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    await_folded(&db);
    let rows = db
        .execute_cypher("MATCH (n:Task {title: 'task'}) RETURN id(n) AS id")
        .expect("task id");
    let task = match rows[0].get("id") {
        Some(Value::Int(id)) => coordinode_core::graph::node::NodeId::from_raw(*id as u64),
        other => panic!("no task id: {other:?}"),
    };
    assert!(
        db.vector_index_registry().holds("Thing", "emb", task),
        "the task the change added to :Thing is not in its index"
    );
}

/// A node written while the index's build owns its writes: the worker takes
/// the commit and leaves the node to the build, so no commit is owed while
/// the graph still lacks it. The graph counts as whole only once the build
/// has ended, and holds the node then; until then a search is refused at its
/// bound, not answered without the node. Bug prevented: a test read the graph
/// once no commit was owed and found it empty.
#[test]
fn a_taken_commit_is_not_in_the_graph_before_its_build_ends() {
    use coordinode_query::index::vector_build::BEFORE_HAND_OVER;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'far', vec: [0.0, 1.0, 0.0]})")
        .expect("the label's first node");
    let (reached_tx, reached) = std::sync::mpsc::channel::<()>();
    // Nothing is ever sent: the build goes on when `release` goes.
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_HAND_OVER.lock() = Some(Box::new(move |_| {
        reached_tx.send(()).expect("test waits");
        assert!(released.recv().is_err());
    }));
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    reached
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the build reaches its hand-over");

    db.execute_cypher("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})")
        .expect("create near");
    let near = embed_id(&mut db, "near");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !commits_taken(&db) {
        assert!(
            std::time::Instant::now() < deadline,
            "the worker never took the write"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        !db.vector_index_registry().holds("Embed", "vec", near),
        "the build still owns the write"
    );
    assert_eq!(unfilled(&db).len(), 1, "the graph is not whole");
    let refused = db
        .execute_cypher(
            "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
             ORDER BY d LIMIT 1 RETURN n.name AS name /*+ vector_build_wait('0ms') */",
        )
        .expect_err("the index is building")
        .to_string();
    assert!(refused.contains("still building"), "{refused}");

    drop(release);
    await_folded(&db);
    assert!(
        db.vector_index_registry().holds("Embed", "vec", near),
        "the whole graph holds the node"
    );
    assert_eq!(names(&nearest(&mut db, 2)), ["near", "far"]);
}

/// The first node of a label gives it the identity its index was built
/// without. Until the worker has read that from the catalog it takes the
/// node's commits and puts nothing in the graph: no commit is owed, and the
/// graph is empty. A search finds the node meanwhile, by the vector it has
/// now, and the graph holds it once the catalog was read, with nothing
/// written for it. Bug prevented: a test read the graph once no commit was
/// owed and found it empty.
#[test]
fn a_first_node_is_found_before_the_graph_is_filled_for_its_label() {
    use coordinode_embed::vector_worker::LOOK_FAILS;
    use coordinode_query::executor::runner::take_index_answer;
    use coordinode_query::index::selection::Held;

    let (mut db, _dir) = open_db();
    db.execute_cypher(
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2", dimensions: 3}"#,
    )
    .expect("create l2 index");
    await_folded(&db);
    // From here on the worker cannot read the catalog. A look it began before
    // may still be reading: it is over once the worker asks for the next one.
    let (asked, next_look) = std::sync::mpsc::sync_channel::<()>(1);
    *LOOK_FAILS.lock() = Some(Box::new(move || {
        // Only the first is waited for, which the channel has room for.
        asked.try_send(()).ok();
        true
    }));
    db.vector_index_registry().held_changes().look();
    next_look
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the worker looks again");
    let await_taken = |db: &Database| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !commits_taken(db) {
            assert!(
                std::time::Instant::now() < deadline,
                "the worker never took the write"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };

    // Every distance to [1, 0, 0] here is exact in f32 and f64.
    for (write, distance) in [
        ("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})", 0.0),
        (
            "MATCH (n:Embed {name: 'near'}) SET n.vec = [1.0, 0.0, 2.0]",
            2.0,
        ),
    ] {
        db.execute_cypher(write).expect(write);
        await_taken(&db);
        let near = embed_id(&mut db, "near");
        let registry = db.vector_index_registry();
        assert_eq!(
            registry.held("Embed", "vec"),
            Some(Held::built(None)),
            "{write}: the graph is filled for a label without an identity"
        );
        assert!(
            !registry.holds("Embed", "vec", near),
            "{write}: the graph holds the node"
        );
        assert_eq!(nearest(&mut db, 1), [("near".to_owned(), distance)]);
        assert_eq!(take_index_answer(), None, "{write}: the graph answered");
    }

    // The catalog reads again: a search the graph cannot answer has the
    // worker look, no write does.
    *LOOK_FAILS.lock() = None;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !unfilled(&db).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the graph is never filled: {:?}",
            unfilled(&db)
        );
        assert_eq!(nearest(&mut db, 1), [("near".to_owned(), 2.0)]);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let near = embed_id(&mut db, "near");
    assert_eq!(nearest(&mut db, 1), [("near".to_owned(), 2.0)]);
    assert_eq!(
        take_index_answer(),
        Some(vec![near]),
        "the graph answers for the node"
    );
}

/// A take hook that holds a CREATE's backfill build before it takes its tap,
/// until `released` is let go or the build is cancelled. The worker's own
/// rebuild runs the same step on its thread: it passes, and the hook waits
/// for the backfill, since holding the worker would hold the folds the test
/// waits for.
fn hold_backfill_take(
    reached: std::sync::mpsc::Sender<()>,
    released: std::sync::mpsc::Receiver<()>,
) -> coordinode_query::index::vector_build::BeforeTakeHook {
    use coordinode_query::index::vector_build::BEFORE_TAKE;
    Box::new(move |token: &coordinode_query::index::BuildToken| {
        let backfill = std::thread::current()
            .name()
            .is_some_and(|name| name.starts_with("vec-backfill-"));
        if !backfill {
            *BEFORE_TAKE.lock() = Some(hold_backfill_take(reached, released));
            return;
        }
        reached.send(()).expect("test waits");
        while !token.is_cancelled()
            && matches!(
                released.recv_timeout(std::time::Duration::from_millis(10)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            )
        {}
    })
}

/// The label's first node arrives after the CREATE registered its index for
/// a build under no carriers and before that build started: the worker
/// rebuilds the index under the carriers in force. The CREATE build, let go
/// afterwards, must not start under the carriers it read and fold that node
/// out when a write to it reaches its tap; the node stays indexed, found,
/// and the index ready.
#[test]
fn a_build_not_yet_started_does_not_undo_the_rebuild_that_took_it_over() {
    use coordinode_query::index::vector_build::{BEFORE_HAND_OVER, BEFORE_TAKE};
    use coordinode_query::index::vector_registry::BEFORE_START;
    let held = |reached_tx: std::sync::mpsc::Sender<()>,
                released: std::sync::mpsc::Receiver<()>| {
        Box::new(move |token: &coordinode_query::index::BuildToken| {
            reached_tx.send(()).expect("test waits");
            // Until the test lets it go (drops its sender), or the build is
            // cancelled.
            while !token.is_cancelled()
                && matches!(
                    released.recv_timeout(std::time::Duration::from_millis(10)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                )
            {}
        })
    };
    let (start_reached_tx, start_reached) = std::sync::mpsc::channel::<()>();
    let (start_release, start_released) = std::sync::mpsc::channel::<()>();
    *BEFORE_START.lock() = Some(held(start_reached_tx, start_released));
    let (db, _dir) = open_db();
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "{what}");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    let run = |query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
    };
    std::thread::scope(|scope| {
        let create = scope.spawn(|| {
            // With its dimension declared: nothing but the graph waits for
            // this build, so the first vector lands while it is held.
            run(
                r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2", dimensions: 3}"#,
            );
        });
        start_reached
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the CREATE reaches the start of its build");
        // The CREATE build waits before it starts, so the one build that
        // reaches the hand-over is the worker's rebuild for near: it is held
        // there with near already in the graph.
        let (hand_over_reached_tx, hand_over_reached) = std::sync::mpsc::channel::<()>();
        let (hand_over_release, hand_over_released) = std::sync::mpsc::channel::<()>();
        *BEFORE_HAND_OVER.lock() = Some(held(hand_over_reached_tx, hand_over_released));
        run("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})");
        let rows = run("MATCH (n:Embed {name: 'near'}) RETURN id(n) AS id");
        let near = match rows.rows[0].get("id") {
            Some(Value::Int(id)) => coordinode_core::graph::node::NodeId::from_raw(*id as u64),
            other => panic!("no id for near: {other:?}"),
        };
        hand_over_reached
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the rebuild reaches its hand-over");
        // The CREATE build, if it starts now, is held before it folds its
        // tap, and a write to near is put through that tap. The rebuild,
        // let go only now, reaches the same step first and passes it.
        let (take_reached_tx, take_reached) = std::sync::mpsc::channel::<()>();
        let (take_release, take_released) = std::sync::mpsc::channel::<()>();
        *BEFORE_TAKE.lock() = Some(hold_backfill_take(take_reached_tx, take_released));
        drop(hand_over_release);
        wait("the rebuild never put near in the graph", &|| {
            db.vector_index_registry().holds("Embed", "vec", near)
        });
        drop(start_release);
        create.join().expect("the CREATE answers");
        loop {
            if take_reached.try_recv().is_ok() {
                run("MATCH (n:Embed {name: 'near'}) SET n.vec = [1.0, 0.0, 0.1]");
                // The graph is not whole while this build is held.
                wait("the worker never took the write", &|| commits_taken(&db));
                break;
            }
            if db.vector_index_registry().running_builds().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(take_release);
        wait("the CREATE build never ended", &|| {
            db.vector_index_registry().running_builds().is_empty()
        });
        *BEFORE_TAKE.lock() = None;
        await_folded(&db);
        assert!(
            db.vector_index_registry().holds("Embed", "vec", near),
            "a build started after the rebuild took its index over folded near out"
        );
        let found = run(
            "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
             ORDER BY d LIMIT 1 RETURN n.name AS name",
        );
        assert_eq!(
            found.rows[0].get("name"),
            Some(&Value::String("near".to_string())),
            "the search does not find near"
        );
        assert!(
            matches!(
                db.vector_index_registry().health_snapshot("Embed", "vec"),
                Some(coordinode_vector::health::IndexHealthState::Ready { .. })
            ),
            "the index is not ready: {:?}",
            db.vector_index_registry().health_snapshot("Embed", "vec")
        );
    });
}

/// Create an index over an empty label with its CREATE build held at
/// `hook`, give the label its first node, wait for the index to hold it,
/// then let the build go on and require the node still indexed once the
/// build ended.
fn a_first_node_stays_indexed_past_a_build_held_at(
    hook: &parking_lot::Mutex<Option<coordinode_query::index::vector_build::BeforeTakeHook>>,
) {
    let (reached_tx, reached) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *hook.lock() = Some(Box::new(move |token| {
        reached_tx.send(()).expect("test waits");
        // Until the test lets it go (drops `release`), or a newer build
        // cancels it.
        while !token.is_cancelled()
            && matches!(
                released.recv_timeout(std::time::Duration::from_millis(10)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            )
        {}
    }));
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    reached
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the CREATE build reaches the held step");
    db.execute_cypher("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})")
        .expect("create near");
    let near = embed_id(&mut db, "near");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !db.vector_index_registry().holds("Embed", "vec", near) {
        assert!(
            std::time::Instant::now() < deadline,
            "the rebuild never put near in the graph"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // A build still held now goes on to fold.
    drop(release);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !db.vector_index_registry().running_builds().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the CREATE build never ended"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        db.vector_index_registry().holds("Embed", "vec", near),
        "the replaced build folded near out of the graph; {}",
        ranking_evidence(&mut db)
    );
}

/// What tells apart why a search outside a transaction ranked as it did:
/// the top three it returns with their distances (the candidate set), the
/// vectors the committed store holds read by a plain scan (the committed
/// state), its plan, and the commits the vector worker has not folded yet.
fn ranking_evidence(db: &mut Database) -> String {
    let top = db.execute_cypher(
        "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 3 RETURN n.name AS name, d",
    );
    let stored = db.execute_cypher("MATCH (n:Embed) RETURN n.name AS name, n.vec AS vec");
    let plan = db.explain_cypher(
        "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 1 RETURN n.name AS name",
    );
    let unfolded = !db.vector_index_registry().delta(1).is_empty();
    // The graph itself and what it answers directly for the probe, so one
    // failure shows whether `near` is unlinked, retired, unmapped or missed.
    let graph = db
        .vector_index_registry()
        .get("Embed", "vec")
        .and_then(|handle| {
            handle.read().ok().map(|graph| {
                format!(
                    "direct search {:?}\n{}",
                    graph.search(&[1.0, 0.0, 0.0], 2),
                    graph.graph_dump()
                )
            })
        });
    format!(
        "top three {top:?}; committed vectors {stored:?}; commits not yet folded {unfolded}; \
         plan {plan:?}; graph {graph:?}"
    )
}

/// A transaction ranks at the snapshot it began on, though the index has
/// folded later commits since: a node moved after the snapshot ranks by its
/// vector then, and a node created after it is not a candidate. Enough other
/// nodes sit between the query and the moved vector that the index alone no
/// longer offers the moved node as a candidate.
#[test]
fn a_transaction_ranks_at_its_own_snapshot() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    db.execute_cypher("CREATE (:Embed {name: 'near', vec: [1.0, 0.0, 0.0]})")
        .expect("create near");
    db.execute_cypher(
        "UNWIND range(1, 400) AS i \
         CREATE (:Embed {name: 'filler', vec: [0.0, 1.0 + toFloat(i) / 1000.0, 0.0]})",
    )
    .expect("create fillers");
    await_folded(&db);

    let tx = db.begin_transaction().expect("begin");
    after_writes(
        &db,
        "MATCH (n:Embed {name: 'near'}) SET n.vec = [0.0, 0.0, 5.0]",
    )
    .expect("move near away after the snapshot");
    db.execute_cypher("CREATE (:Embed {name: 'late', vec: [0.9, 0.0, 0.0]})")
        .expect("create late after the snapshot");
    // The index now holds both later commits.
    await_folded(&db);

    let query = "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                 ORDER BY d LIMIT 1 RETURN n.name AS name";
    let first = |rows: Vec<std::collections::BTreeMap<String, Value>>| match rows[0].get("name") {
        Some(Value::String(s)) => s.clone(),
        other => panic!("name: {other:?}"),
    };
    assert_eq!(
        first(after_writes(&db, query).expect("search now")),
        "late",
        "the current read"
    );
    assert_eq!(
        first(
            db.execute_in_transaction(tx, query, None)
                .expect("search in the transaction")
        ),
        "near",
        "the snapshot's nearest"
    );
    db.rollback_transaction(tx).expect("rollback");
}

/// The rows of `query` in `tx`, or in a statement of its own without one.
fn rows_in(
    db: &mut Database,
    tx: Option<coordinode_embed::db::TransactionId>,
    query: &str,
) -> Vec<std::collections::BTreeMap<String, Value>> {
    match tx {
        Some(tx) => db.execute_in_transaction(tx, query, None),
        None => db.execute_cypher(query),
    }
    .expect("read")
}

/// The four nearest to `[1, 0, 0]`, answered by the index in the view of `tx`
/// or the committed one: names in the order answered, with their distances
/// and whether the graph gave the node, or the store for a write the graph
/// does not hold as this view has it.
fn four_nearest_in(
    db: &mut Database,
    tx: Option<coordinode_embed::db::TransactionId>,
) -> Vec<(String, f64, bool)> {
    let query = "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                 ORDER BY d LIMIT 4 RETURN id(n) AS id, n.name AS name, d";
    let rows = rows_in(db, tx, query);
    let from_graph = coordinode_query::executor::runner::take_index_answer()
        .expect("this search is answered by the index");
    rows.into_iter()
        .map(|row| match (row.get("id"), row.get("name"), row.get("d")) {
            (Some(Value::Int(id)), Some(Value::String(name)), Some(Value::Float(d))) => {
                let id = coordinode_core::graph::node::NodeId::from_raw(*id as u64);
                (name.clone(), *d, from_graph.contains(&id))
            }
            other => panic!("id, name and distance: {other:?}"),
        })
        .collect()
}

/// What [`four_nearest_in`] must answer, from the stored vectors of the same
/// view: every node of the label read by a scan that names no index, its
/// distance computed here.
fn four_nearest_of_the_source(
    db: &mut Database,
    tx: Option<coordinode_embed::db::TransactionId>,
) -> Vec<(String, f64)> {
    let mut all: Vec<(String, f64)> = rows_in(
        db,
        tx,
        "MATCH (n:Embed) RETURN n.name AS name, n.vec AS vec",
    )
    .into_iter()
    .map(|row| {
        let vec: Vec<f64> = match row.get("vec") {
            Some(Value::Vector(v)) => v.iter().map(|x| f64::from(*x)).collect(),
            Some(Value::Array(v)) => v
                .iter()
                .map(|x| match x {
                    Value::Float(x) => *x,
                    other => panic!("component: {other:?}"),
                })
                .collect(),
            other => panic!("vector: {other:?}"),
        };
        let squares: f64 = vec
            .iter()
            .zip([1.0, 0.0, 0.0])
            .map(|(x, q)| (x - q) * (x - q))
            .sum();
        match row.get("name") {
            Some(Value::String(name)) => (name.clone(), squares.sqrt()),
            other => panic!("name: {other:?}"),
        }
    })
    .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1));
    all.truncate(4);
    all
}

/// Five nodes, `[1, y, 0]` at distance y from the query vector; every
/// distance is exact in f32.
fn create_at_distances(db: &mut Database) {
    for (name, y) in [
        ("first", "1.0"),
        ("second", "2.0"),
        ("third", "3.0"),
        ("still", "4.0"),
        ("last", "6.0"),
    ] {
        db.execute_cypher(&format!(
            "CREATE (:Embed {{name: '{name}', vec: [1.0, {y}, 0.0]}})"
        ))
        .expect("create");
    }
}

/// Commits over [`create_at_distances`]: a new winner, the former one moved
/// away, a near hit deleted.
const COMMITTED: [&str; 3] = [
    "CREATE (:Embed {name: 'committed', vec: [1.0, 0.5, 0.0]})",
    "MATCH (n:Embed {name: 'first'}) SET n.vec = [1.0, 5.0, 0.0]",
    "MATCH (n:Embed {name: 'second'}) DELETE n",
];

/// The same three changes over [`COMMITTED`], for one transaction to keep.
const PRIVATE: [&str; 3] = [
    "CREATE (:Embed {name: 'private', vec: [1.0, 0.25, 0.0]})",
    "MATCH (n:Embed {name: 'committed'}) SET n.vec = [1.0, 7.0, 0.0]",
    "MATCH (n:Embed {name: 'third'}) DELETE n",
];

/// The view of `tx`, or the committed one, has the four nearest `expected`,
/// by name and distance with whether the graph gives the node to it, and the
/// store gives it the same.
fn assert_view(
    db: &mut Database,
    tx: Option<coordinode_embed::db::TransactionId>,
    expected: [(&str, f64, bool); 4],
    view: &str,
) {
    let found = four_nearest_in(db, tx);
    let expected = expected.map(|(name, d, graph)| (name.to_owned(), d, graph));
    assert_eq!(found, expected, "{view}");
    let ranked: Vec<(String, f64)> = found.into_iter().map(|(name, d, _)| (name, d)).collect();
    assert_eq!(
        ranked,
        four_nearest_of_the_source(db, tx),
        "{view}: the index against the store"
    );
}

/// One graph, unchanged, answers three views at once: a transaction begun
/// before other commits, the committed state after them, and a transaction
/// with changes of its own on top. Commits and private changes alike put in a
/// new winner, move the former one away and delete a near hit; each view
/// ranks what the store holds for it, and a rollback leaves the committed
/// view as it was. The views hold as well once the graph took the commits.
#[test]
fn one_graph_ranks_each_view_by_its_own_rows() {
    use coordinode_embed::vector_worker::BEFORE_FOLD;

    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    create_at_distances(&mut db);
    await_folded(&db);
    let graph_ids = |db: &Database| {
        let graph = db
            .vector_index_registry()
            .get("Embed", "vec")
            .expect("the index");
        let hits = graph
            .read()
            .expect("graph")
            .search(&[1.0, 0.0, 0.0], 16)
            .expect("search the graph");
        hits.iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect::<Vec<_>>()
    };
    let published = graph_ids(&db);
    assert_eq!(published.len(), 5, "the graph holds every node");

    let before = db.begin_transaction().expect("begin before the commits");
    // No commit from here on reaches the graph until `release` goes: nothing
    // is ever sent, so the wait ends with the sender.
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_FOLD.lock() = Some(Box::new(move || assert!(released.recv().is_err())));
    for change in COMMITTED {
        db.execute_cypher(change).expect("commit");
    }
    let own = db.begin_transaction().expect("begin after the commits");
    for change in PRIVATE {
        db.execute_in_transaction(own, change, None)
            .expect("change privately");
    }

    // The nodes changed since `before` began stay with the store for it, the
    // graph holding them as they were or as they are now.
    let begun_before = [
        ("first", 1.0, false),
        ("second", 2.0, false),
        ("third", 3.0, true),
        ("still", 4.0, true),
    ];
    assert_view(&mut db, Some(before), begun_before, "before, unfolded");
    assert_view(
        &mut db,
        None,
        [
            ("committed", 0.5, false),
            ("third", 3.0, true),
            ("still", 4.0, true),
            ("first", 5.0, false),
        ],
        "committed, unfolded",
    );
    assert_view(
        &mut db,
        Some(own),
        [
            ("private", 0.25, false),
            ("still", 4.0, true),
            ("first", 5.0, false),
            ("last", 6.0, true),
        ],
        "own changes, unfolded",
    );
    assert_eq!(graph_ids(&db), published, "the graph has not changed");

    drop(release);
    await_folded(&db);
    assert_ne!(graph_ids(&db), published, "the graph took the commits");
    let committed = [
        ("committed", 0.5, true),
        ("third", 3.0, true),
        ("still", 4.0, true),
        ("first", 5.0, true),
    ];
    assert_view(&mut db, Some(before), begun_before, "before, folded");
    assert_view(&mut db, None, committed, "committed, folded");
    assert_view(
        &mut db,
        Some(own),
        [
            ("private", 0.25, false),
            ("still", 4.0, true),
            ("first", 5.0, true),
            ("last", 6.0, true),
        ],
        "own changes, folded",
    );

    db.rollback_transaction(own).expect("rollback");
    assert_view(&mut db, None, committed, "committed, after the rollback");
    let next = db.begin_transaction().expect("begin after the rollback");
    assert_view(
        &mut db,
        Some(next),
        committed,
        "a transaction begun after the rollback",
    );
    db.rollback_transaction(next).expect("end the reader");
    db.rollback_transaction(before)
        .expect("end the first reader");
}

/// When the writes the graph lacks are not known (an event was dropped), an
/// index search ranks every node of the label from the store.
#[test]
fn an_unknown_delta_ranks_from_the_store_alone() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    db.execute_cypher("CREATE (:Embed {name: 'moved', vec: [1.0, 0.0, 0.0]})")
        .expect("create moved");
    db.execute_cypher("CREATE (:Embed {name: 'stay', vec: [0.5, 0.5, 0.0]})")
        .expect("create stay");
    let moved = embed_id(&mut db, "moved");

    // A queue of one: the second write is dropped, so the delta is unknown.
    let held = HeldCoverage::hold(&db, 1);
    after_writes(
        &db,
        "MATCH (n:Embed {name: 'moved'}) SET n.vec = [0.0, 0.0, 1.0]",
    )
    .expect("move");
    db.execute_cypher("CREATE (:Embed {name: 'fresh', vec: [0.9, 0.0, 0.0]})")
        .expect("create fresh");
    held.await_worker(&db);
    db.vector_index_registry()
        .on_vectors_written("Embed", "vec", vec![(moved, vec![1.0, 0.0, 0.0])])
        .unwrap();

    assert_eq!(names(&nearest(&mut db, 3)), ["fresh", "stay", "moved"]);
}

/// With the writes the graph lacks unknown, each view still ranks what the
/// store holds for it: a transaction begun before the commits its former
/// winners, one with changes of its own those changes, and the committed view
/// is as it was after they are rolled back. Bug prevented: the store was read
/// as it is now, by every view and without a transaction's own writes.
#[test]
fn an_unknown_delta_ranks_each_view_by_its_own_rows() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    create_at_distances(&mut db);
    await_folded(&db);

    let before = db.begin_transaction().expect("begin before the commits");
    // A queue of one: the later commits are dropped from it.
    let held = HeldCoverage::hold(&db, 1);
    for change in COMMITTED {
        db.execute_cypher(change).expect("commit");
    }
    held.await_worker(&db);
    let unknown = coordinode_query::index::IndexDelta::Unknown;
    assert_eq!(db.vector_index_registry().delta(1), unknown);
    let own = db.begin_transaction().expect("begin after the commits");
    for change in PRIVATE {
        db.execute_in_transaction(own, change, None)
            .expect("change privately");
    }

    // None of them from the graph.
    let begun_before = [
        ("first", 1.0, false),
        ("second", 2.0, false),
        ("third", 3.0, false),
        ("still", 4.0, false),
    ];
    let committed = [
        ("committed", 0.5, false),
        ("third", 3.0, false),
        ("still", 4.0, false),
        ("first", 5.0, false),
    ];
    let with_own = [
        ("private", 0.25, false),
        ("still", 4.0, false),
        ("first", 5.0, false),
        ("last", 6.0, false),
    ];
    assert_view(&mut db, Some(before), begun_before, "before");
    assert_view(&mut db, None, committed, "committed");
    assert_view(&mut db, Some(own), with_own, "own changes");
    db.rollback_transaction(own).expect("rollback");
    assert_view(&mut db, None, committed, "after the rollback");
    assert_view(&mut db, Some(before), begun_before, "before, still");
    db.rollback_transaction(before).expect("end the reader");
}

// ── Commits between a statement's view and its search ────────────────

/// The three nearest `Embed` nodes to `[1, 0, 0]`, through an index scan.
const NEAREST: &str = "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                       ORDER BY d LIMIT 3 RETURN n.name AS name";

/// The same among the nodes of kind `k`: over a thousand of them, so the
/// ranking goes through the index and pushes the filter down to its search.
const NEAREST_OF_KIND: &str = "MATCH (n:Embed) WHERE n.kind = 'k' \
                               WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                               ORDER BY d LIMIT 3 RETURN n.name AS name";

/// An index over `near` at the query vector and a thousand nodes far from it,
/// `far1` the nearest of those, all folded.
fn near_among_far() -> (std::sync::Arc<Database>, tempfile::TempDir) {
    seeded(&[
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#,
        "UNWIND range(1, 1000) AS i \
         CREATE (:Embed {name: 'far' + toString(i), kind: 'k', vec: [0.0, 5.0 + i * 0.001, 0.0]})",
        "CREATE (:Embed {name: 'near', kind: 'k', vec: [1.0, 0.0, 0.0]})",
    ])
}

/// A store after `statements`, all they wrote folded into its indexes.
fn seeded(statements: &[&str]) -> (std::sync::Arc<Database>, tempfile::TempDir) {
    let (mut db, dir) = open_db();
    for statement in statements {
        db.execute_cypher(statement).expect("seed");
    }
    await_folded(&db);
    (std::sync::Arc::new(db), dir)
}

fn names_of(db: &Database, query: &str) -> Vec<String> {
    db.execute_cypher_shared(query, None, None, None, None)
        .expect("search")
        .rows
        .iter()
        .map(|row| match row.get("name") {
            Some(Value::String(name)) => name.clone(),
            other => panic!("a name: {other:?}"),
        })
        .collect()
}

/// `query`, with `changes` committed and folded into the index once the
/// statement has its view and before it searches the index; then the same
/// query again, in a view that holds them.
fn names_around(
    db: &std::sync::Arc<Database>,
    query: &str,
    changes: &'static [&'static str],
) -> (Vec<String>, Vec<String>) {
    use coordinode_query::index::vector_registry::BEFORE_SEARCH;

    let writer = std::sync::Arc::clone(db);
    *BEFORE_SEARCH.lock() = Some((
        "vec".to_owned(),
        Box::new(move || {
            // On a thread of its own, as another client's statements run.
            std::thread::spawn(move || {
                for change in changes {
                    writer
                        .execute_cypher_shared(change, None, None, None, None)
                        .expect("commit after the view");
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
                while !writer.vector_index_registry().running_builds().is_empty() {
                    assert!(std::time::Instant::now() < deadline, "the index is built");
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                await_folded(&writer);
            })
            .join()
            .expect("the later commits");
        }),
    ));
    let earlier = names_of(db, query);
    assert!(
        BEFORE_SEARCH.lock().is_none(),
        "the query searched the index, after the later commits"
    );
    (earlier, names_of(db, query))
}

/// A vector moved, and a nearer node created, between a statement's view and
/// its search leave its answer as the view holds it. Bug prevented: the nodes
/// the index holds past the view were listed before the index was searched,
/// so a commit folded in between took a node's old place out of the graph
/// with nothing to answer for it.
#[test]
fn a_vector_moved_while_a_search_begins_ranks_where_the_view_has_it() {
    let (db, _dir) = near_among_far();
    let (earlier, later) = names_around(
        &db,
        NEAREST,
        &[
            "MATCH (n:Embed {name: 'near'}) SET n.vec = [0.0, 0.0, 9.0]",
            "CREATE (:Embed {name: 'late', kind: 'k', vec: [1.0, 0.0, 0.0]})",
        ],
    );
    assert_eq!(earlier, ["near", "far1", "far2"], "the earlier view");
    assert_eq!(later, ["late", "far1", "far2"], "a later view");
}

/// A node deleted between a statement's view and its search is still in the
/// statement's answer.
#[test]
fn a_node_deleted_while_a_search_begins_stays_in_its_view() {
    let (db, _dir) = near_among_far();
    let (earlier, later) = names_around(
        &db,
        NEAREST,
        &["MATCH (n:Embed {name: 'near'}) DETACH DELETE n"],
    );
    assert_eq!(earlier, ["near", "far1", "far2"], "the earlier view");
    assert_eq!(later, ["far1", "far2", "far3"], "a later view");
}

/// An index dropped and built again between a statement's view and its search
/// holds the vectors as they are after the view: what the statement listed
/// against the index before says nothing of this one, and its answer is its
/// view's all the same.
#[test]
fn an_index_rebuilt_while_a_search_begins_answers_for_the_view() {
    // The second lets a read take a graph still being filled, which says
    // nothing of whose graph it is.
    const AS_BEFORE: &[&str] = &[
        "MATCH (n:Embed {name: 'near'}) SET n.vec = [0.0, 0.0, 9.0]",
        "DROP VECTOR INDEX l2_idx",
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#,
    ];
    const PARTIAL: &[&str] = &[
        "MATCH (n:Embed {name: 'near'}) SET n.vec = [0.0, 0.0, 9.0]",
        "DROP VECTOR INDEX l2_idx",
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec)
           OPTIONS {metric: "l2", online_during_build: "partial-recall"}"#,
    ];
    for changes in [AS_BEFORE, PARTIAL] {
        let (db, _dir) = near_among_far();
        let (earlier, later) = names_around(&db, NEAREST, changes);
        assert_eq!(earlier, ["near", "far1", "far2"], "the earlier view");
        assert_eq!(later, ["far1", "far2", "far3"], "a later view");
    }
}

/// An index dropped and built again by another metric between a statement's
/// plan and its search does not answer it. By angle every `far` node, on the
/// line of the query vector, comes before `close`, the nearest by distance.
/// Bug prevented: the first by angle were ranked by distance, `close` not
/// among them. The later statement finds the index of the other metric as it
/// is planned.
#[test]
fn an_index_rebuilt_by_another_metric_leaves_the_ranking_to_the_rows() {
    const BY_ANGLE: &[&str] = &[
        "DROP VECTOR INDEX l2_idx",
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "cosine"}"#,
    ];
    const BY_ANGLE_PARTIAL: &[&str] = &[
        "DROP VECTOR INDEX l2_idx",
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec)
           OPTIONS {metric: "cosine", online_during_build: "partial-recall"}"#,
    ];
    // The zero vector has a distance to every node and no angle to any: the
    // failure of the index in place of the one judged is not the statement's.
    let to_zero = |query: &str| query.replace("[1.0, 0.0, 0.0]", "[0.0, 0.0, 0.0]");
    let (scan, filtered) = (to_zero(NEAREST), to_zero(NEAREST_OF_KIND));
    for (query, changes) in [
        (NEAREST, BY_ANGLE),
        (NEAREST_OF_KIND, BY_ANGLE_PARTIAL),
        (&scan, BY_ANGLE),
        (&filtered, BY_ANGLE_PARTIAL),
    ] {
        let (db, _dir) = seeded(&[
            r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#,
            "UNWIND range(1, 1000) AS i \
             CREATE (:Embed {name: 'far' + toString(i), kind: 'k', vec: [10.0 + i, 0.0, 0.0]})",
            "CREATE (:Embed {name: 'close', kind: 'k', vec: [1.0, 0.1, 0.0]})",
        ]);
        let (earlier, later) = names_around(&db, query, changes);
        assert_eq!(earlier, ["close", "far1", "far2"], "{query}: replaced");
        assert_eq!(later, ["close", "far1", "far2"], "{query}: planned after");
    }
}

/// The rows of `query`, which ranks the rows of an input the index alone is
/// not the source of, as their columns `name` and `from`.
fn ranked_rows(db: &Database, query: &str) -> Vec<(String, Option<String>)> {
    let plan = db.explain_cypher(query).expect("explain");
    assert!(
        plan.contains("VectorTopK("),
        "not a ranking of rows:\n{plan}"
    );
    let text = |value: Option<&Value>| match value {
        Some(Value::String(text)) => Some(text.clone()),
        _ => None,
    };
    db.execute_cypher_shared(query, None, None, None, None)
        .expect("search")
        .rows
        .iter()
        .map(|row| {
            (
                text(row.get("name")).expect("a name"),
                text(row.get("from")),
            )
        })
        .collect()
}

/// A node the rows bind twice takes both places it is due. Bug prevented: one
/// row was kept for each node, and the next nearest node took the place of
/// the other path to the nearest.
#[test]
fn a_node_reached_by_two_paths_is_ranked_once_for_each() {
    let (db, _dir) = near_among_far();
    for change in [
        "CREATE (:Hub {name: 'all'})",
        "CREATE (:Hub {name: 'one'})",
        "MATCH (h:Hub {name: 'all'}), (n:Embed) CREATE (h)-[:TO]->(n)",
        "MATCH (h:Hub {name: 'one'}), (n:Embed {name: 'near'}) CREATE (h)-[:TO]->(n)",
    ] {
        db.execute_cypher_shared(change, None, None, None, None)
            .expect("paths");
    }
    let mut ranked = ranked_rows(
        &db,
        "MATCH (h:Hub)-[:TO]->(n:Embed) \
         WITH h, n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 2 RETURN n.name AS name, h.name AS from",
    );
    ranked.sort();
    let path = |hub: &str| ("near".to_owned(), Some(hub.to_owned()));
    assert_eq!(ranked, [path("all"), path("one")]);
}

/// Rows of two labels are ranked together, the nearest of the label few rows
/// have included. Bug prevented: the label of the first row chose the index,
/// which holds none of the other's nodes.
#[test]
fn the_nearest_of_another_label_than_the_first_row_is_ranked() {
    let (db, _dir) = seeded(&[
        r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#,
        r#"CREATE VECTOR INDEX other_idx ON :Other(vec) OPTIONS {metric: "l2"}"#,
        "UNWIND range(1, 1000) AS i \
         CREATE (:Embed {name: 'far' + toString(i), vec: [0.0, 5.0 + i * 0.001, 0.0]})",
        "CREATE (:Other {name: 'near', vec: [1.0, 0.0, 0.0]})",
    ]);
    let ranked = ranked_rows(
        &db,
        "MATCH (n) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 3 RETURN n.name AS name",
    );
    let names: Vec<&str> = ranked.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["near", "far1", "far2"]);
}

/// A filtered top-k keeps a node its rows hold and a commit deleted before
/// the search. Bug prevented: the ranking took only the rows among the
/// index's hits, and enough of the others were hits for the missing one to go
/// unnoticed.
#[test]
fn a_filtered_top_k_keeps_a_node_deleted_while_its_search_begins() {
    let (db, _dir) = near_among_far();
    let (earlier, later) = names_around(
        &db,
        NEAREST_OF_KIND,
        &["MATCH (n:Embed {name: 'near'}) DETACH DELETE n"],
    );
    assert_eq!(earlier, ["near", "far1", "far2"], "the earlier view");
    assert_eq!(later, ["far1", "far2", "far3"], "a later view");
}

/// The filter a top-k pushes down to the index is judged on the statement's
/// view, not on the node as it is when the search meets it: a node that left
/// the kind after the view is ranked, its vector unchanged.
#[test]
fn a_filter_pushed_to_the_index_reads_the_view_of_its_statement() {
    let (db, _dir) = near_among_far();
    let (earlier, later) = names_around(
        &db,
        NEAREST_OF_KIND,
        &["MATCH (n:Embed {name: 'near'}) SET n.kind = 'other'"],
    );
    assert_eq!(earlier, ["near", "far1", "far2"], "the earlier view");
    assert_eq!(later, ["far1", "far2", "far3"], "a later view");
}

/// The three ways to fuse one vector method. By angle from the query the
/// `long` vector of [`two_labels`] is the nearer, by distance the `short` one.
const FUSED: [&str; 3] = [
    "rrf_score([n.emb], {vector: [1.0, 0.0]})",
    "cc_score([n.emb], {vector: [1.0, 0.0]}, {vector: 1.0, text: 0.0})",
    "dbsf_score([n.emb], {vector: [1.0, 0.0]}, {vector: 1.0, text: 0.0})",
];

/// Two stores of a node per label, `emb` indexed by the metric of each label,
/// the nodes created in either order. A third label holds no vector and is
/// indexed by a metric of its own.
fn two_labels(angled: &str, distant: &str) -> [(Database, tempfile::TempDir); 2] {
    const SHORT: &str = "CREATE (:Angled {name: 'short', emb: [1.0, 0.1]})";
    const LONG: &str = "CREATE (:Distant {name: 'long', emb: [10.0, 0.1]})";
    [[SHORT, LONG], [LONG, SHORT]].map(|nodes| {
        let (mut db, dir) = open_db();
        for (name, label, metric) in [
            ("angled", "Angled", angled),
            ("distant", "Distant", distant),
            ("bare", "Bare", "dot"),
        ] {
            db.execute_cypher(&format!(
                r#"CREATE VECTOR INDEX {name} ON :{label}(emb) OPTIONS {{metric: "{metric}"}}"#
            ))
            .expect("index");
        }
        for node in ["CREATE (:Bare {name: 'none'})"].into_iter().chain(nodes) {
            db.execute_cypher(node).expect("node");
        }
        await_folded(&db);
        (db, dir)
    })
}

/// A method whose vectors are indexed by two metrics is refused, with the same
/// words whichever node comes first: no one order of its rows is both.
/// Bug prevented: the first row's label chose the metric for every row.
#[test]
fn a_fused_method_of_two_metrics_is_refused_in_any_order_of_the_rows() {
    let stores = two_labels("cosine", "l2");
    for fused in FUSED {
        let [short_first, long_first] = stores.each_ref().map(|(db, _)| {
            let query = format!("MATCH (n) RETURN n.name AS name, {fused} AS s");
            db.execute_cypher_shared(&query, None, None, None, None)
                .expect_err(fused)
                .to_string()
        });
        assert_eq!(short_first, long_first, "{fused}");
        assert!(
            short_first.contains("method n.emb")
                && short_first.contains(":Angled by cosine and :Distant by l2"),
            "{fused}: {short_first}"
        );
        // A label of its own leaves the method one metric.
        let query = format!("MATCH (n:Distant) RETURN n.name AS name, {fused} AS s");
        let rows = stores[0]
            .0
            .execute_cypher_shared(&query, None, None, None, None)
            .expect(fused)
            .rows;
        assert_eq!(rows.len(), 1, "{fused}");
    }
}

/// Two labels indexed by one metric are ranked together by it, in its own
/// direction: by angle the long vector first, by distance the short one. A
/// node without a vector, whatever its label is indexed by, comes last.
#[test]
fn a_fused_method_ranks_two_labels_by_the_metric_they_share() {
    for (metric, order) in [("cosine", ["long", "short"]), ("l2", ["short", "long"])] {
        for (db, _dir) in &two_labels(metric, metric) {
            for fused in FUSED {
                let query = format!("MATCH (n) RETURN n.name AS name, {fused} AS s");
                let rows = db
                    .execute_cypher_shared(&query, None, None, None, None)
                    .expect(fused)
                    .rows;
                let score = |name: &str| {
                    let row = rows
                        .iter()
                        .find(|row| row.get("name") == Some(&Value::String(name.into())));
                    match row.and_then(|row| row.get("s")) {
                        Some(Value::Float(score)) => *score,
                        other => panic!("a score of {name}: {other:?}"),
                    }
                };
                let [first, second] = order.map(score);
                assert!(first > second, "{metric}, {fused}: {first} > {second}");
                if fused.starts_with("rrf") {
                    let expected = [1.0 / 61.0, 1.0 / 62.0, 1.0 / 63.0];
                    assert_eq!([first, second, score("none")], expected, "{metric}");
                }
            }
        }
    }
}

// ── Transactional maintenance ─────────────────────────────────────────

/// A vector change in a transaction that rolls back never reaches the HNSW
/// index: the nearest neighbour of the discarded vector is the node whose
/// committed vector is nearest, not the node the rollback restored.
#[test]
fn a_rolled_back_vector_change_does_not_reach_the_index() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE VECTOR INDEX doc_emb ON :Doc(emb) OPTIONS {m: 8, ef_construction: 64, metric: \"l2\"}",
    )
    .expect("create vector index");
    db.execute_cypher("CREATE (:Doc {name: 'x', emb: [1.0, 0.0, 0.0]})")
        .expect("create x");
    db.execute_cypher("CREATE (:Doc {name: 'y', emb: [0.0, 0.9, 0.1]})")
        .expect("create y");

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        "MATCH (n:Doc {name: 'x'}) SET n.emb = [0.0, 1.0, 0.0]",
        None,
    )
    .expect("set in transaction");
    db.rollback_transaction(tx).expect("rollback");

    let rows = after_writes(
        &db,
        "MATCH (n:Doc) \
         WITH *, vector_distance(n.emb, [0.0, 1.0, 0.0]) AS d \
         ORDER BY d ASC LIMIT 1 RETURN n.name AS name",
    )
    .expect("search");
    assert_eq!(
        rows.first().and_then(|r| r.get("name")),
        Some(&Value::String("y".into())),
        "the rolled-back vector answered the search: {rows:?}"
    );
    assert!(
        db.vector_index_registry().get("Doc", "emb").is_some(),
        "the index exists"
    );
}

// ── Bulk-insert HNSW batching ─────────────────────────────────────────

/// UNWIND-driven CREATE batches N vectors into the HNSW index. After
/// the batch, every inserted node must be searchable (recall = 1.0
/// on its own vector). Regression for the executor-side write buffer
/// that flushes per-(label, property) at end of execute().
#[test]
fn unwind_create_flushes_all_vectors_into_hnsw() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE VECTOR INDEX bulk_emb ON :Bulk(emb) OPTIONS {m: 8, ef_construction: 64, metric: \"l2\"}",
    )
    .expect("create vector index");

    // Bulk-insert 32 distinct nodes via UNWIND $rows AS r CREATE …
    // Same pattern the gRPC CreateNodesBatch handler uses.
    let mut cypher_rows = String::from("[");
    for i in 0..32 {
        if i > 0 {
            cypher_rows.push_str(", ");
        }
        // Each vector is the unit basis along its own index: e_i.
        // Concrete values keep the test self-contained without
        // parameter binding through the embedded API.
        let mut v = [0.0f32; 32];
        v[i] = 1.0;
        cypher_rows.push_str(&format!("{{i: {i}, emb: ["));
        for (j, x) in v.iter().enumerate() {
            if j > 0 {
                cypher_rows.push_str(", ");
            }
            cypher_rows.push_str(&format!("{x}"));
        }
        cypher_rows.push_str("]}");
    }
    cypher_rows.push(']');
    let query = format!("UNWIND {cypher_rows} AS r CREATE (m:Bulk) SET m = r RETURN m");
    let rows = db.execute_cypher(&query).expect("bulk create");
    assert_eq!(rows.len(), 32, "bulk create returned wrong row count");

    // Every inserted vector is its own nearest neighbour at k=1.
    // If the batched flush missed any row, search would either miss
    // it (returning some other node) or return fewer than the
    // expected 32 candidates over the loop.
    for i in 0..32 {
        let mut v = [0.0f32; 32];
        v[i] = 1.0;
        let mut q = String::from("[");
        for (j, x) in v.iter().enumerate() {
            if j > 0 {
                q.push_str(", ");
            }
            q.push_str(&format!("{x}"));
        }
        q.push(']');
        let cypher = format!(
            "MATCH (n:Bulk) WITH n, vector_similarity(n.emb, {q}) AS s \
             ORDER BY s DESC LIMIT 1 RETURN n.i AS i"
        );
        let res = db.execute_cypher(&cypher).expect("vector search");
        assert_eq!(res.len(), 1, "search for e_{i} returned no rows");
        let got = match res[0].get("i") {
            Some(Value::Int(x)) => *x,
            other => panic!("unexpected result for e_{i}: {other:?}"),
        };
        assert_eq!(
            got, i as i64,
            "search for e_{i} returned node {got} — batched flush dropped a row"
        );
    }
}

// ── CREATE VECTOR INDEX DDL ───────────────────────────────────────────

/// CREATE VECTOR INDEX returns metadata row with correct fields.
#[test]
fn create_vector_index_returns_metadata() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher(
            "CREATE VECTOR INDEX emb ON :Item(embedding) OPTIONS {m: 16, ef_construction: 200, metric: \"cosine\"}",
        )
        .expect("create vector index");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("index"),
        Some(&Value::String("emb".into())),
        "index name"
    );
    assert_eq!(
        rows[0].get("label"),
        Some(&Value::String("Item".into())),
        "label"
    );
    assert_eq!(
        rows[0].get("property"),
        Some(&Value::String("embedding".into())),
        "property"
    );
}

/// CREATE VECTOR INDEX with default OPTIONS (no OPTIONS clause).
#[test]
fn create_vector_index_default_options() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher("CREATE VECTOR INDEX doc_emb ON :Document(emb)")
        .expect("create vector index");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("index"), Some(&Value::String("doc_emb".into())));
}

// ── EXPLAIN strategy selection ────────────────────────────────────────

/// EXPLAIN after CREATE VECTOR INDEX shows HnswScan, not BruteForce.
#[test]
fn explain_shows_hnsw_scan_after_create() {
    let (mut db, _dir) = open_db();

    // Insert a node to make the MATCH non-trivial.
    db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
        .expect("create node");

    // Without index: BruteForce.
    let before = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain before");
    assert!(
        before.contains("BruteForce"),
        "expected BruteForce before index, got:\n{before}"
    );

    // Create the index.
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {m: 16, ef_construction: 200, metric: \"cosine\"}",
    )
    .expect("create vector index");

    // After index: HnswScan.
    let after = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain after");
    // A descending ordering ranks nodes without a vector first, which the
    // index does not hold: the top k reads the label and is ranked through
    // the index, rather than the index alone being the row source.
    assert!(
        after.contains("strategy: HnswScan(item_emb, cosine)"),
        "expected the index to rank the top k after create, got:\n{after}"
    );
}

/// EXPLAIN without any vector index shows BruteForce.
#[test]
fn explain_shows_brute_force_without_index() {
    let (db, _dir) = open_db();

    let plan = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain");
    assert!(
        plan.contains("BruteForce"),
        "expected BruteForce without index, got:\n{plan}"
    );
}

// ── DROP VECTOR INDEX DDL ─────────────────────────────────────────────

/// DROP VECTOR INDEX removes the index; EXPLAIN reverts to BruteForce.
#[test]
fn drop_vector_index_removes_index() {
    let (mut db, _dir) = open_db();

    // Create, verify HnswScan.
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    let after_create = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain after create");
    assert!(
        after_create.contains("strategy: HnswScan(item_emb, cosine)"),
        "expected the index to rank the top k after create, got:\n{after_create}"
    );

    // Drop the index.
    let drop_rows = db
        .execute_cypher("DROP VECTOR INDEX item_emb")
        .expect("drop vector index");
    assert_eq!(drop_rows.len(), 1);
    assert_eq!(
        drop_rows[0].get("index"),
        Some(&Value::String("item_emb".into())),
        "index name in drop result"
    );
    assert_eq!(
        drop_rows[0].get("dropped"),
        Some(&Value::Bool(true)),
        "dropped flag"
    );

    // After drop: BruteForce.
    let after_drop = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain after drop");
    assert!(
        after_drop.contains("BruteForce"),
        "expected BruteForce after drop, got:\n{after_drop}"
    );
}

/// DROP VECTOR INDEX on non-existent index returns error.
#[test]
fn drop_vector_index_nonexistent_returns_error() {
    let (mut db, _dir) = open_db();

    let result = db.execute_cypher("DROP VECTOR INDEX no_such_index");
    assert!(
        result.is_err(),
        "expected error when dropping non-existent index"
    );
}

/// The state of the build of `generation` the catalog of `engine` records.
fn build_state(
    engine: &coordinode_storage::engine::core::StorageEngine,
    generation: coordinode_query::index::GenerationId,
) -> Option<coordinode_modality::BuildState> {
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    LocalIndexStore::new(engine)
        .load_build(generation)
        .expect("read the build")
        .map(|(record, _)| record.state)
}

/// Assert that `l2_idx`, which `def` was, is gone from the catalog and from
/// the process with its build record, and that its name and place are free.
fn assert_dropped(db: &mut Database, def: &coordinode_query::index::IndexDefinition) {
    // An executor still ending has nothing of it to leave behind.
    db.index_build(def.generation, SOON).expect("the build");
    assert!(super::helpers::index_named(db.engine(), "l2_idx").is_none());
    assert_eq!(build_state(db.engine(), def.generation), None);
    assert!(!db.vector_index_registry().has_index("Embed", "vec"));
    db.execute_cypher(UNDECLARED).expect("create it again");
    await_folded(db);
    let created = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    assert_ne!(created.id, def.id);
}

/// DROP VECTOR INDEX while the build still reads the stored vectors drops the
/// index and stops the build, without waiting for the reading to end. Bug
/// prevented: only the filling of the graph was stopped. The index stood in
/// the catalog still, so its survey read on and recorded the build published:
/// past the DROP, which left the record of an index that is gone, or in the
/// way of its commit.
#[test]
fn a_drop_during_the_survey_drops_the_index() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, _release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");

    // Whatever a build stopped before the statement commits has to commit
    // itself lands first.
    let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stops = std::sync::Arc::clone(&stopped);
    *coordinode_query::index::vector_registry::BEFORE_CANCEL_WAIT.lock() =
        Some(Box::new(move || {
            stops.store(true, std::sync::atomic::Ordering::SeqCst);
        }));
    let (engine, generation) = (db.engine_shared(), def.generation);
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() =
        Some(std::sync::Arc::new(move || {
            let deadline = std::time::Instant::now() + SOON;
            while stopped.load(std::sync::atomic::Ordering::SeqCst)
                && build_state(&engine, generation).is_some_and(|state| !state.is_terminal())
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the build never ended"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }));
    let dropped = db.execute_cypher("DROP VECTOR INDEX l2_idx");
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() = None;

    let rows = dropped.expect("the index stands when the statement begins");
    assert_eq!(rows[0].get("dropped"), Some(&Value::Bool(true)));
    assert_dropped(&mut db, &def);
}

/// A build recording its end as DROP VECTOR INDEX runs does not lose the
/// DROP its index. Bug prevented: the DROP was refused over the record, ran
/// again and answered that there is no such index, which the catalog kept.
#[test]
fn a_build_record_moving_during_a_drop_does_not_lose_it_the_index() {
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    use coordinode_storage::engine::transaction::Transaction;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (mut db, _dir) = open_db();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    await_folded(&db);
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    db.index_build(def.generation, SOON).expect("the build");

    // The record written once more, after the statement staged its removal and
    // before its commit is admitted.
    let (engine, generation) = (db.engine_shared(), def.generation);
    let moved = std::sync::Arc::new(AtomicBool::new(false));
    let moves = std::sync::Arc::clone(&moved);
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() =
        Some(std::sync::Arc::new(move || {
            if moves.load(Ordering::SeqCst) {
                return;
            }
            let store = LocalIndexStore::new(&engine);
            let version = || {
                let stored = store.load_build(generation).expect("read the build");
                stored.expect("the record stands until the commit")
            };
            let (record, before) = version();
            let mut txn = Transaction::new(&engine, None, Timestamp::ZERO, None);
            store
                .put_build_txn(&mut txn, &record, Some(before))
                .expect("move the record");
            assert!(version().1 > before, "the record did not move");
            moves.store(true, Ordering::SeqCst);
        }));
    let dropped = db.execute_cypher("DROP VECTOR INDEX l2_idx");
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() = None;
    assert!(
        moved.load(Ordering::SeqCst),
        "the record never moved within the statement"
    );

    let rows = dropped.expect("the index stands when the statement begins");
    assert_eq!(rows[0].get("dropped"), Some(&Value::Bool(true)));
    assert_dropped(&mut db, &def);
}

/// A DROP the catalog refuses leaves the index and its build as they were:
/// the build goes on to the end, the index answers, and it is there to be
/// dropped again. Bug prevented: the build was stopped and the index gone
/// from the process though the catalog kept it.
#[test]
fn a_refused_drop_leaves_the_vector_index_and_its_build() {
    use std::sync::atomic::Ordering;

    let (mut db, refuse, _dir) = super::constraints::open_db_refusing_definition_deletes();
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");

    refuse.store(true, Ordering::SeqCst);
    let refused = db
        .execute_cypher("DROP VECTOR INDEX l2_idx")
        .expect_err("the catalog refuses it");
    assert!(
        refused.to_string().contains("definition delete refused"),
        "{refused}"
    );
    assert!(
        db.vector_index_registry().is_building(def.generation),
        "its build was stopped"
    );
    drop(release);
    await_folded(&db);
    assert_eq!(names(&nearest(&mut db, 1)), ["stored"]);

    refuse.store(false, Ordering::SeqCst);
    db.execute_cypher("DROP VECTOR INDEX l2_idx")
        .expect("dropped once the catalog takes it");
    assert_dropped(&mut db, &def);
}

/// DROP VECTOR INDEX inside a transaction takes effect with its COMMIT: until
/// then, after a rollback and after a commit the catalog refuses, the index
/// stands and its build goes on. Bug prevented: the statement stopped the
/// build and let the index go, and a rollback left the catalog with an index
/// nothing served.
#[test]
fn a_vector_index_dropped_in_a_transaction_goes_with_its_commit() {
    use std::sync::atomic::Ordering;

    let (mut db, refuse, _dir) = super::constraints::open_db_refusing_definition_deletes();
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    let drop_in = |db: &Database| {
        let tx = db.begin_transaction().expect("begin");
        db.execute_in_transaction(tx, "DROP VECTOR INDEX l2_idx", None)
            .expect("drop");
        tx
    };
    let assert_building = |db: &Database| {
        assert!(super::helpers::index_named(db.engine(), "l2_idx").is_some());
        assert!(
            db.vector_index_registry().is_building(def.generation),
            "its build was stopped"
        );
    };

    let tx = drop_in(&db);
    assert_building(&db);
    db.rollback_transaction(tx).expect("rollback");
    assert_building(&db);

    let tx = drop_in(&db);
    refuse.store(true, Ordering::SeqCst);
    db.commit_transaction(tx)
        .expect_err("the catalog refuses it");
    refuse.store(false, Ordering::SeqCst);
    assert_building(&db);

    drop(release);
    await_folded(&db);
    assert_eq!(names(&nearest(&mut db, 1)), ["stored"]);
    let tx = drop_in(&db);
    db.commit_transaction(tx).expect("commit");
    assert_dropped(&mut db, &def);
}

/// The COMMIT of a DROP stops a build still reading the stored vectors, and
/// the transaction finds the index it dropped gone.
#[test]
fn the_commit_of_a_drop_stops_the_build() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, _release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");

    let twice = db.begin_transaction().expect("begin");
    db.execute_in_transaction(twice, "DROP VECTOR INDEX l2_idx", None)
        .expect("drop");
    let again = db
        .execute_in_transaction(twice, "DROP VECTOR INDEX l2_idx", None)
        .expect_err("dropped by this transaction already");
    assert!(again.to_string().contains("'l2_idx' not found"), "{again}");
    assert!(db.vector_index_registry().is_building(def.generation));

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "DROP VECTOR INDEX l2_idx", None)
        .expect("drop");
    db.commit_transaction(tx).expect("commit");
    assert!(!db.vector_index_registry().is_building(def.generation));
    assert_dropped(&mut db, &def);
}

/// The vectors a transaction writes are held to nothing by an index it drops,
/// written before the DROP or after it, and fix no dimension for it. A
/// rollback leaves the index holding the next ones to its own.
#[test]
fn a_transaction_dropping_an_index_writes_vectors_free_of_it() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    await_folded(&db);
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    let write = |db: &Database, end: fn(&Database, coordinode_embed::TransactionId)| {
        let tx = db.begin_transaction().expect("begin");
        for statement in [
            "CREATE (:Embed {name: 'before', vec: [1.0, 0.0]})",
            "DROP VECTOR INDEX l2_idx",
            "CREATE (:Embed {name: 'after', vec: [1.0, 0.0, 0.0]})",
        ] {
            db.execute_in_transaction(tx, statement, None)
                .unwrap_or_else(|e| panic!("{statement}: {e}"));
        }
        end(db, tx);
    };

    write(&db, |db, tx| {
        db.rollback_transaction(tx).expect("rollback");
    });
    assert_eq!(dimension_taken(&db), None);
    write(&db, |db, tx| {
        db.commit_transaction(tx).expect("commit");
    });
    assert_eq!(embed_count(&mut db), 2);
    db.index_build(def.generation, SOON).expect("the build");
    assert!(super::helpers::index_named(db.engine(), "l2_idx").is_none());
    assert!(!db.vector_index_registry().has_index("Embed", "vec"));
    let key = coordinode_core::index::encoding::encode_vector_dimension_key(def.id.as_raw());
    let kept = db
        .engine()
        .get(coordinode_storage::engine::partition::Partition::Idx, &key)
        .expect("read");
    assert!(kept.is_none(), "the dropped index took a dimension");
}

// ── Persistence across reopen ─────────────────────────────────────────

/// Vector index created via DDL survives a Database close+reopen.
/// After reopen EXPLAIN still shows HnswScan (index definition persisted
/// to schema partition and registry rebuilt by load_vector_indexes).
#[test]
fn vector_index_persists_across_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create index.
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(
            "CREATE VECTOR INDEX persist_idx ON :Doc(vec) OPTIONS {metric: \"cosine\"}",
        )
        .expect("create vector index");
        // Flush + close implicitly when `db` drops.
    }

    // Session 2: reopen and verify EXPLAIN shows HnswScan.
    {
        let db = Database::open(dir.path()).expect("reopen");
        let plan = db
            .explain_cypher(
                "MATCH (n:Doc) WITH n, vector_similarity(n.vec, [1.0, 0.0]) AS s ORDER BY s DESC LIMIT 3 RETURN n, s",
            )
            .expect("explain after reopen");
        assert!(
            plan.contains("HnswScan(persist_idx, cosine)"),
            "expected the index to rank the top k after reopen, got:\n{plan}"
        );
    }
}

/// A database closed with work unfinished holds no file of its directory once
/// the close returns: the directory can be renamed at once and opened under
/// its new path, where the index is built to the end. Windows refuses the
/// rename while a background thread has a file in it open.
#[test]
fn a_directory_closed_over_an_unfinished_build_moves_at_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (here, there) = (dir.path().join("here"), dir.path().join("there"));
    let mut db = Database::open(&here).expect("open");
    db.execute_cypher("CREATE TEXT INDEX embed_name ON :Embed(name)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, _release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    assert!(db.vector_index_registry().is_building(def.generation));

    drop(db);
    std::fs::rename(&here, &there).expect("nothing holds the directory");

    let mut db = Database::open(&there).expect("open under the new path");
    await_folded(&db);
    assert_eq!(names(&nearest(&mut db, 1)), ["stored"]);
    let found = db
        .execute_cypher("MATCH (n:Embed) WHERE text_match(n.name, 'stored') RETURN n.name")
        .expect("text search");
    assert_eq!(found.len(), 1);
    assert!(!here.exists(), "something was left under the old path");
}

// ── Backfill + search ─────────────────────────────────────────────────

/// Nodes created BEFORE the vector index exist are backfilled into HNSW
/// during CREATE VECTOR INDEX. Subsequent vector_similarity queries find them.
#[test]
fn create_vector_index_backfills_and_search_finds_nodes() {
    let (mut db, _dir) = open_db();

    // Insert nodes BEFORE creating the index.
    db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
        .expect("node 1");
    db.execute_cypher("CREATE (n:Item {embedding: [0.0, 1.0, 0.0]})")
        .expect("node 2");
    db.execute_cypher("CREATE (n:Item {embedding: [0.0, 0.0, 1.0]})")
        .expect("node 3");

    // Create index — backfill runs.
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    // Query should return the closest vector to [1,0,0].
    // Use WHERE filter pattern — nearest to [1,0,0] has similarity > 0.9.
    let rows = after_writes(
        &db,
        "MATCH (n:Item) \
         WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
         RETURN n.embedding AS vec",
    )
    .expect("vector search");

    assert_eq!(
        rows.len(),
        1,
        "only [1,0,0] has similarity > 0.9 to [1,0,0]"
    );
    // Nodes created via Cypher literal store arrays as Array([Float(...)]),
    // not Value::Vector (which is the Rust API form).
    assert_eq!(
        rows[0].get("vec"),
        Some(&Value::Array(vec![
            Value::Float(1.0),
            Value::Float(0.0),
            Value::Float(0.0)
        ])),
        "nearest should be [1,0,0]"
    );
}

/// Vector search executes correctly (not just EXPLAIN) after CREATE VECTOR INDEX.
/// Verifies that the executor routes through HNSW, not just that EXPLAIN says so.
#[test]
fn vector_search_executes_after_create_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    // Insert nodes AFTER index creation (auto-indexed via on_vector_written).
    // Rank i sits at [i + 1, 0, 0]: no vector is all zeros, which a cosine
    // index refuses.
    for i in 0u32..5 {
        let vec = format!("[{}.0, 0.0, 0.0]", i + 1);
        db.execute_cypher(&format!("CREATE (n:Item {{embedding: {vec}, rank: {i}}})"))
            .expect("insert node");
    }

    // Nearest to [4.9, 0, 0]: rank=4 ([5.0, 0, 0]) has smallest distance.
    // Project rank alias in WITH alongside the distance (VectorTopK Pattern B).
    let rows = after_writes(
        &db,
        "MATCH (n:Item) \
         WITH n.rank AS rank, vector_distance(n.embedding, [4.9, 0.0, 0.0]) AS dist \
         ORDER BY dist \
         LIMIT 1 \
         RETURN rank",
    )
    .expect("vector search");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("rank"),
        Some(&Value::Int(4)),
        "nearest to [4.9,0,0] should be rank=4"
    );
}

// ── nodes_indexed in backfill response ───────────────────────────────

/// CREATE VECTOR INDEX response includes nodes_indexed count.
#[test]
fn create_vector_index_returns_nodes_indexed_count() {
    let (mut db, _dir) = open_db();

    // Create 3 nodes with the indexed property, 1 without.
    db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
        .expect("node 1");
    db.execute_cypher("CREATE (n:Item {embedding: [0.0, 1.0, 0.0]})")
        .expect("node 2");
    db.execute_cypher("CREATE (n:Item {embedding: [0.0, 0.0, 1.0]})")
        .expect("node 3");
    db.execute_cypher("CREATE (n:Item {name: 'no_vector'})")
        .expect("node without embedding");

    let rows = db
        .execute_cypher(
            "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
        )
        .expect("create vector index");

    assert_eq!(rows.len(), 1);
    // CREATE VECTOR INDEX now returns immediately with state="building" and
    // nodes_indexed=0; the backfill thread fills the graph in the background
    // and transitions the persisted state to "ready" with the final count.
    let state = rows[0]
        .get("state")
        .and_then(|v| match v {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        })
        .expect("state field present on CREATE VECTOR INDEX response");
    assert!(
        matches!(state, "building" | "ready"),
        "state should be building (background) or ready (legacy sync), got {state}",
    );

    // Wait for the background backfill to settle, then verify the graph
    // has the three vectorised nodes by issuing a vector-search query.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut search_hits = 0usize;
    while std::time::Instant::now() < deadline {
        let results = db
            .execute_cypher(
                "MATCH (n:Item) WHERE vector_distance(n.embedding, [1.0, 0.0, 0.0]) < 2.0 \
                 RETURN n.embedding AS e LIMIT 10",
            )
            .expect("vector search");
        if results.len() >= 3 {
            search_hits = results.len();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(
        search_hits >= 3,
        "background backfill should populate the HNSW graph with all 3 vectorised \
         nodes within 5s, got {search_hits} hits",
    );
}

// ── Duplicate CREATE ──────────────────────────────────────────────────

/// Creating a vector index on the same (label, property) twice returns an error.
#[test]
fn duplicate_create_vector_index_errors() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE VECTOR INDEX emb1 ON :Item(embedding)")
        .expect("first create should succeed");

    let result = db.execute_cypher("CREATE VECTOR INDEX emb2 ON :Item(embedding)");
    assert!(
        result.is_err(),
        "duplicate vector index on same (label, property) should fail"
    );
}

// ── EXPLAIN: label / property mismatch does not use index ────────────

/// EXPLAIN for a query on a different label still shows BruteForce even if
/// an index exists on a different label with the same property name.
#[test]
fn explain_brute_force_for_different_label() {
    let (mut db, _dir) = open_db();

    // Index is on Item.embedding — NOT on User.embedding.
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    let plan = db
        .explain_cypher(
            "MATCH (n:User) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s \
             ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain");

    assert!(
        plan.contains("BruteForce"),
        "query on :User should show BruteForce even when index exists on :Item, got:\n{plan}"
    );
    assert!(
        !plan.contains("HnswScan"),
        "query on :User must NOT show HnswScan, got:\n{plan}"
    );
}

/// EXPLAIN for a query on a different property still shows BruteForce.
#[test]
fn explain_brute_force_for_different_property() {
    let (mut db, _dir) = open_db();

    // Index is on Item.embedding — NOT on Item.other_vec.
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    let plan = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.other_vec, [1.0, 0.0, 0.0]) AS s \
             ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain");

    assert!(
        plan.contains("BruteForce"),
        "query on Item.other_vec should show BruteForce (index only covers Item.embedding), got:\n{plan}"
    );
}

// ── DROP then re-CREATE ───────────────────────────────────────────────

/// After DROP VECTOR INDEX, the same (label, property) can be re-created.
#[test]
fn drop_then_recreate_vector_index_succeeds() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("first create");

    db.execute_cypher("DROP VECTOR INDEX item_emb")
        .expect("drop");

    // Re-create with a different name — must succeed.
    let rows = db
        .execute_cypher(
            "CREATE VECTOR INDEX item_emb2 ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
        )
        .expect("re-create after drop");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("index"),
        Some(&Value::String("item_emb2".into())),
        "re-created index should have the new name"
    );

    // EXPLAIN should now show the new index name.
    let plan = db
        .explain_cypher(
            "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s \
             ORDER BY s DESC LIMIT 5 RETURN n, s",
        )
        .expect("explain after re-create");
    assert!(
        plan.contains("HnswScan(item_emb2, cosine)"),
        "expected the new index to rank the top k after re-create, got:\n{plan}"
    );
}

/// After DROP VECTOR INDEX, EXPLAIN reverts to BruteForce on reopen.
/// Verifies that the tombstone persists — re-opening DB does not resurrect a dropped index.
#[test]
fn drop_vector_index_not_resurrected_on_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create then drop.
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(
            "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
        )
        .expect("create");
        db.execute_cypher("DROP VECTOR INDEX item_emb")
            .expect("drop");
    }

    // Session 2: reopen — index must be gone.
    {
        let db = Database::open(dir.path()).expect("reopen");
        let plan = db
            .explain_cypher(
                "MATCH (n:Item) WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS s \
                 ORDER BY s DESC LIMIT 5 RETURN n, s",
            )
            .expect("explain after reopen");
        assert!(
            plan.contains("BruteForce"),
            "dropped index must not reappear after reopen, got:\n{plan}"
        );
    }
}

// ── Auto-maintenance: SET / DELETE / REMOVE ───────────────────────────

/// SET on a vector property updates the HNSW index.
/// The old vector is replaced: queries for old vector no longer match,
/// queries for new vector succeed.
#[test]
fn set_updates_vector_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create index");

    // Create node with embedding close to [1, 0, 0].
    db.execute_cypher("CREATE (n:Item {name: 'A', embedding: [0.99, 0.1, 0.0]})")
        .expect("create node");

    // Update embedding to be close to [0, 1, 0].
    after_writes(
        &db,
        "MATCH (n:Item {name: 'A'}) SET n.embedding = [0.1, 0.99, 0.0]",
    )
    .expect("set embedding");

    // Query for vector near [0, 1, 0] — should find the updated node.
    let rows = after_writes(
        &db,
        "MATCH (n:Item) WHERE vector_similarity(n.embedding, [0.0, 1.0, 0.0]) > 0.9 \
         RETURN n.name AS name",
    )
    .expect("search after SET");

    assert_eq!(rows.len(), 1, "updated node should be found near [0,1,0]");
    assert_eq!(
        rows[0].get("name"),
        Some(&Value::String("A".into())),
        "found node should be 'A'"
    );
}

/// DETACH DELETE removes the node from the HNSW index.
/// After deletion, the node is no longer returned by vector search.
#[test]
fn delete_node_removes_from_vector_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create index");

    db.execute_cypher("CREATE (n:Item {name: 'target', embedding: [1.0, 0.0, 0.0]})")
        .expect("create node");

    // Verify the node is found before deletion.
    let search = "MATCH (n:Item) WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
                  RETURN n.name AS name";
    let before = after_writes(&db, search).expect("search before delete");
    assert_eq!(before.len(), 1, "node should be found before deletion");

    // Delete the node.
    after_writes(&db, "MATCH (n:Item {name: 'target'}) DETACH DELETE n").expect("detach delete");

    // After deletion, vector search should return no results.
    let after = after_writes(&db, search).expect("search after delete");
    assert_eq!(
        after.len(),
        0,
        "deleted node should not appear in vector search"
    );
}

// ── Non-default metric in EXPLAIN ─────────────────────────────────────

/// EXPLAIN for a non-default metric (l2) shows the metric name in HnswScan.
///
/// Verifies that `annotate_vector_top_k` encodes the metric into the EXPLAIN
/// string for all supported metrics, not just the default (cosine).
#[test]
fn explain_shows_non_default_metric_in_hnsw_scan() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");

    let plan = db
        .explain_cypher(
            "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0]) AS d ORDER BY d LIMIT 5 RETURN n, d",
        )
        .expect("explain");

    // vector_distance + l2 index = compatible pair, so the access path
    // engages; the function name in the EXPLAIN line implies the metric.
    assert!(
        plan.contains("HnswScan(n:Embed ON l2_idx(vec), vector_distance"),
        "expected HnswScan access path for l2 metric, got:\n{plan}"
    );
}

/// EXPLAIN names an index for the function its metric ranks by, and none for
/// another: the nearest by dot product or L1 are not those by L2, and the
/// index does not answer for them.
#[test]
fn explain_names_an_index_for_the_function_of_its_metric_alone() {
    let (mut db, _dir) = open_db();
    for (metric, order_by, shown) in [
        (
            "dot",
            "vector_dot(n.vec, [1.0, 0.0]) AS s ORDER BY s DESC",
            "strategy: HnswScan(of_metric, dot)",
        ),
        (
            "l1",
            "vector_manhattan(n.vec, [1.0, 0.0]) AS s ORDER BY s",
            "HnswScan(n:Embed ON of_metric(vec), vector_manhattan",
        ),
    ] {
        db.execute_cypher(&format!(
            r#"CREATE VECTOR INDEX of_metric ON :Embed(vec) OPTIONS {{metric: "{metric}"}}"#
        ))
        .expect("create index");
        let explain = |order_by: &str| {
            let query = format!("MATCH (n:Embed) WITH n, {order_by} LIMIT 5 RETURN n, s");
            db.explain_cypher(&query).expect("explain")
        };
        let plan = explain(order_by);
        assert!(plan.contains(shown), "{metric}:\n{plan}");
        let plan = explain("vector_distance(n.vec, [1.0, 0.0]) AS s ORDER BY s");
        assert!(plan.contains("strategy: BruteForce"), "{metric}:\n{plan}");
        db.execute_cypher("DROP VECTOR INDEX of_metric")
            .expect("drop index");
    }
}

// ── Vector search after reopen ────────────────────────────────────────

/// After reopen the HNSW index is rebuilt from stored nodes and produces
/// correct search results (not just EXPLAIN — actual execution).
#[test]
fn vector_search_executes_correctly_after_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create index and insert nodes.
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(
            "CREATE VECTOR INDEX persist_emb ON :Doc(vec) OPTIONS {metric: \"cosine\"}",
        )
        .expect("create index");
        db.execute_cypher("CREATE (n:Doc {name: 'near', vec: [1.0, 0.0, 0.0]})")
            .expect("near node");
        db.execute_cypher("CREATE (n:Doc {name: 'far', vec: [0.0, 0.0, 1.0]})")
            .expect("far node");
    }

    // Session 2: reopen — HNSW is rebuilt from storage.
    {
        let mut db = Database::open(dir.path()).expect("reopen");

        // Nearest to [1,0,0]: 'near' has similarity 1.0, 'far' has similarity 0.0.
        let rows = db
            .execute_cypher(
                "MATCH (n:Doc) \
                 WHERE vector_similarity(n.vec, [1.0, 0.0, 0.0]) > 0.9 \
                 RETURN n.name AS name",
            )
            .expect("vector search after reopen");

        assert_eq!(rows.len(), 1, "only 'near' should match after reopen");
        assert_eq!(
            rows[0].get("name"),
            Some(&Value::String("near".into())),
            "found node should be 'near'"
        );
    }
}

/// The two nodes nearest to `[1, 0, 0]`, answered by the index: their ids, in
/// the order answered, with the distance the query computed and whether the
/// graph gave the node, or the store for a write the graph does not hold.
fn two_nearest_ids(db: &mut Database) -> Vec<(coordinode_core::graph::node::NodeId, f64, bool)> {
    let rows = after_writes(
        db,
        "MATCH (n:Embed) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT 2 RETURN id(n) AS id, d",
    )
    .expect("search");
    let from_graph = coordinode_query::executor::runner::take_index_answer()
        .expect("this search is answered by the index");
    rows.into_iter()
        .map(|row| match (row.get("id"), row.get("d")) {
            (Some(Value::Int(id)), Some(Value::Float(d))) => {
                let id = coordinode_core::graph::node::NodeId::from_raw(*id as u64);
                (id, *d, from_graph.contains(&id))
            }
            other => panic!("id and distance: {other:?}"),
        })
        .collect()
}

/// A vector replaced after a reopen, before anything searched the reopened
/// index: the node ranks once, by its new distance and under its own id, while
/// the graph still holds the old vector, once the worker folded the write, and
/// on the first search after another reopen. Its old distance is 0, so a
/// search answered from the old vector would put it first.
#[test]
fn a_vector_replaced_after_a_reopen_ranks_where_it_is_now() {
    use coordinode_embed::vector_worker::BEFORE_FOLD;

    let dir = tempfile::tempdir().expect("tempdir");
    let (a, b) = {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
            .expect("create l2 index");
        for (name, v) in [("a", "[1.0, 0.0, 0.0]"), ("b", "[1.0, 1.0, 0.0]")] {
            db.execute_cypher(&format!("CREATE (:Embed {{name: '{name}', vec: {v}}})"))
                .expect("create");
        }
        (embed_id(&mut db, "a"), embed_id(&mut db, "b"))
    };

    // Every component and every distance here is exact in f32 and f64.
    {
        let mut db = Database::open(dir.path()).expect("reopen");
        // The worker keeps the write out of the graph until `release` goes:
        // nothing is ever sent, so the wait ends with the sender.
        let (release, released) = std::sync::mpsc::channel::<()>();
        *BEFORE_FOLD.lock() = Some(Box::new(move || assert!(released.recv().is_err())));
        after_writes(
            &db,
            "MATCH (n:Embed {name: 'a'}) SET n.vec = [1.0, 0.0, 2.0]",
        )
        .expect("replace the vector");
        assert_eq!(
            two_nearest_ids(&mut db),
            [(b, 1.0, true), (a, 2.0, false)],
            "before the fold"
        );

        drop(release);
        await_folded(&db);
        assert_eq!(
            two_nearest_ids(&mut db),
            [(b, 1.0, true), (a, 2.0, true)],
            "after the fold"
        );
    }

    let mut db = Database::open(dir.path()).expect("reopen again");
    assert_eq!(
        two_nearest_ids(&mut db),
        [(b, 1.0, true), (a, 2.0, true)],
        "after another reopen"
    );
}

/// A threshold search sees the embedding before REMOVE and only the node remains afterwards.
#[test]
fn remove_property_removes_from_vector_index() {
    use coordinode_core::txn::read_concern::ReadConcern;

    let (mut db, _dir) = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create index");

    // An earlier write still landing can hold an unbounded read below a later commit.
    // Carry each write's receipt into the statements that depend on it.
    let after_commit = |ts| ReadConcern {
        after_ts: Some(ts),
        ..ReadConcern::default()
    };
    let created = db
        .execute_cypher_full(
            "CREATE (n:Item {name: 'removable', embedding: [1.0, 0.0, 0.0]})",
            None,
            None,
            Some(after_commit(db.causal_receipt())),
            None,
        )
        .expect("create node")
        .write_stats
        .commit_ts
        .expect("node creation committed");

    let search = "MATCH (n:Item) WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
                  RETURN n.name AS name";
    let before = db
        .execute_cypher_full(search, None, None, Some(after_commit(created)), None)
        .expect("search before remove")
        .rows;
    assert_eq!(before.len(), 1, "node should be indexed before REMOVE");

    let removal = db
        .execute_cypher_full(
            "MATCH (n:Item {name: 'removable'}) REMOVE n.embedding",
            None,
            None,
            Some(after_commit(created)),
            None,
        )
        .expect("remove property")
        .write_stats;
    assert_eq!(removal.properties_removed, 1);
    let removed = removal.commit_ts.expect("property removal committed");

    let after = db
        .execute_cypher_full(search, None, None, Some(after_commit(removed)), None)
        .expect("search after remove")
        .rows;
    assert_eq!(
        after.len(),
        0,
        "node with REMOVE'd embedding should not appear in vector search"
    );

    let node = db
        .execute_cypher_full(
            "MATCH (n:Item {name: 'removable'}) RETURN n.name AS name, n.embedding IS NULL AS missing",
            None,
            None,
            Some(after_commit(removed)),
            None,
        )
        .expect("node exists check")
        .rows;
    assert_eq!(node.len(), 1, "node itself should still exist after REMOVE");
    assert_eq!(node[0].get("missing"), Some(&Value::Bool(true)));
}

// ── Cypher OPTIONS { quantization } ──────────────────────────────────

/// CREATE VECTOR INDEX ... OPTIONS { quantization: "rabitq-2bit" } must
/// thread the Extended-RaBitQ 2-bit codec from the parser through the
/// planner, executor, and into the live HnswIndex. After enough inserts
/// to trigger calibration, every node in the index must carry a
/// Multi(bits=2) code and search must navigate to the right cluster.
#[test]
fn create_vector_index_with_rabitq_2bit_quantization() {
    let (mut db, _dir) = open_db();

    // d=64 is the smallest dim accepted by RaBitQ (multiple of 64).
    // calibration_threshold defaults to 1000 inside HnswIndex; we go
    // above that by inserting 1100 vectors so calibration definitely
    // fires before the assertions.
    db.execute_cypher(
        "CREATE VECTOR INDEX ext_idx ON :Doc(emb) \
         OPTIONS {m: 16, ef_construction: 200, metric: \"cosine\", \
                  dimensions: 64, quantization: \"rabitq-2bit\"}",
    )
    .expect("create vector index with rabitq-2bit");

    // Workload: K well-separated dense clusters in 64-D, ~N/K vectors per
    // cluster as centroid + per-coordinate deterministic noise. Single-
    // non-zero unit vectors are an adversarial case for low-bit RaBitQ
    // (rotated codes for orthogonal directions become indistinguishable
    // under the cheap-distance kernel at default ef_search), so the
    // workload here mirrors the production embedding shape: dense
    // values with cluster structure.
    const N: usize = 1100;
    const K: usize = 7;
    let cluster_centroid = |k: usize| -> [f32; 64] {
        let mut c = [0.0f32; 64];
        for (d, slot) in c.iter_mut().enumerate() {
            // 7-step zigzag per cluster on each dim. With K = 7 every
            // (k + d) % 7 row of the pattern is distinct, so clusters
            // stay linearly independent and well-separated after L2
            // normalisation. K must equal the modulus, otherwise
            // (k = M, k = 0) collapse to the same centroid.
            *slot = ((k + d) % 7) as f32 - 3.0;
        }
        c
    };

    let mut rows = String::from("[");
    for i in 0..N {
        if i > 0 {
            rows.push_str(", ");
        }
        let k = i % K;
        let centroid = cluster_centroid(k);
        let mut v = [0.0f32; 64];
        for (d, slot) in v.iter_mut().enumerate() {
            // Deterministic per-(node,dim) noise keeps codes distinct
            // within a cluster without making any node closer to a
            // different cluster's centroid than to its own.
            let noise = ((i * (d + 1)) % 13) as f32 * 0.01 - 0.06;
            *slot = centroid[d] + noise;
        }
        rows.push_str(&format!("{{i: {i}, emb: ["));
        for (j, x) in v.iter().enumerate() {
            if j > 0 {
                rows.push_str(", ");
            }
            rows.push_str(&format!("{x}"));
        }
        rows.push_str("]}");
    }
    rows.push(']');
    let create_query = format!("UNWIND {rows} AS r CREATE (m:Doc) SET m = r RETURN m");
    let created = db.execute_cypher(&create_query).expect("bulk create");
    assert_eq!(created.len(), N, "bulk create returned wrong row count");
    // The codec is what is under test: search the graph, not the store.
    await_folded(&db);

    // Query = cluster-0 centroid (matches noisy nodes with i % K == 0).
    let query_centroid = cluster_centroid(0);
    let mut q = String::from("[");
    for (j, x) in query_centroid.iter().enumerate() {
        if j > 0 {
            q.push_str(", ");
        }
        q.push_str(&format!("{x}"));
    }
    q.push(']');
    let result = db
        .execute_cypher(&format!(
            "MATCH (n:Doc) WITH n, vector_similarity(n.emb, {q}) AS s \
             ORDER BY s DESC LIMIT 5 RETURN n.i AS i"
        ))
        .expect("vector search through rabitq-2bit index");
    assert!(
        !result.is_empty(),
        "vector_similarity must return results through Extended-RaBitQ index"
    );
    // N/K = 157 nodes belong to cluster 0 (id % K == 0). The codec
    // wiring is proven iff the top-5 search results all land in that
    // cluster. Intra-cluster ordering depends on the per-node noise
    // and isn't load-bearing for the wiring assertion.
    let top5_ids: Vec<i64> = result
        .iter()
        .filter_map(|r| match r.get("i") {
            Some(Value::Int(x)) => Some(*x),
            _ => None,
        })
        .collect();
    assert!(
        !top5_ids.is_empty(),
        "expected non-empty top-5 from rabitq-2bit search"
    );
    for id in &top5_ids {
        assert_eq!(
            (*id as usize) % K,
            0,
            "rabitq-2bit top-5 leaked a wrong-cluster node: id={id}, full={top5_ids:?}",
        );
    }
}

/// Exposing `ef_search` via CREATE VECTOR INDEX OPTIONS lets a user recover
/// recall on adversarial low-bit-RaBitQ data. Single-non-zero unit vectors are
/// the worst case for 2-bit cheap-distance navigation: at the default
/// ef_search=200 the search lands in the wrong cluster, but raising ef_search
/// through the new option navigates correctly. Proves the option is parsed,
/// threaded through planner/executor into the live HnswIndex, and takes effect
/// end-to-end.
#[test]
fn create_vector_index_ef_search_option_recovers_adversarial_recall() {
    let (mut db, _dir) = open_db();

    // ef_search=5000 >> N forces a near-exhaustive candidate list, so the
    // 2-bit cheap-distance noise floor no longer traps the search in an
    // adjacent cluster (the failure mode at the default ef_search=200).
    db.execute_cypher(
        "CREATE VECTOR INDEX adv_idx ON :Adv(emb) \
         OPTIONS {m: 8, ef_construction: 64, metric: \"cosine\", \
                  dimensions: 64, quantization: \"rabitq-2bit\", ef_search: 5000}",
    )
    .expect("create vector index with ef_search override");

    // 1100 unit vectors, each a single non-zero dim at position (i mod 64).
    // The dim-0 family {i : i % 64 == 0} are the only exact matches for a
    // query along dim 0; every other vector is orthogonal (cosine 0).
    const N: usize = 1100;
    let mut rows = String::from("[");
    for i in 0..N {
        if i > 0 {
            rows.push_str(", ");
        }
        let pos = i % 64;
        let mut v = [0.0f32; 64];
        v[pos] = 1.0;
        rows.push_str(&format!("{{i: {i}, emb: ["));
        for (j, x) in v.iter().enumerate() {
            if j > 0 {
                rows.push_str(", ");
            }
            rows.push_str(&format!("{x}"));
        }
        rows.push_str("]}");
    }
    rows.push(']');
    let created = db
        .execute_cypher(&format!(
            "UNWIND {rows} AS r CREATE (m:Adv) SET m = r RETURN m"
        ))
        .expect("bulk create adversarial vectors");
    assert_eq!(created.len(), N, "bulk create returned wrong row count");
    // The index's recall is what is under test: search the graph, not the
    // store.
    await_folded(&db);

    // Query e_0 (non-zero at dim 0 only).
    let mut q = String::from("[1.0");
    for _ in 1..64 {
        q.push_str(", 0.0");
    }
    q.push(']');
    let result = db
        .execute_cypher(&format!(
            "MATCH (n:Adv) WITH n, vector_similarity(n.emb, {q}) AS s \
             ORDER BY s DESC LIMIT 5 RETURN n.i AS i"
        ))
        .expect("adversarial vector search with high ef_search");
    let top5_ids: Vec<i64> = result
        .iter()
        .filter_map(|r| match r.get("i") {
            Some(Value::Int(x)) => Some(*x),
            _ => None,
        })
        .collect();
    assert_eq!(top5_ids.len(), 5, "expected top-5 from adversarial search");
    // Every result must be a dim-0 vector — the only exact matches. Exact ids
    // are not asserted (the dim-0 family members are identical, so tie-break
    // ordering is not load-bearing); family membership proves recall recovery.
    for id in &top5_ids {
        assert_eq!(
            (*id as usize) % 64,
            0,
            "ef_search=5000 must keep top-5 in the dim-0 family; leaked id={id}, full={top5_ids:?}",
        );
    }
}

// ── online_during_build policy tests ──────────────────

/// Default policy ("block") must let CREATE-then-SEARCH succeed: the gate
/// waits until the background build has made the index complete before
/// letting the query hit the HNSW graph.
#[test]
fn online_during_build_default_block_waits_for_backfill() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
        .expect("node");

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) OPTIONS {metric: \"cosine\"}",
    )
    .expect("create vector index");

    let rows = after_writes(
        &db,
        "MATCH (n:Item) \
         WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
         RETURN n.embedding AS vec",
    )
    .expect("search waits for backfill, then returns the row");
    assert_eq!(rows.len(), 1);
}

/// `online_during_build: "partial-recall"` lets the search hit the graph
/// immediately, even before backfill finishes. With one node + cosine the
/// graph fills almost instantly so this is mostly a parser-and-plumbing
/// smoke test, but the gate must NOT consult the schema for this policy.
#[test]
fn online_during_build_partial_recall_does_not_block() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
        .expect("node");

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
         OPTIONS {metric: \"cosine\", online_during_build: \"partial-recall\"}",
    )
    .expect("create vector index with partial-recall");

    // Even if the search races the backfill thread, partial-recall lets
    // the call go through without an error from the gate.
    let _ = db
        .execute_cypher(
            "MATCH (n:Item) \
             WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
             RETURN n.embedding AS vec",
        )
        .expect("partial-recall search must not error");
}

/// A vector index's build is its member's own: the graph is built from the
/// data the member holds and its readiness is the graph's health, so the
/// replicated definition records only that the index exists. A build, on
/// creation or on a reopen, never writes that record, which would make the
/// members' catalogs differ; the reopened member rebuilds its graph and
/// serves the search.
#[test]
fn a_member_build_never_writes_the_replicated_definition() {
    use coordinode_query::index::IndexState;
    use coordinode_storage::engine::partition::Partition;

    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().to_path_buf();
    let search = "MATCH (n:Item) \
                  WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) > 0.9 \
                  RETURN n.embedding AS vec";

    let (key, version) = {
        let mut db = coordinode_embed::Database::open(&path).expect("first open");
        db.execute_cypher("CREATE (n:Item {embedding: [1.0, 0.0, 0.0]})")
            .expect("node");
        db.execute_cypher(
            "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
             OPTIONS {metric: \"cosine\", dimensions: 3}",
        )
        .expect("create");
        let def = super::helpers::index_named(db.engine(), "item_emb").expect("created");
        assert_eq!(
            def.state,
            IndexState::Ready,
            "the definition carries no build"
        );
        let key = def.schema_key();
        let version = db
            .engine()
            .record_version(Partition::Schema, &key)
            .expect("version");
        // The search waits for this member's build.
        assert_eq!(after_writes(&db, search).expect("search").len(), 1);
        assert_eq!(
            db.engine()
                .record_version(Partition::Schema, &key)
                .expect("version"),
            version,
            "the finished build left the definition as published"
        );
        (key, version)
    };

    let mut db = coordinode_embed::Database::open(&path).expect("reopen");
    assert_eq!(
        db.execute_cypher(search).expect("post-reopen search").len(),
        1
    );
    assert_eq!(
        db.engine()
            .record_version(Partition::Schema, &key)
            .expect("version"),
        version,
        "the rebuild on reopen left the definition as published"
    );
}

/// The definition of an index that declares no dimension carries none after
/// it took one either: the build over the stored vectors records it apart,
/// once, with its own outcome, and a reopen that builds the graph again
/// writes neither. So the members' catalogs say the same, whichever built.
#[test]
fn an_index_takes_its_dimension_once_and_not_in_its_definition() {
    use coordinode_storage::engine::partition::Partition;

    let tmp = tempfile::tempdir().expect("tempdir");
    let written = |db: &Database| {
        let def = super::helpers::index_named(db.engine(), "l2_idx").expect("the index");
        let dimension =
            coordinode_core::index::encoding::encode_vector_dimension_key(def.id.as_raw());
        let version = |partition, key: &[u8]| {
            db.engine()
                .record_version(partition, key)
                .expect("its version")
        };
        (
            version(Partition::Schema, &def.schema_key()),
            version(Partition::Idx, &dimension),
        )
    };
    let mut db = Database::open(tmp.path()).expect("open");
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let (defined, free) = written(&db);
    assert_eq!(dimension_taken(&db), None, "nothing was read yet");
    drop(release);
    await_folded(&db);
    let (still, taken) = written(&db);
    assert_eq!(still, defined, "the build wrote the definition");
    assert_ne!(taken, free);
    assert_eq!(dimension_taken(&db), Some(3));
    drop(db);

    let db = Database::open(tmp.path()).expect("reopen");
    await_folded(&db);
    assert_eq!(written(&db), (defined, taken), "the reopen wrote one");
}

// ── Numerical domain ──────────────────────────────────────────────────

use coordinode_embed::DatabaseError;
use coordinode_vector::hnsw::VectorDomainError;

/// The refusal `result` carries, for the index on `:Embed(vec)`.
fn refused(
    result: Result<Vec<std::collections::BTreeMap<String, Value>>, DatabaseError>,
) -> VectorDomainError {
    match result {
        Err(DatabaseError::VectorRefused {
            label,
            property,
            error,
            element_id,
        }) => {
            assert_eq!((label.as_str(), property.as_str()), ("Embed", "vec"));
            assert!(!element_id.is_empty());
            error
        }
        other => panic!("expected a vector refusal, got {other:?}"),
    }
}

fn embed_count(db: &mut Database) -> i64 {
    match after_writes(db, "MATCH (n:Embed) RETURN count(n) AS c").expect("count")[0].get("c") {
        Some(Value::Int(c)) => *c,
        other => panic!("count: {other:?}"),
    }
}

/// A write that would give a vector index a vector it cannot take is refused
/// before it commits, whichever way the vector arrives (a literal list, a
/// vector parameter, a SET of an existing node), and nothing of the statement
/// lands: the indexed data stays one the index holds whole.
#[test]
fn a_write_the_vector_index_cannot_take_is_refused_before_it_commits() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        r#"CREATE VECTOR INDEX cos_idx ON :Embed(vec) OPTIONS {metric: "cosine", dimensions: 3}"#,
    )
    .expect("create cosine index");
    db.execute_cypher("CREATE (:Embed {name: 'ok', vec: [1.0, 0.0, 0.0]})")
        .expect("an admitted vector");

    // A zero vector has no direction under cosine.
    assert_eq!(
        refused(db.execute_cypher("CREATE (:Embed {name: 'zero', vec: [0.0, 0.0, 0.0]})")),
        VectorDomainError::ZeroVectorCosine
    );
    // The declared width binds.
    assert_eq!(
        refused(db.execute_cypher("CREATE (:Embed {name: 'short', vec: [1.0, 0.0]})")),
        VectorDomainError::DimensionMismatch { left: 2, right: 3 }
    );
    // A finite list component past the f32 range: the stored vector would
    // hold an infinity.
    assert_eq!(
        refused(db.execute_cypher("CREATE (:Embed {name: 'huge', vec: [1e39, 0.0, 0.0]})")),
        VectorDomainError::NonFinite { index: 0 }
    );
    // A SET onto an existing node, which keeps its admitted vector.
    assert_eq!(
        refused(after_writes(
            &db,
            "MATCH (n:Embed {name: 'ok'}) SET n.vec = [0.0, 0.0, 0.0]"
        )),
        VectorDomainError::ZeroVectorCosine
    );
    assert_eq!(embed_count(&mut db), 1, "no refused write landed");
    let rows = after_writes(
        &db,
        "MATCH (n:Embed {name: 'ok'}) RETURN vector_similarity(n.vec, [1.0, 0.0, 0.0]) AS s",
    )
    .expect("read back");
    assert_eq!(rows[0].get("s"), Some(&Value::Float(1.0)));

    // A label without a vector index stores a zero vector: only cosine
    // refuses one, where it is evaluated.
    db.execute_cypher("CREATE (:Plain {vec: [0.0, 0.0, 0.0]})")
        .expect("stored without an index");
}

/// The vector index of an auxiliary label holds a changed vector to its
/// dimension however the change is stored: with the whole record of a small
/// node, or as a delta of a large one. Before, a delta was held to the
/// indexes of the node's type alone, and committed the vector.
#[test]
fn a_changed_vector_is_held_to_the_index_of_an_auxiliary_label() {
    let (mut db, _dir) = open_db();
    for ddl in [
        "CREATE LABEL Embed AUXILIARY",
        r#"CREATE VECTOR INDEX aux_idx ON :Embed(vec) OPTIONS {metric: "l2", dimensions: 2}"#,
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    for (name, padding) in [("small", 0), ("large", 8192)] {
        db.execute_cypher(&format!(
            "CREATE (:Item:Embed {{name: '{name}', vec: [1.0, 0.0], pad: '{}'}})",
            "x".repeat(padding)
        ))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            refused(after_writes(
                &db,
                &format!("MATCH (n:Item {{name: '{name}'}}) SET n.vec = [1.0, 0.0, 0.0]")
            )),
            VectorDomainError::DimensionMismatch { left: 3, right: 2 },
            "{name}"
        );
        // A query of the index's dimension measures the vector it kept.
        let rows = after_writes(
            &db,
            &format!(
                "MATCH (n:Item {{name: '{name}'}}) \
                 RETURN vector_distance(n.vec, [1.0, 0.0]) AS d"
            ),
        )
        .expect("read back");
        assert_eq!(rows[0].get("d"), Some(&Value::Float(0.0)), "{name}");
    }
}

/// A vector parameter with a NaN or an infinity, or with no components, is
/// refused as the statement starts, whatever the statement does with it and
/// whether or not an index covers where it goes: nothing is read or written.
#[test]
fn a_vector_parameter_with_a_non_finite_component_is_refused_at_ingress() {
    let (mut db, _dir) = open_db();
    for (value, expected) in [
        (
            Value::Vector(vec![1.0, f32::NAN, 0.0]),
            VectorDomainError::NonFinite { index: 1 },
        ),
        (
            Value::Array(vec![Value::Vector(vec![f32::NEG_INFINITY])]),
            VectorDomainError::NonFinite { index: 0 },
        ),
        (Value::Vector(Vec::new()), VectorDomainError::Empty),
        (
            Value::MultiVector(vec![vec![1.0], vec![f32::INFINITY]]),
            VectorDomainError::NonFinite { index: 0 },
        ),
    ] {
        let params = std::collections::HashMap::from([("v".to_string(), value)]);
        match db.execute_cypher_with_params("CREATE (:Plain {vec: $v})", params) {
            Err(DatabaseError::VectorDomain(e)) => assert_eq!(e, expected),
            other => panic!("expected {expected:?}, got {other:?}"),
        }
    }
    let rows = db
        .execute_cypher("MATCH (n:Plain) RETURN count(n) AS c")
        .expect("count");
    assert_eq!(rows[0].get("c"), Some(&Value::Int(0)));
}

/// A transaction is judged as it commits: a statement of it may write a
/// vector the index cannot take, and the commit refuses the whole
/// transaction, so nothing of it lands.
#[test]
fn a_transaction_holding_an_unindexable_vector_is_refused_at_commit() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX cos_idx ON :Embed(vec) OPTIONS {metric: "cosine"}"#)
        .expect("create cosine index");
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (:Embed {name: 'a', vec: [1.0, 0.0]})", None)
        .expect("first write");
    db.execute_in_transaction(tx, "CREATE (:Embed {name: 'b', vec: [0.0, 0.0]})", None)
        .expect("a statement writes, the commit judges");
    match db.commit_transaction(tx) {
        Err(DatabaseError::VectorRefused { error, .. }) => {
            assert_eq!(error, VectorDomainError::ZeroVectorCosine)
        }
        other => panic!("expected the commit to be refused, got {other:?}"),
    }
    assert_eq!(embed_count(&mut db), 0, "nothing of the transaction landed");
}

/// The first vectors of an index that declares no dimension have to agree with
/// one another, in one statement and over the statements of a transaction: the
/// commit refuses one of another dimension than the rest, nothing of it lands,
/// and the index is as it was, for vectors of any one dimension. They are
/// judged as the transaction leaves them, so one that was of another dimension
/// on the way is no reason to refuse. Before, the transaction was committed,
/// and the index went out of service over the vector it could not take.
#[test]
fn the_first_vectors_of_a_transaction_share_one_dimension() {
    let mixed: [&[&str]; 2] = [
        &["UNWIND [[1.0, 0.0], [1.0, 0.0, 0.0]] AS v CREATE (:Embed {name: 'x', vec: v})"],
        &[
            "CREATE (:Embed {name: 'a', vec: [1.0, 0.0]})",
            "CREATE (:Embed {name: 'b', vec: [1.0, 0.0, 0.0]})",
        ],
    ];
    for statements in mixed {
        let (mut db, _dir) = open_db();
        db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
            .expect("create l2 index");
        let tx = db.begin_transaction().expect("begin");
        for statement in statements {
            db.execute_in_transaction(tx, statement, None)
                .unwrap_or_else(|e| panic!("{statement}: the commit judges: {e}"));
        }
        match db.commit_transaction(tx) {
            Err(DatabaseError::VectorRefused {
                error: VectorDomainError::DimensionMismatch { left, right },
                ..
            }) => assert_eq!((left.min(right), left.max(right)), (2, 3), "{statements:?}"),
            other => panic!("{statements:?}: expected a refusal, got {other:?}"),
        }
        assert_eq!(embed_count(&mut db), 0, "{statements:?}: nothing landed");

        // Of the other dimension than the vector that came first above, and
        // on the way of yet another.
        let tx = db.begin_transaction().expect("begin");
        for statement in [
            "CREATE (:Embed {name: 'near', vec: [1.0, 0.0]})",
            "MATCH (n:Embed {name: 'near'}) SET n.vec = [1.0, 0.0, 0.0]",
            "CREATE (:Embed {name: 'far', vec: [0.0, 1.0, 0.0]})",
        ] {
            db.execute_in_transaction(tx, statement, None)
                .unwrap_or_else(|e| panic!("{statement}: {e}"));
        }
        db.commit_transaction(tx)
            .unwrap_or_else(|e| panic!("{statements:?}: of one dimension: {e}"));
        await_folded(&db);
        let health = db
            .vector_index_registry()
            .health_snapshot("Embed", "vec")
            .expect("the index");
        assert!(health.is_ready(), "{statements:?}: {health:?}");
        assert_eq!(names(&nearest(&mut db, 2)), ["near", "far"]);
    }
}

/// The first vector committed to an index that declares no dimension fixes
/// it, with that commit and not once the graph takes the vector: with the
/// graph kept behind, of two transactions bringing first vectors of different
/// dimensions one commits and the other is refused over the dimension, with
/// nothing of it stored. A transaction rolled back fixes nothing, a vector of
/// the dimension fixed is taken by an ordinary statement, and a reopened
/// database holds later writes to the same dimension.
/// Bug prevented: the dimension was known only to the graph, so both commits
/// were accepted, and the index failed over the vector it could not take.
#[test]
fn the_first_committed_vector_fixes_the_dimension_before_the_graph_takes_it() {
    use coordinode_embed::vector_worker::BEFORE_FOLD;

    let tmp = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(tmp.path()).expect("open");
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    await_folded(&db);
    // No commit reaches the graph until `release` goes: nothing is ever
    // sent, so the wait ends with the sender.
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_FOLD.lock() = Some(Box::new(move || assert!(released.recv().is_err())));

    let writing = |db: &Database, statement: &str| {
        let tx = db.begin_transaction().expect("begin");
        db.execute_in_transaction(tx, statement, None)
            .unwrap_or_else(|e| panic!("{statement}: the commit judges: {e}"));
        tx
    };
    let abandoned = writing(
        &db,
        "CREATE (:Embed {name: 'gone', vec: [1.0, 0.0, 0.0, 0.0]})",
    );
    db.rollback_transaction(abandoned).expect("roll back");
    let near = writing(&db, "CREATE (:Embed {name: 'near', vec: [1.0, 0.0]})");
    let other = writing(&db, "CREATE (:Embed {name: 'other', vec: [1.0, 0.0, 0.0]})");
    db.commit_transaction(near).expect("the first vector");
    match db.commit_transaction(other) {
        Err(DatabaseError::VectorRefused { error, .. }) => assert_eq!(
            error,
            VectorDomainError::DimensionMismatch { left: 3, right: 2 }
        ),
        other => panic!("expected a refusal over the dimension, got {other:?}"),
    }
    assert_eq!(embed_count(&mut db), 1, "nothing of the refused one landed");
    db.execute_cypher("CREATE (:Embed {name: 'far', vec: [0.0, 1.0]})")
        .expect("of the dimension fixed");

    drop(release);
    await_folded(&db);
    let health = db
        .vector_index_registry()
        .health_snapshot("Embed", "vec")
        .expect("the index");
    assert!(health.is_ready(), "{health:?}");
    drop(db);

    let mut db = Database::open(tmp.path()).expect("reopen");
    assert_eq!(
        refused(db.execute_cypher("CREATE (:Embed {name: 'late', vec: [1.0, 0.0, 0.0]})")),
        VectorDomainError::DimensionMismatch { left: 3, right: 2 }
    );
    assert_eq!(embed_count(&mut db), 2);
}

const SOON: std::time::Duration = std::time::Duration::from_secs(20);
const UNDECLARED: &str = r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#;

/// Run `query` on the shared handle, as one of several concurrent sessions.
fn run_shared(
    db: &Database,
    query: &str,
) -> Result<Vec<std::collections::BTreeMap<String, Value>>, DatabaseError> {
    db.execute_cypher_shared(query, None, None, None, None)
        .map(|result| result.rows)
}

/// The dimension the catalog says the index on `:Embed(vec)` took.
fn dimension_taken(db: &Database) -> Option<u32> {
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("the index");
    coordinode_modality::LocalIndexStore::new(db.engine())
        .bound_dimension(def.id)
        .expect("read the dimension")
}

/// Have the next build stop before it reads the stored nodes: the receiver
/// is told once it has, and the build goes on when the sender goes, or when
/// it is cancelled.
fn hold_scan() -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
    super::helpers::hold_at(&coordinode_query::index::vector_build::BEFORE_SCAN)
}

/// Told when a commit goes to wait for what an index takes.
fn on_wait() -> std::sync::mpsc::Receiver<()> {
    let (parked, parks) = std::sync::mpsc::channel();
    *coordinode_query::index::selection::ON_HELD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    parks
}

/// Two transactions that both judged their first vectors while the index had
/// no dimension, and ask to be admitted only then: of different dimensions
/// one lands and the other is refused by its dimension with nothing stored,
/// of the same one both land. Neither caller has anything to repeat.
/// Bug prevented: each found the index free, so both landed.
#[test]
fn of_two_first_vectors_judged_at_once_one_fixes_the_dimension() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    for (other, lands) in [("[1.0, 0.0, 0.0]", false), ("[0.0, 1.0]", true)] {
        let (mut db, _dir) = open_db();
        db.execute_cypher(UNDECLARED).expect("create l2 index");
        let transactions = ["[1.0, 0.0]", other].map(|vector| {
            let tx = db.begin_transaction().expect("begin");
            db.execute_in_transaction(tx, &format!("CREATE (:Embed {{vec: {vector}}})"), None)
                .expect("write");
            tx
        });
        // Neither goes on before both have judged.
        let (both, met) = (std::sync::Barrier::new(2), AtomicUsize::new(0));
        *coordinode_query::executor::runner::AFTER_JUDGED.lock() = Some(Arc::new(move || {
            if met.fetch_add(1, Ordering::SeqCst) < 2 {
                both.wait();
            }
        }));
        // Nor does the graph take a vector before the end: what holds the
        // later writes is the catalog alone.
        let (_release, released) = std::sync::mpsc::channel::<()>();
        *coordinode_embed::vector_worker::BEFORE_FOLD.lock() =
            Some(Box::new(move || assert!(released.recv().is_err())));
        let [near, far] = std::thread::scope(|scope| {
            let db = &db;
            transactions
                .map(|tx| scope.spawn(move || db.commit_transaction(tx)))
                .map(|commit| commit.join().expect("the commit"))
        });
        *coordinode_query::executor::runner::AFTER_JUDGED.lock() = None;

        if lands {
            near.expect("of one dimension");
            far.expect("of one dimension");
            assert_eq!(embed_count(&mut db), 2);
            assert_eq!(dimension_taken(&db), Some(2));
            continue;
        }
        let (taken, refused, mismatch) = match (near, far) {
            (Ok(_), Err(refused)) => (2, refused, (3, 2)),
            (Err(refused), Ok(_)) => (3, refused, (2, 3)),
            both => panic!("one of the two lands: {both:?}"),
        };
        match refused {
            DatabaseError::VectorRefused { error, .. } => assert_eq!(
                error,
                VectorDomainError::DimensionMismatch {
                    left: mismatch.0,
                    right: mismatch.1,
                }
            ),
            other => panic!("expected a refusal over the dimension, got {other:?}"),
        }
        assert_eq!(embed_count(&mut db), 1, "nothing of the refused one landed");
        assert_eq!(dimension_taken(&db), Some(taken));
        let vector = if taken == 2 {
            "[0.0, 1.0]"
        } else {
            "[0.0, 1.0, 0.0]"
        };
        db.execute_cypher(&format!("CREATE (:Embed {{vec: {vector}}})"))
            .expect("of the dimension taken");
        assert_eq!(embed_count(&mut db), 2);
    }
}

/// A commit whose nodes were judged before an index on their label existed,
/// and which is admitted after, is judged by it: over stored vectors of its
/// dimension it lands without being repeated, of another it is refused by
/// the index with nothing stored. The same holds for a transaction that wrote
/// its node before the CREATE and commits after it. The CREATE waits for
/// neither.
#[test]
fn a_transaction_across_a_create_is_judged_by_the_index_when_it_commits() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    for judged_before in [false, true] {
        for (vector, lands) in [("[0.0, 1.0]", true), ("[0.0, 1.0, 0.0]", false)] {
            let what = format!("judged before {judged_before}, {vector}");
            let (mut db, _dir) = open_db();
            db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0]})")
                .expect("stored before the index");
            let tx = db.begin_transaction().expect("begin");
            db.execute_in_transaction(
                tx,
                &format!("CREATE (:Embed {{name: 'late', vec: {vector}}})"),
                None,
            )
            .expect("write");
            let committed = std::thread::scope(|scope| {
                if !judged_before {
                    run_shared(&db, UNDECLARED).expect("create the index");
                    return db.commit_transaction(tx);
                }
                let (judged, judges) = std::sync::mpsc::channel();
                let (go, going) = std::sync::mpsc::channel::<()>();
                let (step, first) = (
                    parking_lot::Mutex::new((judged, going)),
                    AtomicBool::new(true),
                );
                *coordinode_query::executor::runner::AFTER_JUDGED.lock() =
                    Some(Arc::new(move || {
                        if first.swap(false, Ordering::SeqCst) {
                            let step = step.lock();
                            step.0.send(()).unwrap_or_default();
                            step.1.recv_timeout(SOON).unwrap_or_default();
                        }
                    }));
                let committing = scope.spawn(|| db.commit_transaction(tx));
                judges.recv_timeout(SOON).expect("the commit judged");
                run_shared(&db, UNDECLARED).expect("create the index");
                go.send(()).expect("the commit is held");
                committing.join().expect("the commit")
            });
            *coordinode_query::executor::runner::AFTER_JUDGED.lock() = None;
            match committed {
                Ok(_) => assert!(lands, "{what}: landed"),
                Err(DatabaseError::VectorRefused { error, .. }) => {
                    assert!(!lands, "{what}: {error}");
                    assert_eq!(
                        error,
                        VectorDomainError::DimensionMismatch { left: 3, right: 2 }
                    );
                }
                Err(other) => panic!("{what}: {other:?}"),
            }
            assert_eq!(embed_count(&mut db), if lands { 2 } else { 1 }, "{what}");
            await_folded(&db);
            assert_eq!(dimension_taken(&db), Some(2), "{what}");
        }
    }
}

/// Run `query` on the shared handle within `options`, and `meanwhile` once its
/// nodes were judged and before it asks to be admitted.
fn run_with_a_step_after_judging(
    db: &Database,
    query: &str,
    options: &coordinode_embed::db::StatementOptions,
    meanwhile: impl FnOnce(),
) -> Result<(), DatabaseError> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (judged, judges) = std::sync::mpsc::channel();
    let (go, going) = std::sync::mpsc::channel::<()>();
    let (step, first) = (
        parking_lot::Mutex::new((judged, going)),
        AtomicBool::new(true),
    );
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() = Some(Arc::new(move || {
        if first.swap(false, Ordering::SeqCst) {
            let step = step.lock();
            step.0.send(()).unwrap_or_default();
            step.1.recv_timeout(SOON).unwrap_or_default();
        }
    }));
    let (reached, written) = std::thread::scope(|scope| {
        let writing = scope.spawn(|| db.execute_cypher_shared_with(query, None, None, options));
        let reached = judges.recv_timeout(SOON);
        if reached.is_ok() {
            meanwhile();
        }
        drop(go);
        (reached, writing.join().expect("the write"))
    });
    *coordinode_query::executor::runner::AFTER_JUDGED.lock() = None;
    let written = written.map(drop);
    assert!(reached.is_ok(), "never judged: {written:?}");
    written
}

/// A write judged again by an index created before it was admitted pays for
/// that judgement from its own memory: a statement with room for its write but
/// none for the large record it changes is refused for memory, with nothing of
/// it stored, and one with room for both lands. Without the index the smaller
/// one is enough: it never holds the record. The property it does not name is
/// whole after either.
/// Bug prevented: the later judgement had no limit at all, and the scan that
/// finds the node decoded all of it to change one field.
#[test]
fn a_write_judged_again_stays_within_its_memory() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::StatementOptions;

    // A number takes two bytes at most as stored, and a value as held.
    const NUMBERS: usize = 100_000;
    const HELD: usize = NUMBERS * size_of::<Value>();
    const SMALL: u64 = (HELD / 2) as u64;
    const WRITE: &str = "MATCH (n:Embed) SET n.meta.seen = 1";

    for (limit, indexed, lands) in [
        (SMALL, false, true),
        (SMALL, true, false),
        (4 * HELD as u64, true, true),
    ] {
        let what = format!("{limit} bytes, indexed {indexed}");
        let (mut db, _dir) = open_db();
        let numbers = (0..NUMBERS).map(|n| Value::Int((n % 100) as i64));
        let pad = Value::Array(numbers.collect());
        db.execute_cypher_with_params(
            "CREATE (:Embed {vec: [1.0, 0.0], pad: $pad})",
            [("pad".to_string(), pad.clone())].into(),
        )
        .expect("stored before the index");
        let options = StatementOptions {
            query_memory_limit: Some(limit),
            ..StatementOptions::default()
        };
        let written = run_with_a_step_after_judging(&db, WRITE, &options, || {
            if indexed {
                run_shared(&db, UNDECLARED).expect("create the index");
            }
        });
        match written {
            Ok(()) => assert!(lands, "{what}: landed"),
            Err(DatabaseError::Budget(BudgetStop::Memory { limit: held_to, .. })) => {
                assert!(!lands, "{what}: refused");
                assert_eq!(held_to, limit, "{what}: by another limit");
            }
            Err(other) => panic!("{what}: {other:?}"),
        }
        let rows = db
            .execute_cypher(
                "MATCH (n:Embed) RETURN n.meta.seen AS seen, n.meta IS NULL AS untouched, \
                 n.pad AS pad",
            )
            .expect("read");
        let seen = if lands { Value::Int(1) } else { Value::Null };
        assert_eq!(rows.len(), 1, "{what}");
        assert_eq!(rows[0].get("seen"), Some(&seen), "{what}");
        assert_eq!(
            rows[0].get("untouched"),
            Some(&Value::Bool(!lands)),
            "{what}: a refused write left a part"
        );
        assert!(rows[0].get("pad") == Some(&pad), "{what}: the pad changed");
        // The refusal left nothing behind that a later write would meet.
        db.execute_cypher(WRITE).expect("a write with room");
    }
}

/// A write cancelled once an index was created over its label ends where it is
/// judged again: the vector it carries, which that index cannot take, is never
/// what it is told. Without the cancellation it is.
/// Bug prevented: the later judgement did not hear of the cancellation, and
/// looked at every node of the statement first.
#[test]
fn a_cancelled_write_is_not_judged_again() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_embed::db::StatementOptions;

    for cancelled in [true, false] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE (:Embed {vec: [1.0, 0.0]})")
            .expect("stored before the index");
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: Some(cancel.clone()),
            ..StatementOptions::default()
        };
        let query = "UNWIND range(1, 50) AS i CREATE (:Embed {vec: [0.0, 1.0, 0.0]})";
        let written = run_with_a_step_after_judging(&db, query, &options, || {
            run_shared(&db, UNDECLARED).expect("create the index");
            if cancelled {
                cancel.cancel();
            }
        });
        match written {
            Err(DatabaseError::Budget(BudgetStop::Cancelled)) => {
                assert!(cancelled, "nobody cancelled it");
            }
            Err(DatabaseError::VectorRefused { error, .. }) => {
                assert!(!cancelled, "judged after it was cancelled: {error}");
            }
            other => panic!("cancelled {cancelled}: {other:?}"),
        }
        assert_eq!(embed_count(&mut db), 1, "nothing of it is stored");
    }
}

/// A first vector committed while the stored nodes are still to be read waits
/// for what they say and then ends by itself: no other write and no timer
/// moves it. Over none it lands and fixes the dimension; over ones of another
/// it is refused; and when the CREATE is cancelled there is no index left to
/// hold it.
#[test]
fn a_first_vector_waits_for_what_the_stored_ones_say() {
    enum End {
        Read,
        Cancelled,
    }
    for (stored, end, outcome) in [
        (false, End::Read, Ok(Some(3))),
        (true, End::Read, Err(())),
        (true, End::Cancelled, Ok(None)),
    ] {
        let (mut db, _dir) = open_db();
        // The label is bound before the index either way: bound under it, it
        // would have the graph built anew and the held build given up.
        let vector = if stored { ", vec: [1.0, 0.0]" } else { "" };
        db.execute_cypher(&format!("CREATE (:Embed {{name: 'stored'{vector}}})"))
            .expect("stored before the index");
        let (reads, release) = hold_scan();
        let (done, ends) = std::sync::mpsc::channel();
        let written = std::thread::scope(|scope| {
            let creating = scope.spawn(|| run_shared(&db, UNDECLARED));
            reads.recv_timeout(SOON).expect("the build is to read");
            let parks = on_wait();
            let writing = scope.spawn(|| {
                let written =
                    run_shared(&db, "CREATE (:Embed {name: 'first', vec: [1.0, 0.0, 0.0]})");
                done.send(()).unwrap_or_default();
                written
            });
            parks.recv_timeout(SOON).expect("the write waits");
            match end {
                End::Read => drop(release),
                End::Cancelled => {
                    let def =
                        super::helpers::index_named(db.engine(), "l2_idx").expect("published");
                    // The build is held: it goes on only once cancelled.
                    assert!(db.cancel_index_build(def.generation).expect("cancel"));
                    drop(release);
                }
            }
            ends.recv_timeout(SOON).expect("the write ends by itself");
            // Its own answer is the other tests' subject.
            drop(creating.join().expect("the CREATE"));
            writing.join().expect("the write")
        });
        match outcome {
            Ok(dimension) => {
                written.expect("the first vector lands");
                let def = super::helpers::index_named(db.engine(), "l2_idx");
                assert_eq!(def.is_some(), dimension.is_some());
                if dimension.is_some() {
                    assert_eq!(dimension_taken(&db), dimension);
                }
            }
            Err(()) => {
                assert_eq!(
                    refused(written),
                    VectorDomainError::DimensionMismatch { left: 3, right: 2 }
                );
                assert_eq!(embed_count(&mut db), 1);
                assert_eq!(dimension_taken(&db), Some(2));
            }
        }
    }
}

/// The build has read every stored vector and the catalog takes neither its
/// outcome nor its failure. While its graph is still being built, the write
/// waiting for it is refused with the number of the operation, and so is one
/// that comes later, of the dimension the build met: neither stores a node or
/// fixes a dimension, and the operation stays unended. Once the catalog takes
/// moves again, resuming ends that same operation: the index has the dimension
/// of the stored vector, takes writes of it and refuses others, and its graph
/// answers searches.
/// Bugs prevented: the build gave its graph up with the outcome it could not
/// record, and the resumed one found the index registered and left the graph
/// alone, so the published index was never ready again until a reopen; and the
/// writes were told only once the graph was finished.
#[test]
fn a_build_that_cannot_record_its_outcome_refuses_first_vectors_until_resumed() {
    use coordinode_embed::db::REFUSE_CATALOG_MOVES;
    use coordinode_modality::{BuildState, IndexStore as _, LocalIndexStore};
    use std::sync::atomic::Ordering;

    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0, 0.0]})")
        .expect("stored before the index");
    let (reads, release) = hold_scan();
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    reads.recv_timeout(SOON).expect("the build is to read");
    let def = super::helpers::index_named(db.engine(), "l2_idx").expect("published");
    let state = |db: &Database| {
        LocalIndexStore::new(db.engine())
            .load_build(def.generation)
            .expect("read the build")
            .expect("recorded")
            .0
            .state
    };
    let operation = format!("operation {},", def.generation.as_raw());
    let fits = "CREATE (:Embed {name: 'fits', vec: [0.0, 1.0, 0.0]})";
    let other = "CREATE (:Embed {name: 'other', vec: [1.0, 0.0]})";

    REFUSE_CATALOG_MOVES.store(true, Ordering::Release);
    let (built, finish) =
        super::helpers::hold_at(&coordinode_query::index::vector_build::BEFORE_HAND_OVER);
    let (done, ends) = std::sync::mpsc::channel();
    let (waited, finish) = std::thread::scope(|scope| {
        // The scope's own: a failure in it lets the build go before the write
        // is joined.
        let finish = finish;
        let parks = on_wait();
        let writing = scope.spawn(|| {
            let written = run_shared(&db, other);
            done.send(()).unwrap_or_default();
            written
        });
        parks.recv_timeout(SOON).expect("the write waits");
        drop(release);
        built.recv_timeout(SOON).expect("the build read them all");
        ends.recv_timeout(SOON)
            .expect("the write does not wait for the graph");
        (writing.join().expect("the write"), finish)
    });
    for refused in [waited, run_shared(&db, fits)] {
        let refused = refused.expect_err("no outcome says what the index takes");
        assert!(refused.to_string().contains(&operation), "{refused}");
    }
    assert_eq!(embed_count(&mut db), 1, "nothing of either is stored");
    assert_eq!(dimension_taken(&db), None);
    assert!(
        matches!(state(&db), BuildState::Running { .. }),
        "{:?}",
        state(&db)
    );

    // The build ends as it was: refused, and nobody has it.
    drop(finish);
    db.index_build(def.generation, SOON)
        .expect("wait for the build")
        .expect("recorded");
    assert!(
        matches!(state(&db), BuildState::Running { .. }),
        "{:?}",
        state(&db)
    );
    REFUSE_CATALOG_MOVES.store(false, Ordering::Release);
    let resumed = db.resume_interrupted_index_builds().expect("resume");
    assert_eq!((resumed.published, resumed.untaken), (1, 0));
    assert_eq!(state(&db), BuildState::Published);
    let kept = super::helpers::index_named(db.engine(), "l2_idx").expect("the index stands");
    assert_eq!((kept.id, kept.generation), (def.id, def.generation));
    assert_eq!(dimension_taken(&db), Some(3));
    assert_eq!(
        refused(run_shared(&db, other)),
        VectorDomainError::DimensionMismatch { left: 2, right: 3 }
    );
    run_shared(&db, fits).expect("of the dimension taken");
    await_folded(&db);
    let health = db
        .vector_index_registry()
        .health_snapshot("Embed", "vec")
        .expect("the index");
    assert!(health.is_ready(), "{health:?}");
    assert_eq!(names(&nearest(&mut db, 2)), ["stored", "fits"]);
}

/// The wait of a first vector is within the statement's own bounds: thrown
/// or out of time, the write ends as any other does, with nothing stored and
/// nothing taken, while the build it waited for goes on.
#[test]
fn a_first_vector_waits_no_longer_than_its_statement() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_embed::db::StatementOptions;

    for thrown in [true, false] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE (:Embed {name: 'stored'})")
            .expect("bind the label before the index");
        let (reads, release) = hold_scan();
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: thrown.then(|| cancel.clone()),
            statement_timeout: (!thrown).then(|| {
                coordinode_core::txn::command::StatementTimeout::Limit(
                    std::time::Duration::from_millis(300),
                )
            }),
            ..StatementOptions::default()
        };
        let written = std::thread::scope(|scope| {
            let creating = scope.spawn(|| run_shared(&db, UNDECLARED));
            reads.recv_timeout(SOON).expect("the build is to read");
            let parks = on_wait();
            let writing = scope.spawn(|| {
                db.execute_cypher_shared_with(
                    "CREATE (:Embed {vec: [1.0, 0.0, 0.0]})",
                    None,
                    None,
                    &options,
                )
            });
            if thrown {
                parks.recv_timeout(SOON).expect("the write waits");
                cancel.cancel();
            }
            let written = writing.join().expect("the write");
            drop(release);
            creating.join().expect("the CREATE").expect("created");
            written
        });
        let stop = match written {
            Err(DatabaseError::Budget(stop)) => stop,
            other => panic!("thrown {thrown}: {:?}", other.map(|result| result.rows)),
        };
        assert_eq!(matches!(stop, BudgetStop::Cancelled), thrown, "{stop:?}");
        assert_eq!(embed_count(&mut db), 1, "nothing of it is stored");
        assert_eq!(dimension_taken(&db), None);
        db.execute_cypher("CREATE (:Embed {vec: [1.0, 0.0]})")
            .expect("still free");
        assert_eq!(dimension_taken(&db), Some(2));
    }
}

/// The dimension found in the stored vectors is the index's for good, though
/// no vector was ever committed under the index: the build over them alone
/// fixes it. With the last of them gone and the database reopened the index
/// still refuses another, and only DROP lets it go.
#[test]
fn the_dimension_of_stored_vectors_outlasts_them() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(tmp.path()).expect("open");
    db.execute_cypher("CREATE (:Embed {name: 'stored', vec: [1.0, 0.0]})")
        .expect("stored before the index");
    db.execute_cypher(UNDECLARED).expect("create l2 index");
    await_folded(&db);
    assert_eq!(dimension_taken(&db), Some(2), "by the build");
    after_writes(&db, "MATCH (n:Embed) DELETE n").expect("the last vector goes");
    drop(db);

    let mut db = Database::open(tmp.path()).expect("reopen");
    let other = "CREATE (:Embed {name: 'other', vec: [1.0, 0.0, 0.0]})";
    assert_eq!(
        refused(db.execute_cypher(other)),
        VectorDomainError::DimensionMismatch { left: 3, right: 2 }
    );
    db.execute_cypher("DROP VECTOR INDEX l2_idx").expect("drop");
    db.execute_cypher(UNDECLARED).expect("create it anew");
    db.execute_cypher(other).expect("a new index is free");
    assert_eq!(dimension_taken(&db), Some(3));
}

/// An index declared without a dimension over stored vectors of two is not
/// created: the statement says which, its name stays free, and writes of
/// either go on.
#[test]
fn a_create_over_vectors_of_two_dimensions_is_withdrawn() {
    let (mut db, _dir) = open_db();
    for vector in ["[1.0, 0.0]", "[1.0, 0.0, 0.0]"] {
        db.execute_cypher(&format!("CREATE (:Embed {{vec: {vector}}})"))
            .expect("stored before the index");
    }
    let config = || coordinode_query::index::VectorIndexConfig {
        dimensions: 0,
        ..Default::default()
    };
    let err = db
        .create_vector_index("l2_idx", "Embed", "vec", config())
        .expect_err("no index holds both")
        .to_string();
    assert!(err.contains("more than one dimension"), "{err}");
    assert!(super::helpers::index_named(db.engine(), "l2_idx").is_none());
    assert!(!db.vector_index_registry().has_index("Embed", "vec"));
    db.execute_cypher("CREATE (:Embed {vec: [1.0, 0.0, 0.0, 0.0]})")
        .expect("no index holds it");
    after_writes(&db, "MATCH (n:Embed) DELETE n").expect("delete them");
    db.create_vector_index("l2_idx", "Embed", "vec", config())
        .expect("the name is free");
}

/// A query vector its metric cannot evaluate is a domain error of the
/// statement, by the index's path and by the exhaustive one alike, never an
/// empty or NaN-scored answer.
#[test]
fn an_unevaluable_query_vector_is_a_domain_error() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(r#"CREATE VECTOR INDEX l2_idx ON :Embed(vec) OPTIONS {metric: "l2"}"#)
        .expect("create l2 index");
    db.execute_cypher("CREATE (:Embed {name: 'a', vec: [1.0, 0.0, 0.0]})")
        .expect("create");
    let params = || {
        std::collections::HashMap::from([(
            "q".to_string(),
            Value::Vector(vec![f32::INFINITY, 0.0, 0.0]),
        )])
    };
    for query in [
        "MATCH (n:Embed) WITH n, vector_distance(n.vec, $q) AS d ORDER BY d LIMIT 1 RETURN d",
        "MATCH (n:Embed) RETURN vector_distance(n.vec, $q) AS d",
    ] {
        match db.execute_cypher_with_params(query, params()) {
            Err(DatabaseError::VectorDomain(e)) => {
                assert_eq!(e, VectorDomainError::NonFinite { index: 0 }, "{query}")
            }
            other => panic!("{query}: expected a domain error, got {other:?}"),
        }
    }
    match db.execute_cypher("RETURN vector_similarity([0.0, 0.0], [1.0, 0.0]) AS s") {
        Err(DatabaseError::VectorDomain(VectorDomainError::ZeroVectorCosine)) => {}
        other => panic!("cosine of a zero vector: {other:?}"),
    }
}

/// An index created over stored data its metric cannot evaluate fails its
/// build with the reason, rather than leave the node out of an index that then
/// reports complete. No build is left to finish it, so a ranking by its metric
/// that goes to the index is an error whatever the policy lets a read take
/// during a build: over the label, or over the rows of a filter that leaves
/// enough of them for the index. One that evaluates the nodes themselves, for
/// the few rows of a selective filter or by another metric, does not depend on
/// the index and is answered. Before, the policy that takes a graph still
/// being filled took what the failed build had left.
#[test]
fn a_build_over_unindexable_stored_data_goes_offline_with_the_reason() {
    for policy in ["block", "partial-recall", "offline"] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE (:Embed {name: 'ok', vec: [1.0, 0.0]})")
            .expect("create");
        db.execute_cypher("CREATE (:Embed {name: 'zero', vec: [0.0, 0.0]})")
            .expect("stored before any index");
        // As many rows as a filtered ranking takes to the index.
        db.execute_cypher(
            "UNWIND range(1, 1000) AS i \
             CREATE (:Embed {name: 'far' + toString(i), kind: 'k', vec: [1.0, 5.0 + i * 0.001]})",
        )
        .expect("bulk create");
        db.execute_cypher(&format!(
            "CREATE VECTOR INDEX cos_idx ON :Embed(vec) \
             OPTIONS {{metric: \"cosine\", online_during_build: \"{policy}\"}}"
        ))
        .expect("create cosine index");
        let reason = offline_reason(&db);
        assert!(reason.contains("zero"), "{policy}: {reason}");

        const COSINE: &str = "vector_similarity(n.vec, [1.0, 0.0])";
        const L2: &str = "vector_distance(n.vec, [1.0, 0.0])";
        let mut best = |kept: &str, function: &str, order: &str| {
            db.execute_cypher(&format!(
                "MATCH (n:Embed) WHERE {kept} \
                 WITH *, {function} AS s ORDER BY s {order} LIMIT 1 RETURN n.name AS name"
            ))
        };

        // Through the index: the label, and the thousand rows of a filter.
        for kept in [&format!("{COSINE} IS NOT NULL"), "n.kind = 'k'"] {
            let err = match best(kept, COSINE, "DESC") {
                Err(e) => e.to_string(),
                Ok(rows) => panic!("{policy}: {kept}: answered {rows:?}"),
            };
            assert!(err.contains("failed to build"), "{policy}: {kept}: {err}");
        }
        // By the nodes: the one row of a filter, and another metric.
        for (kept, function, order) in [
            ("n.name = 'ok'", COSINE, "DESC"),
            (&format!("{L2} IS NOT NULL"), L2, "ASC"),
        ] {
            let rows = best(kept, function, order)
                .unwrap_or_else(|e| panic!("{policy}: {kept}: by the nodes: {e}"));
            assert_eq!(rows.len(), 1, "{policy}: {kept}");
            assert_eq!(
                rows[0].get("name"),
                Some(&Value::String("ok".into())),
                "{policy}: {kept}"
            );
        }
    }
}

/// An index created over stored vectors of another dimension than it declares
/// fails its build with the reason. It must not turn ready at the dimension it
/// found: every write of the declared one would then be refused by the graph.
#[test]
fn a_build_over_stored_vectors_of_another_dimension_goes_offline() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Embed {name: 'narrow', vec: [1.0, 0.0]})")
        .expect("stored before any index");
    db.execute_cypher(
        r#"CREATE VECTOR INDEX emb_idx ON :Embed(vec) OPTIONS {metric: "l2", dimensions: 3}"#,
    )
    .expect("create the index");
    let reason = offline_reason(&db);
    assert!(reason.contains("dimensions differ: 2 and 3"), "{reason}");
}

/// Why the build of the index on `:Embed(vec)` failed, once it has.
fn offline_reason(db: &Database) -> String {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        match db.vector_index_registry().health_snapshot("Embed", "vec") {
            Some(coordinode_vector::health::IndexHealthState::Offline { reason }) => {
                return reason.to_string();
            }
            Some(coordinode_vector::health::IndexHealthState::Ready { .. }) => {
                panic!("a build that left a node out reported ready")
            }
            _ => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the build never ended"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }
}
