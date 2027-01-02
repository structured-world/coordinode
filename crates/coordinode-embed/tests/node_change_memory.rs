//! What a statement that changes a node really allocates, against the limit it
//! runs under: memory taken before it was charged shows even when the
//! statement is refused in the end.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, DEFAULT_QUERY_MEMORY_LIMIT};
use coordinode_core::graph::types::Value;
use coordinode_embed::db::TransactionId;
use coordinode_embed::{Database, DatabaseError};
use coordinode_storage::engine::config::{
    Durability, EndpointConfig, FlushPolicy, Media, StorageConfig, Tier,
};
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// The plan and the handles of a small statement, whatever it reads.
const HANDLES: u64 = 256 << 10;

/// [`Database::open_in_memory`] that compacts nothing. A compaction drops the
/// blocks of the tables it replaced from the shared cache, and one of them
/// that a statement is reading right then is freed by the statement: the
/// allocator then takes a block of the cache for the statement's own.
fn open_without_compaction() -> Database {
    open_flushing(FlushPolicy::default())
}

/// [`open_without_compaction`] whose writes reach a table as `policy` says. A
/// write flushed by itself is a table of its own, and with nothing compacting
/// them a few hundred stop the commits: a longer preparation is flushed by
/// hand, as one.
fn open_flushing(policy: FlushPolicy) -> Database {
    let mut config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
        "memory",
        std::path::Path::new("/node-change-memory"),
        Media::Ram,
        Durability::Volatile,
        Tier::Memory,
    )])
    .with_fs(Arc::new(lsm_tree::fs::MemFs::new()));
    config.compaction_workers = 0;
    config.flush_policy = policy;
    Database::open_with_config(config).expect("open")
}

/// Run `query` within `limit`, holding no more than that at any moment.
fn run(
    db: &mut Database,
    tx: Option<TransactionId>,
    limit: u64,
    query: &str,
) -> Result<Value, DatabaseError> {
    run_with(db, tx, limit, query, HashMap::new())
}

/// [`run`] with `given` bound to the parameters of `query`.
fn run_with(
    db: &mut Database,
    tx: Option<TransactionId>,
    limit: u64,
    query: &str,
    given: HashMap<String, Value>,
) -> Result<Value, DatabaseError> {
    db.set_query_memory_limit(limit).expect("a limit");
    let (rows, held) = held_against(Arc::new(move || limit), || match tx {
        Some(tx) => db.execute_in_transaction(tx, query, Some(given)),
        None => db.execute_cypher_with_params(query, given),
    });
    eprintln!("{query}, limit {limit}: peak {}", held.transient);
    assert!(held.transient > 0, "the allocator records nothing");
    assert!(
        held.transient as u64 <= limit + HANDLES,
        "{query}: {} bytes held under a limit of {limit}",
        held.transient
    );
    let rows = rows?;
    let [row] = &rows[..] else {
        panic!("{query}: {} rows", rows.len());
    };
    Ok(row.get("a").expect("the answer").clone())
}

/// [`run_with`] in a transaction of its own, committed once `query` is done: a
/// commit fills buffers of the store, which no statement is charged for. A
/// refusal ends the transaction.
fn run_staged(
    db: &mut Database,
    limit: u64,
    query: &str,
    given: HashMap<String, Value>,
) -> Result<Value, DatabaseError> {
    let tx = db.begin_transaction().expect("begin");
    let done = run_with(db, Some(tx), limit, query, given)?;
    db.commit_transaction(tx).expect("commit");
    Ok(done)
}

fn assert_refused_for_room(outcome: Result<Value, DatabaseError>, query: &str) {
    assert!(
        matches!(
            outcome,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{query}: {outcome:?}"
    );
}

/// A list a pending change is pushed to grows where the record is read, here
/// by its id, and not before there is room for the longer one beside it. Bug
/// prevented: the pushed value alone was charged first, and the doubled list
/// once made.
#[test]
fn a_list_a_pending_change_grows_is_paid_before_it_grows() {
    // As many as a list grown one by one has room for.
    const ITEMS: usize = 1 << 15;
    let list = (ITEMS * core::mem::size_of::<rmpv::Value>()) as u64;
    let mut db = Database::open_in_memory().expect("open");
    let doc = rmpv::Value::Map(vec![
        ("mark".into(), 1.into()),
        ("tags".into(), rmpv::Value::Array(vec![0.into(); ITEMS])),
    ]);
    db.execute_cypher_with_params(
        "CREATE (:Doc {doc: $doc})",
        HashMap::from([("doc".to_string(), Value::Document(doc))]),
    )
    .expect("the document");
    let id = "MATCH (n:Doc) RETURN id(n) AS a";
    let id = run(&mut db, None, DEFAULT_QUERY_MEMORY_LIMIT, id).expect(id);
    let Value::Int(id) = id else {
        panic!("{id:?} is no id");
    };
    let read = &format!("MATCH (n:Doc) WHERE id(n) = {id} RETURN n.doc.mark AS a");
    let tags = &format!("MATCH (n:Doc) WHERE id(n) = {id} RETURN n.doc.tags AS a");
    // Room for the list as it is read, and not for it and one twice as long.
    let short = list * 5 / 2;
    for (pushed, limit, enough) in [
        (false, short, true),
        (true, short, false),
        (true, DEFAULT_QUERY_MEMORY_LIMIT, true),
    ] {
        let tx = db.begin_transaction().expect("begin");
        if pushed {
            db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
                .expect("a limit");
            let push = "MATCH (n:Doc) SET doc_push(n.doc.tags, 1)";
            db.execute_in_transaction(tx, push, None).expect(push);
        }
        let mark = run(&mut db, Some(tx), limit, read);
        if enough {
            assert_eq!(mark.expect(read), Value::Int(1));
            // The list itself, in the transaction that changed it.
            let mut expected = vec![0.into(); ITEMS];
            if pushed {
                expected.push(1.into());
            }
            let read = run(&mut db, Some(tx), DEFAULT_QUERY_MEMORY_LIMIT, tags);
            let Value::Document(rmpv::Value::Array(read)) = read.expect(tags) else {
                panic!("the tags are no list");
            };
            assert!(
                read == expected,
                "pushed {pushed}: {} items, the last {:?}",
                read.len(),
                read.last()
            );
            db.rollback_transaction(tx).expect("rollback");
        } else {
            // The refusal ends the transaction.
            assert_refused_for_room(mark, read);
        }
    }
}

/// The labels that choose the triggers of a change are read without the
/// properties of the node. Bug prevented: the whole node was read, its bytes
/// and its properties, before a trigger was looked for.
#[test]
fn a_change_reads_no_property_to_choose_its_triggers() {
    const LARGE: usize = 1 << 20;
    // Room for the row and the record it is made of or changed by, and for no
    // third copy of the property.
    const TWICE: u64 = LARGE as u64 * 5 / 2;
    let mut db = Database::open_in_memory().expect("open");
    let trigger = |label: &str| {
        format!(
            "CREATE TRIGGER of_{label} ON :{label} UPDATE BEFORE COMMIT EXECUTE CREATE (x:Audit)"
        )
    };
    let change = "MATCH (n:Doc) WHERE size(n.large) > 0 SET n.seen = 1 RETURN n.seen AS a";
    let audits = "MATCH (x:Audit) RETURN count(x) AS a";
    db.execute_cypher(&trigger("Other")).expect("a trigger");
    // The store's own buffers are made at the first write of each kind: here,
    // and not under the limit.
    db.execute_cypher("CREATE (:Doc {large: 'x'})")
        .expect("a small node");
    db.execute_cypher(change).expect(change);
    // Made anew for each change: the store folds one it holds beside the
    // record on every read of it.
    let large_node = |db: &mut Database| {
        db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
            .expect("a limit");
        db.execute_cypher("MATCH (n:Doc) DETACH DELETE n")
            .expect("no node");
        db.execute_cypher_with_params(
            "CREATE (:Doc {large: $large})",
            HashMap::from([("large".to_string(), Value::String("x".repeat(LARGE)))]),
        )
        .expect("the large node");
    };
    large_node(&mut db);

    let changed = run_staged(&mut db, TWICE, change, HashMap::new());
    assert_eq!(changed.expect("room for the row"), Value::Int(1));
    let none = run(&mut db, None, TWICE, audits);
    assert_eq!(none.expect(audits), Value::Int(0));

    large_node(&mut db);
    db.execute_cypher(&trigger("Doc")).expect("a trigger");
    let refused = run_staged(&mut db, TWICE, change, HashMap::new());
    assert_refused_for_room(refused, change);
    let none = run(&mut db, None, TWICE, audits);
    assert_eq!(none.expect(audits), Value::Int(0));
    let changed = run_staged(&mut db, 8 * LARGE as u64, change, HashMap::new());
    assert_eq!(changed.expect("room for them all"), Value::Int(1));
    let one = run(&mut db, None, TWICE, audits);
    assert_eq!(one.expect(audits), Value::Int(1));
}

/// Moving the end of an indexed version of a temporal node, and closing it
/// for the next one, hold no unpaid copy of its other properties: whatever
/// the limit, no more is held than it, and a refusal leaves the version, its
/// index entry and the history as they were. Bug prevented: the whole record
/// was copied, unpaid, to tell the index one property had changed.
#[test]
fn an_indexed_version_is_ended_without_an_unpaid_copy() {
    const LARGE: usize = 1 << 20;
    const STEP: u64 = LARGE as u64 / 4;
    const END: i64 = 4_000_000_000_000_000;
    let mut db = Database::open_in_memory().expect("open");
    for ddl in [
        "CREATE NODE TYPE Doc TEMPORAL WITH \
         (key: INT, seen: INT, large: STRING, valid_from: INT, valid_to: INT)",
        "CREATE UNIQUE INDEX doc_key ON :Doc(key)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    db.execute_cypher_with_params(
        "CREATE (:Doc {key: 1, seen: 0, large: $large, valid_from: 1})",
        HashMap::from([("large".to_string(), Value::String("x".repeat(LARGE)))]),
    )
    .expect("the large node");
    // The first write of a property name commits the name, on its own.
    db.execute_cypher("CREATE (:Doc {key: 2, seen: 0, valid_from: 1, valid_to: 2})")
        .expect("every name");
    let now = |db: &mut Database, what: &str| {
        let read = format!("MATCH (n:Doc {{key: 1}}) RETURN {what} AS a");
        run(db, None, DEFAULT_QUERY_MEMORY_LIMIT, &read).expect(&read)
    };
    for (change, end, seen) in [
        (format!("n.valid_to = {END}"), Value::Int(END), 0),
        ("n.valid_to = NULL".to_string(), Value::Null, 0),
        ("n.seen = 1".to_string(), Value::Null, 1),
    ] {
        let before = (now(&mut db, "n.valid_to"), now(&mut db, "n.seen"));
        let start = now(&mut db, "n.valid_from");
        let query = format!("MATCH (n:Doc {{key: 1}}) SET {change} RETURN 1 AS a");
        let mut refused = 0;
        let mut room = 1..=48;
        loop {
            let limit = STEP * room.next().expect("room for the change");
            // Staged alone: a commit makes buffers of the store.
            let tx = db.begin_transaction().expect("begin");
            let changed = run(&mut db, Some(tx), limit, &query);
            if let Ok(one) = changed {
                assert_eq!(one, Value::Int(1));
                db.commit_transaction(tx).expect("commit");
                break;
            }
            assert_refused_for_room(changed, &query);
            refused += 1;
            let left = (now(&mut db, "n.valid_to"), now(&mut db, "n.seen"));
            assert_eq!(left, before, "{query}");
            assert_eq!(now(&mut db, "n.valid_from"), start, "{query}");
        }
        assert!(refused > 0, "{query}: a quarter of the property was enough");
        let after = (now(&mut db, "n.valid_to"), now(&mut db, "n.seen"));
        assert_eq!(after, (end, Value::Int(seen)), "{query}");
        assert_eq!(now(&mut db, "size(n.large)"), Value::Int(LARGE as i64));
    }

    // The value is kept for every time the version holds, as its end moves.
    db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
        .expect("a limit");
    let end = |at: String| format!("MATCH (n:Doc {{key: 1}}) SET n.valid_to = {at}");
    let ended = end(END.to_string());
    db.execute_cypher(&ended).expect(&ended);
    let taken = format!("CREATE (:Doc {{key: 1, seen: 2, valid_from: {END}}})");
    db.execute_cypher(&taken).expect(&taken);
    for past in [end((END + 1).to_string()), end("NULL".to_string())] {
        let refused = db.execute_cypher(&past);
        assert!(
            matches!(refused, Err(DatabaseError::UniqueViolation { .. })),
            "{past}: {refused:?}"
        );
        assert_eq!(now(&mut db, "n.valid_to"), Value::Int(END), "{past}");
    }
}

/// A scan of a label reads the records where the store holds them, however
/// many it goes through, and takes from each what the query names: a statement
/// with less room than one property it does not name answers, and holds no copy
/// of one. A property it names is paid for, and refused without the room. Bug
/// prevented: the records of a whole batch were copied, unpaid.
#[test]
fn a_label_scan_copies_only_what_it_names() {
    const LARGE: usize = 1 << 20;
    const NODES: i64 = 8;
    let mut db = Database::open_in_memory().expect("open");
    for id in 1..=NODES {
        db.execute_cypher_with_params(
            "CREATE (:Doc {id: $id, large: $large})",
            HashMap::from([
                ("id".to_string(), Value::Int(id)),
                ("large".to_string(), Value::String("x".repeat(LARGE))),
            ]),
        )
        .expect("a large node");
    }
    let limit = LARGE as u64 / 2;
    let sum = "MATCH (n:Doc) RETURN sum(n.id) AS a";
    let (read, held) = held_against(Arc::new(move || limit), || run(&mut db, None, limit, sum));
    assert_eq!(read.expect(sum), Value::Int(NODES * (NODES + 1) / 2));
    assert!(held.transient > 0, "the allocator records nothing");
    assert!(
        held.transient as u64 <= limit + HANDLES,
        "{} bytes held within {limit}",
        held.transient
    );
    let large = "MATCH (n:Doc) RETURN max(n.large) AS a";
    assert_refused_for_room(run(&mut db, None, limit, large), large);
}

/// A scan of a `STORAGE COLUMNAR` table reads its rows where the engine's
/// batch keeps them: one refused for a large value it does not even answer
/// with holds nothing the engine's own scan of the table does not, and one
/// with room answers. What the engine takes to make a batch is measured
/// apart, by the same scan with nothing done to its batches. Bug prevented:
/// every value of a batch was copied twice before the statement was asked for
/// the room of one copy.
#[test]
fn a_columnar_scan_copies_no_value_beside_its_batch() {
    use lsm_tree::table::columnar::{COL_SEQNO, COL_USER_KEY, COL_VALUE, COL_VALUE_TYPE};

    const LARGE: usize = 1 << 20;
    const ROWS: i64 = 4;
    let mut db = open_without_compaction();
    db.execute_cypher("CREATE TABLE Trade (id BIGINT PRIMARY KEY, note TEXT) STORAGE COLUMNAR")
        .expect("a table");
    for id in 1..=ROWS {
        db.execute_cypher_with_params(
            "CREATE (:Trade {id: $id, note: $note})",
            HashMap::from([
                ("id".to_string(), Value::Int(id)),
                ("note".to_string(), Value::String("x".repeat(LARGE))),
            ]),
        )
        .expect("a large row");
    }
    let tree = db.engine().table_tree_id("Trade").expect("its name");
    let tree = db.engine().columnar_table_tree(&tree).expect("its tree");
    let source = || {
        let ((rows, largest), held) = held_against(Arc::new(|| 0), || {
            let (mut rows, mut largest) = (0, 0);
            for batch in tree
                .columnar_scan(
                    &[COL_USER_KEY, COL_SEQNO, COL_VALUE_TYPE, COL_VALUE],
                    None,
                    u64::MAX,
                    ..,
                )
                .expect("scan")
            {
                let batch = batch.expect("a batch");
                rows += i64::from(batch.row_count);
                let size: usize = batch.columns.iter().map(|c| c.data.len()).sum();
                eprintln!("a batch of {} rows, {size} bytes", batch.row_count);
                largest = largest.max(size as u64);
            }
            (rows, largest)
        });
        assert_eq!(rows, ROWS);
        (held.transient as u64, largest)
    };
    // The first one leaves in the cache what every later one finds there.
    source();
    let (source, largest) = source();

    let query = "MATCH (t:Trade) RETURN t.id AS a";
    let mut scan = |limit: u64| {
        db.set_query_memory_limit(limit).expect("a limit");
        let (rows, held) = held_against(Arc::new(move || limit), || db.execute_cypher(query));
        eprintln!(
            "limit {limit}: the statement held {} at most, the engine's scan {source}",
            held.transient
        );
        (rows, held.transient as u64)
    };
    let (refused, held) = scan(LARGE as u64 / 2);
    assert_refused_for_room(refused.map(|rows| Value::Int(rows.len() as i64)), query);
    assert!(
        held <= source + HANDLES,
        "{held} bytes held for a refusal, {source} of them the engine's"
    );

    // Room for the largest batch the engine makes of the table, however many
    // rows it puts in one, and for a whole record read out of it twice over.
    let room = largest + 4 * LARGE as u64;
    let (rows, held) = scan(room);
    assert!(
        held <= room + source + HANDLES,
        "{held} bytes held within a limit of {room}"
    );
    let mut ids: Vec<Value> = rows
        .expect("room for a batch and a row")
        .iter()
        .map(|row| row.get("a").expect("the id").clone())
        .collect();
    ids.sort_by_key(|id| match id {
        Value::Int(id) => *id,
        other => panic!("{other:?} is no id"),
    });
    assert_eq!(ids, (1..=ROWS).map(Value::Int).collect::<Vec<_>>());
}

/// An event queued for a trigger that fires after the commit is paid for
/// before it is encoded: a write refused for the events of its triggers
/// leaves neither itself, nor an event, nor what one would do, and one with
/// room for its event has it done, once. The same write with as many triggers
/// that queue nothing fits the limit, so the events are what is refused. Bug
/// prevented: each event was encoded, unpaid, before the transaction was
/// asked for the room of a second copy.
#[test]
fn an_event_after_the_commit_is_paid_before_it_is_encoded() {
    const TEXT: usize = 1 << 20;
    const TRIGGERS: usize = 8;
    // Less than the events of all the triggers and the write itself take. No
    // whole number of texts, so an unpaid one shows past the limit.
    const LIMIT: u64 = 17 * TEXT as u64 / 2;
    let mut db = Database::open_in_memory().expect("open");
    for n in 0..TRIGGERS {
        for ddl in [
            format!("CREATE TRIGGER now{n} ON :Now CREATE BEFORE COMMIT EXECUTE CREATE (x:Seen)"),
            format!(
                "CREATE TRIGGER later{n} ON :Later CREATE AFTER COMMIT EXECUTE CREATE (x:Seen)"
            ),
        ] {
            db.execute_cypher(&ddl).expect(&ddl);
        }
    }
    db.execute_cypher(
        "CREATE TRIGGER one ON :One CREATE AFTER COMMIT \
         EXECUTE CREATE (x:Audit {event: $event, new: $after})",
    )
    .expect("one trigger");
    let made = |label: &str| format!("CREATE (n:{label} {{text: $text}}) RETURN 1 AS a");
    let text = |len: usize| HashMap::from([("text".to_string(), Value::String("x".repeat(len)))]);
    let seen = "MATCH (n:Seen) RETURN count(n) AS a";
    let ample = DEFAULT_QUERY_MEMORY_LIMIT;
    // The store's own buffers, made at the first write of each kind. The write
    // commits on its own, and its events are done before it returns.
    db.execute_cypher_with_params(&made("Later"), text(1))
        .expect("a small write");
    let done = run(&mut db, None, ample, seen);
    assert_eq!(done.expect(seen), Value::Int(TRIGGERS as i64));
    assert_eq!(db.dispatch_after_commit_triggers().fired, 0, "done once");
    let again = run(&mut db, None, ample, seen);
    assert_eq!(again.expect(seen), Value::Int(TRIGGERS as i64));
    db.execute_cypher("MATCH (n) DETACH DELETE n")
        .expect("no small write");

    let now = made("Now");
    let fits = run_staged(&mut db, LIMIT, &now, text(TEXT));
    assert_eq!(fits.expect("room without events"), Value::Int(1));
    let later = made("Later");
    let refused = run_staged(&mut db, LIMIT, &later, text(TEXT));
    assert_refused_for_room(refused, &later);
    let report = db.dispatch_after_commit_triggers();
    assert_eq!(
        (report.fired, report.retried, report.dead_lettered),
        (0, 0, 0),
        "{report:?}"
    );
    for (query, expected) in [
        ("MATCH (n:Later) RETURN count(n) AS a", 0),
        // Those of the write that fitted.
        (seen, TRIGGERS as i64),
    ] {
        let left = run(&mut db, None, ample, query);
        assert_eq!(left.expect(query), Value::Int(expected), "{query}");
    }

    let one = made("One");
    let done = run_with(&mut db, None, ample, &one, text(TEXT));
    assert_eq!(done.expect("room for an event"), Value::Int(1));
    let report = db.dispatch_after_commit_triggers();
    assert_eq!(
        (report.fired, report.retried, report.dead_lettered),
        (0, 0, 0),
        "{report:?}"
    );
    for (query, expected) in [
        ("MATCH (x:Audit) RETURN count(x) AS a", Value::Int(1)),
        (
            "MATCH (x:Audit) RETURN x.event AS a",
            Value::String("CREATE".into()),
        ),
        (
            "MATCH (x:Audit) RETURN size(x.new.text) AS a",
            Value::Int(TEXT as i64),
        ),
    ] {
        let read = run(&mut db, None, ample, query);
        assert_eq!(read.expect(query), expected, "{query}");
    }
}

/// A MERGE refused for room leaves nothing of itself: neither the target it
/// looked for, nor the relationship, nor a source it had made before.
#[test]
fn a_merge_refused_for_room_writes_nothing() {
    const LARGE: usize = 1 << 20;
    let mut db = Database::open_in_memory().expect("open");
    let given = || HashMap::from([("text".to_string(), Value::String("x".repeat(LARGE)))]);
    for merge in ["MERGE", "MERGE ALL"] {
        let query = format!("{merge} (a:Hub {{id: 1}})-[r:LINKS]->(b:Doc {{t: $text}})");
        // The value put into the plan fits, and no copy of it beside that.
        db.set_query_memory_limit(LARGE as u64 * 3 / 2)
            .expect("a limit");
        let refused = db.execute_cypher_with_params(&query, given());
        assert_refused_for_room(refused.map(|rows| Value::Int(rows.len() as i64)), &query);
        db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
            .expect("a limit");
        let count = "MATCH (n) RETURN count(n) AS a";
        let left = run(&mut db, None, DEFAULT_QUERY_MEMORY_LIMIT, count);
        assert_eq!(left.expect(count), Value::Int(0), "{query}");
    }
    let query = "MERGE (a:Hub {id: 1})-[r:LINKS]->(b:Doc {t: $text})";
    db.execute_cypher_with_params(query, given()).expect(query);
    let linked = "MATCH (:Hub {id: 1})-[:LINKS]->(b:Doc) RETURN size(b.t) AS a";
    let read = run(&mut db, None, DEFAULT_QUERY_MEMORY_LIMIT, linked);
    assert_eq!(read.expect(linked), Value::Int(LARGE as i64));
}

/// The definitions of the triggers a change fires are paid for before they
/// are decoded and as long as they are held: for one label at a time when a
/// node is made, for every label of the node when one is changed, and for a
/// relationship. A change refused for them writes nothing. It is so for
/// definitions read from memory and from a table alike: the blocks they are
/// read in belong to the shared cache, and the change pays for what it decodes.
/// Bug prevented: a change was charged for the parameters of its triggers
/// alone.
#[test]
fn a_large_trigger_is_paid_for_before_the_change_it_fires_on() {
    const BODY: usize = 1 << 20;
    // Room for one of them decoded, and for two.
    const ONE: u64 = 3 * BODY as u64 / 2;
    const TWO: u64 = 5 * BODY as u64 / 2;
    let trigger = |name: &str, on: &str, room: usize| {
        let room = " ".repeat(room);
        format!("CREATE TRIGGER {name} ON {on} BEFORE COMMIT EXECUTE CREATE{room}(x:Audit)")
    };
    let made = "CREATE (n:Doc:Extra {a: 1}) RETURN n.a AS a";
    let changed = "MATCH (n:Doc) SET n.a = 1 RETURN n.a AS a";
    let linked = "MATCH (n:Doc) CREATE (n)-[r:LINKS {a: 1}]->(n) RETURN r.a AS a";
    let (nodes, links) = (
        "MATCH (n:Doc) WHERE n.a = 1 RETURN count(n) AS a",
        "MATCH (:Doc)-[r:LINKS]->(:Doc) RETURN count(r) AS a",
    );
    let cases = [
        (
            [":Doc CREATE", ":Extra CREATE"],
            None,
            made,
            nodes,
            BODY as u64,
            ONE,
            2,
        ),
        (
            [":Doc UPDATE", ":Extra UPDATE"],
            Some("CREATE (:Doc:Extra {a: 0})"),
            changed,
            nodes,
            ONE,
            TWO,
            2,
        ),
        (
            ["[:LINKS] CREATE", "[:OTHER] CREATE"],
            Some("CREATE (:Doc:Extra {a: 0})"),
            linked,
            links,
            BODY as u64,
            ONE,
            1,
        ),
    ];
    for ((event, before, change, left, short, enough, fired), in_table) in cases
        .into_iter()
        .flat_map(|case| [(case, false), (case, true)])
    {
        let mut db = open_without_compaction();
        db.execute_cypher("CREATE LABEL Extra AUXILIARY")
            .expect("a second label");
        // The same change with small triggers first, and nothing left of it:
        // the store's own buffers are made at the first write of each kind,
        // and not under the limit.
        for room in [1, BODY] {
            if let Some(before) = before {
                db.execute_cypher(before).expect(before);
            }
            for (name, on) in ["first", "second"].into_iter().zip(event) {
                db.execute_cypher(&trigger(name, on, room)).expect(on);
            }
            if room == BODY {
                break;
            }
            db.execute_cypher(change).expect(change);
            for undo in [
                "MATCH (n) DETACH DELETE n",
                "DROP TRIGGER first",
                "DROP TRIGGER second",
            ] {
                db.execute_cypher(undo).expect(undo);
            }
        }
        // One that is disabled takes no room.
        db.execute_cypher(&trigger("idle", event[0], BODY))
            .expect("a third trigger");
        db.execute_cypher("ALTER TRIGGER idle DISABLE")
            .expect("disabled");
        if in_table {
            db.persist().expect("a table");
        }
        let audits = "MATCH (x:Audit) RETURN count(x) AS a";
        let counted = |db: &mut Database, query| {
            run(db, None, DEFAULT_QUERY_MEMORY_LIMIT, query).expect(query)
        };

        let refused = run_staged(&mut db, short, change, HashMap::new());
        assert_refused_for_room(refused, change);
        assert_eq!(counted(&mut db, left), Value::Int(0), "{change}");
        assert_eq!(counted(&mut db, audits), Value::Int(0), "{change}");

        let done = run_staged(&mut db, enough, change, HashMap::new());
        assert_eq!(done.expect("room for the triggers"), Value::Int(1));
        assert_eq!(counted(&mut db, left), Value::Int(1), "{change}");
        assert_eq!(counted(&mut db, audits), Value::Int(fired), "{change}");
    }
}

/// A change of what a type implies holds the names of the ancestors it goes
/// through, each reached in many ways, within its limit: refused, it never
/// held more than that, and it changed nothing; with room for each of them it
/// succeeds within that room.
/// Bug prevented: the names met were copied, unpaid, for every way to them.
#[test]
fn a_change_of_implications_holds_its_ancestors_within_its_limit() {
    use coordinode_core::schema::definition::LabelSchema;
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};

    const LAYERS: usize = 128;
    const WIDE: usize = 2;
    const NAME: usize = 8 << 10;
    const NAMES: u64 = (LAYERS * WIDE * NAME) as u64;
    const CHANGE: &str = "ALTER NODE TYPE Task SET IMPLIES (L000x0, Gained)";
    let name = |layer: usize, at: usize| match (layer, at) {
        (0, 0) => "L000x0".to_string(),
        _ => format!("L{layer:03}x{at}{}", "x".repeat(NAME)),
    };
    let mut db = open_flushing(FlushPolicy::Manual);
    for label in ["Task", "Gained"] {
        db.execute_cypher(&format!("CREATE NODE TYPE {label} WITH (title: STRING)"))
            .expect(label);
    }
    let store = LocalSchemaStore::new(db.engine());
    for layer in (0..LAYERS).rev() {
        for at in 0..WIDE {
            let mut label = LabelSchema::new_node_id(name(layer, at));
            if layer + 1 < LAYERS {
                label.set_implies((0..WIDE).map(|to| name(layer + 1, to)).collect());
            }
            store.save_label(&label).expect("an ancestor");
        }
    }
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (L000x0)")
        .expect("the common part");
    // The definitions are read from a table, as they are after a restart.
    db.persist().expect("a table of them");
    let declared = |db: &Database| {
        LocalSchemaStore::new(db.engine())
            .load_label("Task")
            .expect("read the catalog")
            .expect("declared")
    };
    let before = declared(&db);

    let mut change = |limit: u64| {
        db.set_query_memory_limit(limit).expect("a limit");
        let (rows, held) = held_against(Arc::new(move || limit), || db.execute_cypher(CHANGE));
        eprintln!("limit {limit}: peak {}", held.transient);
        assert!(
            held.transient as u64 <= limit + HANDLES,
            "{} bytes held under a limit of {limit}",
            held.transient
        );
        (rows.map(|rows| rows.len()), declared(&db))
    };
    let (refused, left) = change(NAMES);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(left, before);
    let (changed, now) = change(8 * NAMES);
    assert_eq!(changed.expect("room for each ancestor once"), 1);
    assert_eq!(now.implies(), ["Gained", "L000x0"]);
}

/// A change of what a type implies pays for the type's own definition before
/// it is decoded, however short the lists: without room for it the statement
/// is refused having held next to nothing, one that asks for what is in force
/// already the same way, and the definition stands. With room both answer.
/// Bug prevented: the definition was decoded outside the statement's memory,
/// and the change kept a copy of all of it for its answer.
#[test]
fn a_change_of_implications_pays_for_the_definition_it_changes() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};

    const PROPERTIES: usize = 256;
    const NAME: usize = 8 << 10;
    const DEFINITION: u64 = (PROPERTIES * NAME) as u64;
    const AGAIN: &str = "ALTER NODE TYPE Task SET IMPLIES (Thing)";
    const CHANGE: &str = "ALTER NODE TYPE Task SET IMPLIES (Gained, Thing)";
    let mut db = open_without_compaction();
    for label in ["Thing", "Gained"] {
        db.execute_cypher(&format!("CREATE NODE TYPE {label} WITH (title: STRING)"))
            .expect(label);
    }
    let mut task = LabelSchema::new_node_id("Task");
    task.add_property(PropertyDef::new("title", PropertyType::String));
    for n in 0..PROPERTIES {
        let name = format!("p{n:03}{}", "x".repeat(NAME));
        task.add_property(PropertyDef::new(name, PropertyType::Int));
    }
    LocalSchemaStore::new(db.engine())
        .save_label(&task)
        .expect("a wide type");
    let declared = |db: &Database| {
        LocalSchemaStore::new(db.engine())
            .load_label("Task")
            .expect("read the catalog")
            .expect("declared")
    };
    let changed = |db: &mut Database, statement: &str, limit: u64| {
        db.set_query_memory_limit(limit).expect("a limit");
        let (rows, held) = held_against(Arc::new(move || limit), || db.execute_cypher(statement));
        eprintln!("{statement}, limit {limit}: peak {}", held.transient);
        assert!(
            held.transient as u64 <= limit + HANDLES,
            "{} bytes held under a limit of {limit}",
            held.transient
        );
        rows.map(|rows| rows[0].get("changed").cloned())
    };
    // A definition is paid for by the most its encoding could decode to, many
    // times what this one does.
    let (short, enough) = (DEFINITION / 8, 1 << 30);
    let first = changed(&mut db, AGAIN, enough).expect("room for the definition");
    assert_eq!(first, Some(Value::Bool(true)));
    let before = declared(&db);

    for statement in [AGAIN, CHANGE] {
        let refused = changed(&mut db, statement, short);
        assert!(
            matches!(
                refused,
                Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
            ),
            "{refused:?}"
        );
        assert_eq!(declared(&db), before, "{statement}");
    }

    let again = changed(&mut db, AGAIN, enough).expect("room for the definition");
    assert_eq!(again, Some(Value::Bool(false)));
    assert_eq!(declared(&db), before);
    let done = changed(&mut db, CHANGE, enough).expect("room for the change");
    assert_eq!(done, Some(Value::Bool(true)));
    assert_eq!(declared(&db).implies(), ["Gained", "Thing"]);
}

/// Counting a label asks the catalog whether its counter may answer, and holds
/// none of its definitions for that: the count is exact under a limit shorter
/// than any of them, and its EXPLAIN too. Bug prevented: every definition of
/// the catalog was decoded, unpaid, for one count.
#[test]
fn a_count_holds_no_definition_of_a_large_catalog() {
    const LABELS: usize = 8;
    // The names of one, longer than the limit and the handles together.
    const DEFINITION: usize = 512 << 10;
    const NAME: usize = 1 << 10;
    const LIMIT: u64 = DEFINITION as u64 / 4;
    let count = "MATCH (n:Doc) RETURN count(n) AS a";
    let mut db = Database::open_in_memory().expect("open");
    db.execute_cypher("CREATE (:Doc), (:Doc)").expect("nodes");
    // The same count, its catalog small.
    let two = run(&mut db, None, LIMIT, count);
    assert_eq!(two.expect("a small catalog"), Value::Int(2));

    let properties: Vec<String> = (0..DEFINITION / NAME)
        .map(|n| format!("p{n:0width$}: STRING", width = NAME))
        .collect();
    let properties = properties.join(", ");
    for label in 0..LABELS {
        db.set_query_memory_limit(DEFAULT_QUERY_MEMORY_LIMIT)
            .expect("a limit");
        db.execute_cypher(&format!("CREATE NODE TYPE Wide{label} WITH ({properties})"))
            .expect("a wide type");
    }

    let two = run(&mut db, None, LIMIT, count);
    assert_eq!(two.expect("a large catalog"), Value::Int(2));
    let explained = db.explain_cypher(count).expect("a large catalog");
    assert!(explained.contains("NodeCountFromCounter"), "{explained}");
}
