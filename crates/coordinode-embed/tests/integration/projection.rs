//! A projection kept in one database from another's change feed: the
//! effects the host derives and the progress through the feed commit
//! together or not at all, a batch is applied once, and a transaction
//! arriving in fragments takes effect whole, after a reopen too.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::Value;
use coordinode_embed::changes::{
    ChangeBatch, ChangeCursor, ChangeInterest, OwnedTarget, ProjectionTransaction, UnitChanges,
};
use coordinode_embed::{Database, DatabaseError};

fn run(db: &mut Database, query: &str) {
    db.execute_cypher(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"));
}

fn source(dir: &std::path::Path) -> Database {
    let mut db = Database::open(dir).expect("open source");
    run(&mut db, "CREATE NODE TYPE Person WITH (name: STRING)");
    db
}

/// Mirror each node and relationship event of `unit` as a `Seen` node keyed
/// by its target: a put or patch merges it, a removal deletes it.
fn mirror(tx: &ProjectionTransaction<'_>, unit: &UnitChanges) -> Result<(), DatabaseError> {
    for event in &unit.events {
        let key = match &event.target {
            OwnedTarget::Node(key) => format!("{key:02x?}"),
            OwnedTarget::Relationship { source, target, .. } => format!("{source}->{target}"),
            _ => continue,
        };
        let params = HashMap::from([("key".to_string(), Value::String(key))]);
        let query = match event.action {
            coordinode_embed::changes::Action::Remove => "MATCH (s:Seen {key: $key}) DELETE s",
            _ => "MERGE (:Seen {key: $key})",
        };
        tx.execute(query, Some(params))?;
    }
    Ok(())
}

/// Record each event of `unit` as a `Seen` node keyed by its identity, what
/// it does aside.
fn record(tx: &ProjectionTransaction<'_>, unit: &UnitChanges) -> Result<(), DatabaseError> {
    for event in &unit.events {
        let key = format!(
            "{}:{}:{}",
            event.id.position.index, event.id.position.sub, event.id.ordinal
        );
        let params = HashMap::from([("key".to_string(), Value::String(key))]);
        tx.execute("MERGE (:Seen {key: $key})", Some(params))?;
    }
    Ok(())
}

fn seen(db: &mut Database) -> usize {
    db.execute_cypher("MATCH (s:Seen) RETURN s")
        .expect("seen")
        .len()
}

/// A copy of the next batch from `cursor`, whole units, which the test keeps
/// as its own memory to hand over more than once.
fn read(db: &Database, cursor: &ChangeCursor) -> ChangeBatch {
    let budget = QueryBudget::new(1 << 24);
    db.read_changes(cursor, 64, &budget, None)
        .expect("read")
        .batch()
        .clone()
}

/// A batch's effects and the projection's progress commit together: a batch
/// whose host step fails applies nothing and leaves the progress, the same
/// batch applied again takes effect once, and a batch applied twice is
/// refused the second time.
#[test]
fn effects_and_progress_commit_together_and_once() {
    let src_dir = tempfile::tempdir().expect("tempdir");
    let dst_dir = tempfile::tempdir().expect("tempdir");
    let mut src = source(src_dir.path());
    let mut dst = Database::open(dst_dir.path()).expect("open destination");
    let start = src
        .change_cursor(&ChangeInterest::default())
        .expect("cursor");
    let started = dst.start_projection("people", &start).expect("start");
    assert_eq!(started.applied, start);

    run(
        &mut src,
        "CREATE (:Person {name: 'a'}), (:Person {name: 'b'})",
    );
    let batch = read(&src, &start);
    // What the feed carries: the source's two creations, as two node events,
    // keyed as the mirror keys them.
    let keys: Vec<String> = batch
        .units
        .iter()
        .flat_map(|unit| &unit.events)
        .filter_map(|event| match &event.target {
            OwnedTarget::Node(key) => Some(format!("{key:02x?}")),
            _ => None,
        })
        .collect();
    assert_eq!(keys.len(), 2, "the feed's node events: {batch:?}");

    // The host fails after writing its effects: none of them lands, and the
    // failure is the host's own.
    let failed = dst.apply_changes("people", &batch, |tx, unit| {
        mirror(tx, unit)?;
        Err(DatabaseError::Other("the host stopped".into()))
    });
    match failed {
        Err(DatabaseError::Other(why)) if why == "the host stopped" => {}
        other => panic!("the failed attempt ended as {other:?}"),
    }
    assert_eq!(seen(&mut dst), 0);
    let progress = dst
        .projection_progress("people")
        .expect("read")
        .expect("kept");
    assert_eq!(progress.applied, start);

    let applied = dst.apply_changes("people", &batch, mirror).expect("apply");
    // The first read after the apply, as a host's next read would be, with
    // the ordinary statement defaults: nothing else touches the database in
    // between. Its snapshot is held so that, if it misses an effect, the node
    // records are read at exactly that snapshot.
    let options = coordinode_embed::db::StatementOptions::default();
    let (first, first_hold) = dst
        .execute_cypher_shared_held("MATCH (s:Seen) RETURN s", None, None, &options)
        .expect("the first read after the apply");
    let found = first.rows.len();
    let first_snapshot = first_hold.snapshot();
    // The node records at the first read's own snapshot, before any other
    // query, each read whole with its value: a lost effect leaves none, a
    // read that missed one leaves both. The store held no node before the
    // apply. Read only when the first read missed something.
    let records: Option<Vec<Result<usize, String>>> = (found != 2)
        .then_some(first_snapshot)
        .flatten()
        .map(|snapshot| {
            use coordinode_storage::engine::partition::Partition;
            dst.engine()
                .prefix_scan_at(Partition::Node, &[], snapshot)
                .expect("a scan of the node records")
                .map(|guard| {
                    guard
                        .into_inner()
                        .map(|(_, value)| value.len())
                        .map_err(|e| e.to_string())
                })
                .collect()
        });
    drop(first_hold);
    assert_eq!(applied.applied, batch.cursor);
    assert_eq!(applied.received, batch.cursor);
    assert!(!applied.has_staged());
    // The progress as stored, read back.
    let stored = dst
        .projection_progress("people")
        .expect("read")
        .expect("kept");
    assert_eq!(stored.applied, batch.cursor, "the stored progress");
    assert_eq!(stored.received, batch.cursor, "the stored progress");
    if found != 2 {
        // What else tells a lost effect from a read that misses it, read
        // after the records above: a match by label now, one without a label
        // (a lookup by key and a scan by label can both go through the
        // label's lookup), and each key.
        let labelled = dst
            .execute_cypher("MATCH (s:Seen) RETURN s.key AS key")
            .expect("the Seen nodes now");
        let (unlabelled, unlabelled_hold) = dst
            .execute_cypher_shared_held("MATCH (s) RETURN s", None, None, &options)
            .expect("every node, held");
        let unlabelled_at = unlabelled_hold.snapshot();
        drop(unlabelled_hold);
        let by_key: Vec<(String, usize)> = keys
            .iter()
            .map(|key| {
                let params = HashMap::from([("key".to_string(), Value::String(key.clone()))]);
                let rows = dst
                    .execute_cypher_with_params("MATCH (s:Seen {key: $key}) RETURN s", params)
                    .expect("a lookup by key");
                (key.clone(), rows.len())
            })
            .collect();
        panic!(
            "{found} Seen nodes on the first read after the apply, at snapshot \
             {first_snapshot:?}, whose node records (value bytes) are {records:?}; by label now \
             {labelled:?}; without a label at snapshot {unlabelled_at:?}: {} nodes; by key \
             {by_key:?}",
            unlabelled.rows.len(),
        );
    }

    // The same batch again: refused, nothing applied twice.
    let again = dst.apply_changes("people", &batch, mirror);
    assert!(
        matches!(again, Err(DatabaseError::ProjectionOutOfStep { .. })),
        "{again:?}"
    );
    assert_eq!(seen(&mut dst), 2);

    // Deletions follow from where it stands.
    run(&mut src, "MATCH (n:Person {name: 'a'}) DELETE n");
    let next = read(&src, &applied.received);
    dst.apply_changes("people", &next, mirror).expect("apply");
    assert_eq!(seen(&mut dst), 1);

    assert!(matches!(
        dst.apply_changes("nobody", &batch, mirror),
        Err(DatabaseError::UnknownProjection(_))
    ));
}

/// The fragments of one source transaction, read as the stream service
/// reads them: from the source's journal, within the smallest budget a read
/// from `cursor` keeps an event in, so the large transaction's events do not
/// fit one read. Each with the cursor it was read from. Read as a follower
/// of the cursor's interest, as a stream reads, each fragment the one a
/// read alone gets.
fn fragments(src: &Database, cursor: &ChangeCursor) -> Vec<(ChangeCursor, ChangeBatch)> {
    let follower = src.follow_changes(cursor).expect("follow");
    let read = |at: &ChangeCursor, bytes: u64| {
        let followed = src
            .engine()
            .read_changes(at, 1_000, &QueryBudget::new(bytes), Some(&follower))
            .map(|(batch, _charge)| batch);
        let alone = src
            .engine()
            .read_changes(at, 1_000, &QueryBudget::new(bytes), None)
            .map(|(batch, _charge)| batch);
        assert_eq!(
            followed.as_ref().ok(),
            alone.as_ref().ok(),
            "a follower's fragment is the one read alone"
        );
        followed
    };
    let budget_bytes = (1..)
        .map(|step| step * 500)
        .find(|&bytes| read(cursor, bytes).is_ok())
        .expect("a budget a read keeps an event in");
    let mut out = Vec::new();
    let mut at = cursor.clone();
    loop {
        let batch = read(&at, budget_bytes).expect("read");
        let moved = batch.cursor != at;
        let from = std::mem::replace(&mut at, batch.cursor.clone());
        if batch.units.is_empty() {
            return out;
        }
        out.push((from, batch));
        if !moved {
            return out;
        }
    }
}

/// A transaction arriving in fragments is staged as received, its progress
/// received past each fragment and applied before it, its effects nowhere;
/// the fragment completing it applies every staged fragment and itself in
/// one commit. A reopen between fragments loses none of them.
#[test]
fn a_transaction_in_fragments_takes_effect_whole() {
    let src_dir = tempfile::tempdir().expect("tempdir");
    let dst_dir = tempfile::tempdir().expect("tempdir");
    let mut src = source(src_dir.path());
    let start = linked_hub(&mut src);
    let pieces = fragments(&src, &start);
    let staged_pieces = pieces
        .iter()
        .filter(|(_, batch)| batch.units.iter().any(|u| !u.completes_unit()))
        .count();
    assert!(staged_pieces > 1, "{} staged pieces", staged_pieces);

    {
        let dst = Database::open(dst_dir.path()).expect("open destination");
        dst.start_projection("people", &start).expect("start");
    }
    let mut applied_calls = Vec::new();
    for (from, batch) in &pieces {
        // A destination opened again for every fragment.
        let mut dst = Database::open(dst_dir.path()).expect("reopen destination");
        let complete = batch.units.iter().all(UnitChanges::completes_unit);
        if complete {
            // The host fails on the last fragment, after the staged ones were
            // handed to it: they stay staged, nothing takes effect, and the
            // same batch applies whole next.
            let failed = dst.apply_changes("people", batch, |tx, unit| {
                record(tx, unit)?;
                if unit.completes_unit() {
                    return Err(DatabaseError::Other("the host stopped".into()));
                }
                Ok(())
            });
            assert!(failed.is_err());
            assert_eq!(seen(&mut dst), 0);
            let stands = dst
                .projection_progress("people")
                .expect("read")
                .expect("kept");
            assert_eq!(&stands.received, from);
            assert!(stands.has_staged());
        }
        let progress = dst
            .apply_changes("people", batch, |tx, unit| {
                applied_calls.push((unit.first, unit.through));
                record(tx, unit)
            })
            .expect("apply");
        assert_eq!(progress.received, batch.cursor);
        if complete {
            assert_eq!(progress.applied, batch.cursor);
            assert_eq!(seen(&mut dst), LINKS);
        } else {
            assert!(progress.has_staged());
            assert_eq!(seen(&mut dst), 0, "nothing takes effect before the end");
        }
    }
    // Every fragment applied once, in order, covering the transaction.
    let projected = pieces
        .iter()
        .flat_map(|(_, batch)| batch.units.iter())
        .find(|u| u.projected > 0)
        .expect("the transaction")
        .projected;
    let mut covered = 0;
    for (first, through) in &applied_calls {
        assert_eq!(*first, covered);
        covered = *through;
    }
    assert_eq!(covered, projected);
}

/// Nodes the large transaction of these tests removes.
const LINKS: usize = 300;

/// Write [`LINKS`] members of a type implying many labels, then return a
/// cursor before one transaction deleting them all, which the commit packs
/// into runs of deletes: a transaction whose few stored operations project
/// to many events, each routed by far more labels than its row stores.
fn linked_hub(src: &mut Database) -> ChangeCursor {
    let implied: Vec<String> = (1..=30).map(|i| format!("Group{i}")).collect();
    run(
        src,
        &format!(
            "CREATE NODE TYPE Member IMPLIES ({}) WITH (name: STRING)",
            implied.join(", ")
        ),
    );
    run(
        src,
        &format!("UNWIND range(1, {LINKS}) AS i CREATE (:Member {{name: 'm' + toString(i)}})"),
    );
    let start = src
        .change_cursor(&ChangeInterest::default())
        .expect("cursor");
    run(src, "MATCH (m:Member) DELETE m");
    start
}

/// `projection`'s committed progress, which a refusal must leave as it was.
fn stands(db: &Database, projection: &str) -> (ChangeCursor, ChangeCursor) {
    let progress = db
        .projection_progress(projection)
        .expect("read")
        .expect("kept");
    (progress.received, progress.applied)
}

/// A batch that does not continue where the projection stands is refused
/// before the host is called: one after a skipped batch, one read for
/// another interest from the same place, and a fragment after a skipped
/// fragment of the same transaction. Nothing is applied, staged or moved.
#[test]
fn a_batch_that_skips_or_reads_otherwise_is_refused() {
    let src_dir = tempfile::tempdir().expect("tempdir");
    let dst_dir = tempfile::tempdir().expect("tempdir");
    let mut src = source(src_dir.path());
    let mut dst = Database::open(dst_dir.path()).expect("open destination");
    let start = src
        .change_cursor(&ChangeInterest::default())
        .expect("cursor");
    dst.start_projection("people", &start).expect("start");

    run(&mut src, "CREATE (:Person {name: 'a'})");
    let first = read(&src, &start);
    run(&mut src, "CREATE (:Person {name: 'b'})");
    let second = read(&src, &first.cursor);
    let refuses = |dst: &Database, batch: &ChangeBatch| {
        let before = stands(dst, "people");
        let mut called = false;
        let refused = dst.apply_changes("people", batch, |_, _| {
            called = true;
            Ok(())
        });
        assert!(
            matches!(refused, Err(DatabaseError::ProjectionOutOfStep { .. })),
            "{refused:?}"
        );
        assert!(!called, "refused before the host is called");
        assert_eq!(stands(dst, "people"), before);
    };
    // The second batch handed over as if it followed the start.
    refuses(&dst, &second);
    // The first batch, read for another interest.
    let other = src
        .change_cursor_at(
            start.position(),
            &ChangeInterest {
                labels: Some(vec!["Person".into()]),
                edge_types: None,
                blobs: false,
            },
        )
        .expect("cursor");
    refuses(&dst, &read(&src, &other));
    assert_eq!(seen(&mut dst), 0);
}

/// A fragment after a skipped fragment of the same transaction is refused
/// before the host is called, the fragments staged so far kept as they
/// were.
#[test]
fn a_fragment_after_a_skipped_one_is_refused() {
    let src_dir = tempfile::tempdir().expect("tempdir");
    let dst_dir = tempfile::tempdir().expect("tempdir");
    let mut src = source(src_dir.path());
    let dst = Database::open(dst_dir.path()).expect("open destination");
    let start = linked_hub(&mut src);
    let pieces = fragments(&src, &start);
    assert!(pieces.len() >= 3, "{} pieces", pieces.len());
    assert!(
        !pieces[0].1.units.iter().all(UnitChanges::completes_unit),
        "the first piece stops inside the transaction"
    );
    dst.start_projection("people", &start).expect("start");
    dst.apply_changes("people", &pieces[0].1, record)
        .expect("the first fragment");
    let before = stands(&dst, "people");
    // The third piece handed over in place of the second.
    let mut called = false;
    let refused = dst.apply_changes("people", &pieces[2].1, |_, _| {
        called = true;
        Ok(())
    });
    assert!(
        matches!(refused, Err(DatabaseError::ProjectionOutOfStep { .. })),
        "{refused:?}"
    );
    assert!(!called);
    assert_eq!(stands(&dst, "people"), before);
}

/// The scope changes among `units`: each one's type label and activation.
fn scope_changes(units: &[UnitChanges]) -> Vec<(u32, u64)> {
    units
        .iter()
        .flat_map(|u| &u.events)
        .filter_map(|e| match e.target {
            OwnedTarget::Scope { label, activation } => Some((label.get(), activation)),
            _ => None,
        })
        .collect()
}

/// A projection copying the nodes in `Thing`'s scope receives an activation
/// of `Task IMPLIES (Thing)`: an unchanged `Task` row enters the scope with
/// no node event, so the host reconciles the type's nodes itself. While the
/// reconciliation fails, the published copy and the progress stay before the
/// activation; the next attempt copies the row and moves past it. Read
/// again from the saved cursor after the table is dropped and created
/// again, its old row versions collected and the source reopened, the
/// activation keeps the type label and the identity it was committed with,
/// not the table that now has the name.
#[test]
fn a_scope_change_is_reconciled_or_held_and_keeps_its_identity() {
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_storage::engine::partition::Partition;

    let src_dir = tempfile::tempdir().expect("tempdir");
    let dst_dir = tempfile::tempdir().expect("tempdir");
    let mut dst = Database::open(dst_dir.path()).expect("open destination");
    let thing = ChangeInterest {
        labels: Some(vec!["Thing".to_string()]),
        edge_types: None,
        blobs: false,
    };
    let (saved, committed) = {
        let mut src = Database::open(src_dir.path()).expect("open source");
        src.set_retention_window(std::time::Duration::from_secs(2));
        for statement in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE TABLE Task (id BIGINT PRIMARY KEY, title STRING)",
            "CREATE (:Task {id: 1, title: 't'})",
        ] {
            run(&mut src, statement);
        }
        let start = src.change_cursor(&thing).expect("cursor");
        dst.start_projection("things", &start).expect("start");
        run(&mut src, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
        let batch = read(&src, &start);
        let committed = scope_changes(&batch.units);
        assert_eq!(committed.len(), 1, "one activation: {:?}", batch.units);
        let activated_at = batch
            .units
            .iter()
            .find(|u| !scope_changes(std::slice::from_ref(u)).is_empty())
            .expect("the activation's unit")
            .commit_ts;

        // The host cannot reconcile yet: nothing is published, the progress
        // stays before the activation.
        let failed = dst.apply_changes("things", &batch, |_, unit| {
            if scope_changes(std::slice::from_ref(unit)).is_empty() {
                Ok(())
            } else {
                Err(DatabaseError::Other("the source is out of reach".into()))
            }
        });
        assert!(failed.is_err());
        let copies = |dst: &mut Database| {
            dst.execute_cypher("MATCH (c:Copy) RETURN c.title AS title")
                .expect("copies")
                .len()
        };
        assert_eq!(copies(&mut dst), 0, "nothing published");
        let held = dst
            .projection_progress("things")
            .expect("read")
            .expect("kept");
        assert_eq!(held.applied, start, "held before the activation");
        assert_eq!(held.received, start);

        // It reconciles the type's nodes: the unchanged row is copied.
        let titles: Vec<Value> = src
            .execute_cypher("MATCH (n:Thing) RETURN n.title AS title")
            .expect("the scope now")
            .into_iter()
            .map(|row| row.get("title").cloned().expect("title"))
            .collect();
        let applied = dst
            .apply_changes("things", &batch, |tx, unit| {
                if !scope_changes(std::slice::from_ref(unit)).is_empty() {
                    for title in &titles {
                        let params = HashMap::from([("title".to_string(), title.clone())]);
                        tx.execute("MERGE (:Copy {title: $title})", Some(params))?;
                    }
                }
                Ok(())
            })
            .expect("reconciled");
        assert_eq!(applied.applied, batch.cursor, "past the activation");
        assert_eq!(copies(&mut dst), 1, "the unchanged row");

        // The table goes and comes back under its name; the row versions
        // of the activation's time are collected.
        for statement in [
            "MATCH (n:Task) DELETE n",
            "DROP TABLE Task",
            "CREATE TABLE Task (id BIGINT PRIMARY KEY, title STRING)",
        ] {
            run(&mut src, statement);
        }
        let oracle = src
            .engine()
            .oracle()
            .expect("embedded engine has an oracle");
        oracle.advance_to(Timestamp::from_raw(oracle.current().as_raw() + 10_000_000));
        run(&mut src, "CREATE (:Thing {title: 'later'})");
        for part in [Partition::Node, Partition::Schema, Partition::Idx] {
            src.engine().force_compaction(part).expect("compact");
        }
        // The rows as they stood at the activation are no longer readable.
        let read = src.execute_cypher(&format!(
            "MATCH (n:Thing) RETURN n.title AS title AS OF TIMESTAMP {activated_at}"
        ));
        assert!(
            matches!(&read, Err(DatabaseError::OutsideRetention { .. })),
            "the activation's row versions are collected: {read:?}"
        );
        (start.to_bytes(), committed)
    };
    let src = Database::open(src_dir.path()).expect("reopen source");
    let saved = ChangeCursor::from_bytes(&saved).expect("cursor bytes");
    let budget = QueryBudget::new(1 << 24);
    let replayed = src
        .read_changes(&saved, 64, &budget, None)
        .expect("replay")
        .batch()
        .clone();
    let replayed = scope_changes(&replayed.units);
    assert_eq!(
        replayed.first(),
        committed.first(),
        "the activation as committed: {replayed:?}"
    );
    let task_now = src
        .change_cursor(&ChangeInterest {
            labels: Some(vec!["Task".to_string()]),
            edge_types: None,
            blobs: false,
        })
        .expect("cursor");
    let task_now = task_now.interest().labels().expect("labels")[0];
    assert_ne!(
        task_now.get(),
        committed[0].0,
        "the table declared again is another label"
    );
}
