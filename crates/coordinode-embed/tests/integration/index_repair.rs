//! B-tree indexes whose entries disagree with the records they index.
//!
//! An entry is derived from a record; when the two disagree (an entry naming
//! the wrong node, an entry with no record behind it, a record with no
//! entry), the record is the truth. Reads answer from the records rather
//! than return what the entry claims, a value is never reported held by a
//! node that does not hold it, and never accepted as free on the word of an
//! entry that is known wrong.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::index::encoding::{encode_entry_key, encode_tuple, encode_unique_claim_key};
use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
use coordinode_embed::Database;
use coordinode_embed::db::{CypherResult, DatabaseError};
use coordinode_modality::index::{IndexStore, LocalIndexStore};
use coordinode_query::executor::Row;
use coordinode_query::index::{CheckOutcome, CheckStatus, IndexSelector, Integrity};
use coordinode_storage::engine::partition::Partition;

use super::helpers::index_named;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

/// The id of the one `:U` node whose email is `email`, read without any
/// index: a scan of the label.
fn id_of(db: &mut Database, email: &str) -> i64 {
    let rows = db.execute_cypher(&scan_for(email)).expect("scan");
    one_id(&rows, email)
}

/// [`id_of`] in a view holding the commit at `after_ts`.
fn id_of_after(db: &mut Database, email: &str, after_ts: u64) -> i64 {
    one_id(&read_after(db, &scan_for(email), after_ts), email)
}

/// A read of the ids holding `email` that no index answers.
fn scan_for(email: &str) -> String {
    format!("MATCH (u:U) WHERE u.email + '' = '{email}' RETURN id(u) AS id")
}

/// The id in the one row of `rows`, the nodes holding `email`.
fn one_id(rows: &[Row], email: &str) -> i64 {
    assert_eq!(rows.len(), 1, "one node holds {email}");
    match rows[0].get("id") {
        Some(Value::Int(id)) => *id,
        other => panic!("expected an id, got {other:?}"),
    }
}

/// Run the write `statement`; the timestamp it committed at.
fn commit(db: &mut Database, statement: &str) -> u64 {
    let written = db
        .execute_cypher_full(statement, None, None, None, None)
        .expect(statement);
    written.write_stats.commit_ts.expect("the write committed")
}

/// Read `query` in a view holding the commit at `after_ts`. A read that
/// names no bound may answer from below a commit still landing beside it, as
/// the one recording a disagreement found by an earlier lookup is, and so
/// from before a write stamped after that one.
fn read_after(db: &mut Database, query: &str, after_ts: u64) -> Vec<Row> {
    run_after(db, query, after_ts).expect(query).rows
}

/// Run `query`, a read or a write, in a view holding the commit at
/// `after_ts`: what a write matches is read as any read is.
fn run_after(db: &mut Database, query: &str, after_ts: u64) -> Result<CypherResult, DatabaseError> {
    let bounded = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(after_ts),
        ..ReadConcern::default()
    };
    db.execute_cypher_full(query, None, None, Some(bounded), None)
}

/// The ids of the `:U` nodes the indexed equality on `email` finds.
fn found(db: &mut Database, email: &str) -> Vec<i64> {
    ids(&db.execute_cypher(&lookup_of(email)).expect("lookup"))
}

/// [`found`] in a view holding the commit at `after_ts`.
fn found_after(db: &mut Database, email: &str, after_ts: u64) -> Vec<i64> {
    ids(&read_after(db, &lookup_of(email), after_ts))
}

/// The indexed equality on `email`.
fn lookup_of(email: &str) -> String {
    format!("MATCH (u:U {{email: '{email}'}}) RETURN id(u) AS id")
}

/// The ids in `rows`, sorted.
fn ids(rows: &[Row]) -> Vec<i64> {
    let mut ids: Vec<i64> = rows
        .iter()
        .map(|row| match row.get("id") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected an id, got {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// Replace every entry of `email` in the index `name` with one owned by
/// `holder`, as a defect that wrote the wrong node would have left it.
fn misattribute(db: &Database, name: &str, email: &str, holder: i64) {
    let index = index_named(db.engine(), name).expect("index");
    let tuple = encode_tuple(&[Value::String(email.into())]).expect("tuple");
    drop_entries(db, index.generation, &tuple);
    let holder = u64::try_from(holder).expect("id");
    db.engine()
        .put(
            Partition::Idx,
            &encode_entry_key(index.generation, &tuple, holder),
            b"",
        )
        .expect("write the wrong owner's entry");
}

/// Remove every entry holding `tuple` in `generation`, whoever owns it.
fn drop_entries(
    db: &Database,
    generation: coordinode_core::index::identity::GenerationId,
    tuple: &[u8],
) {
    use coordinode_core::index::encoding::entry_value_prefix;
    let keys: Vec<Vec<u8>> = db
        .engine()
        .prefix_scan(Partition::Idx, &entry_value_prefix(generation, tuple))
        .expect("scan")
        .map(|guard| guard.into_inner().expect("entry").0.to_vec())
        .collect();
    for key in keys {
        db.engine()
            .delete(Partition::Idx, &key)
            .expect("drop the entry");
    }
}

/// A unique entry names node B while node A is the one holding the value: a
/// lookup by the value finds A, the node that holds it, and not nothing.
#[test]
fn a_lookup_through_a_misattributed_unique_entry_finds_the_real_holder() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    assert_eq!(found(&mut db, "a@x"), vec![owner]);
}

/// A unique value held by A, whose entry names B: inserting it again is a
/// duplicate of A, the real holder, not of B.
#[test]
fn a_duplicate_of_a_misattributed_value_names_the_real_holder() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    let err = db
        .execute_cypher("CREATE (:U {email: 'a@x'})")
        .expect_err("a@x is held");
    let message = err.to_string();
    let owner_element =
        coordinode_core::graph::node::NodeId::from_raw(owner as u64).to_element_id();
    assert!(
        message.contains(&owner_element),
        "the duplicate names the holder {owner_element}: {message}"
    );
    assert_eq!(found(&mut db, "a@x"), vec![owner], "nothing was inserted");
}

/// A unique entry left naming B after the value's real holder moved to
/// another value: nobody holds the value, so it can be taken, and the new
/// holder is what a lookup finds.
#[test]
fn a_value_whose_entry_names_a_node_that_never_held_it_can_be_taken() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);
    db.execute_cypher("MATCH (u:U) WHERE u.email + '' = 'a@x' SET u.email = 'moved@x'")
        .expect("move a@x away");

    // a@x is free.
    let taken = commit(&mut db, "CREATE (:U {email: 'a@x'})");
    let taker = id_of_after(&mut db, "a@x", taken);
    assert_eq!(found_after(&mut db, "a@x", taken), vec![taker]);
}

/// A MERGE on a misattributed value matches the node that holds it, as the
/// stuck enrollment needed: no false miss, no false duplicate.
#[test]
fn a_merge_on_a_misattributed_value_matches_the_real_holder() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x', n: 1})")
        .expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    let merged = commit(&mut db, "MERGE (u:U {email: 'a@x'}) SET u.n = 2");
    let rows = read_after(
        &mut db,
        "MATCH (u:U) WHERE u.email + '' = 'a@x' RETURN id(u) AS id, u.n AS n",
        merged,
    );
    assert_eq!(rows.len(), 1, "the merge created no second holder");
    assert_eq!(rows[0].get("id"), Some(&Value::Int(owner)));
    assert_eq!(rows[0].get("n"), Some(&Value::Int(2)));
}

// ── Checks ──────────────────────────────────────────────────────────────

/// How long a test waits for a check or a rebuild.
const WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// Check the index `name` and wait for the outcome. A check that writers kept
/// from settling ends in a rebuild into a new generation; the next check
/// waits for that build to be ready, as only a ready index is checked.
fn check(db: &Database, name: &str) -> (CheckStatus, CheckOutcome) {
    let deadline = std::time::Instant::now() + WAIT;
    while index_named(db.engine(), name).expect("index").state
        != coordinode_query::index::IndexState::Ready
    {
        assert!(
            std::time::Instant::now() < deadline,
            "index {name} never became ready"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let operation = db
        .check_index(&IndexSelector::Name(name.into()))
        .expect("start the check");
    let (status, outcome) = db
        .index_check(operation, WAIT)
        .expect("read the check")
        .expect("the check exists");
    (status, outcome.expect("the check ended"))
}

/// Wait until the catalog holds the report of a lookup through the index
/// `name`. A lookup marks the generation at once in this process; the
/// background reporter records it in the catalog, suspect, and admits a
/// check, which may already have verified the generation again by the time
/// this returns. A check started before the report is recorded meets it
/// midway and passes again, ending with the generation suspect and another
/// check pending.
fn wait_report_recorded(db: &Database, name: &str) {
    let generation = index_named(db.engine(), name).expect("index").generation;
    let deadline = std::time::Instant::now() + WAIT;
    while LocalIndexStore::new(db.engine())
        .load_integrity(generation)
        .expect("read integrity")
        .is_none()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the report was not recorded"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// The ids of the `:U` nodes the indexed equality `property = value` finds.
fn found_by(db: &mut Database, property: &str, value: &str) -> Vec<i64> {
    let mut ids: Vec<i64> = db
        .execute_cypher(&format!(
            "MATCH (u:U {{{property}: '{value}'}}) RETURN id(u) AS id"
        ))
        .expect("lookup")
        .iter()
        .map(|row| match row.get("id") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected an id, got {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// The id of the one `:U` node whose `property` is `value`, by a scan.
fn scan_id(db: &mut Database, property: &str, value: &str) -> i64 {
    let rows = db
        .execute_cypher(&format!(
            "MATCH (u:U) WHERE u.{property} + '' = '{value}' RETURN id(u) AS id"
        ))
        .expect("scan");
    assert_eq!(rows.len(), 1, "one node holds {value}");
    match rows[0].get("id") {
        Some(Value::Int(id)) => *id,
        other => panic!("expected an id, got {other:?}"),
    }
}

/// The key of the entry of node `node` under `value` in the non-unique
/// index `name`.
fn entry_key(db: &Database, name: &str, value: &str, node: i64) -> Vec<u8> {
    let index = index_named(db.engine(), name).expect("index");
    let tuple = encode_tuple(&[Value::String(value.into())]).expect("tuple");
    encode_entry_key(index.generation, &tuple, u64::try_from(node).expect("id"))
}

/// The owners of the entries of `value` in the index `name`, in id order.
fn holders(db: &Database, name: &str, value: &str) -> Vec<u64> {
    entry_holders(db.engine(), name, value)
}

/// [`holders`] read from the storage alone.
fn entry_holders(
    engine: &coordinode_storage::engine::core::StorageEngine,
    name: &str,
    value: &str,
) -> Vec<u64> {
    use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};
    let index = index_named(engine, name).expect("index");
    let tuple = encode_tuple(&[Value::String(value.into())]).expect("tuple");
    engine
        .prefix_scan(
            Partition::Idx,
            &entry_value_prefix(index.generation, &tuple),
        )
        .expect("scan")
        .filter_map(|guard| {
            let (key, _) = guard.into_inner().expect("entry");
            decode_entry(index.generation, &key).map(|(node, _)| node)
        })
        .collect()
}

/// A record whose entry is missing gives no sign on any read: the lookup
/// just does not find it. A check finds it from the record side, restores
/// the entry, and verifies the index.
#[test]
fn a_check_restores_an_entry_whose_absence_no_read_shows() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    db.execute_cypher("CREATE (:U {name: 'b', city: 'oslo'})")
        .expect("b");
    let a = scan_id(&mut db, "name", "a");
    let b = scan_id(&mut db, "name", "b");
    db.engine()
        .delete(Partition::Idx, &entry_key(&db, "u_city", "oslo", b))
        .expect("lose b's entry");

    let (status, outcome) = check(&db, "u_city");
    assert_eq!(
        outcome,
        CheckOutcome::Verified {
            checked: status.record.check.as_ref().expect("check").checked,
            repaired: 1,
        }
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    assert_eq!(found_by(&mut db, "city", "oslo"), vec![a, b]);
}

/// An entry no record holds is found from the entry side and removed, and
/// a lookup that met it meanwhile answered from the records.
#[test]
fn a_check_removes_an_entry_that_no_record_holds() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    db.execute_cypher("CREATE (:U {name: 'c', city: 'rome'})")
        .expect("c");
    let a = scan_id(&mut db, "name", "a");
    let c = scan_id(&mut db, "name", "c");
    let stray = entry_key(&db, "u_city", "oslo", c);
    db.engine()
        .put(Partition::Idx, &stray, &[])
        .expect("an entry c does not hold");

    assert_eq!(found_by(&mut db, "city", "oslo"), vec![a]);
    wait_report_recorded(&db, "u_city");
    let (status, outcome) = check(&db, "u_city");
    assert!(
        matches!(outcome, CheckOutcome::Verified { .. }),
        "verified: {outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    assert!(
        db.engine()
            .get(Partition::Idx, &stray)
            .expect("read")
            .is_none(),
        "the stray entry is gone"
    );
}

/// A unique value held by the wrong node's entry gets the real holder's
/// entry back and loses the wrong one, and the generation is verified again.
#[test]
fn a_check_rewrites_a_misattributed_unique_entry() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    let (status, outcome) = check(&db, "u_email");
    assert!(
        matches!(outcome, CheckOutcome::Verified { .. }),
        "verified: {outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    assert_eq!(
        holders(&db, "u_email", "a@x"),
        [u64::try_from(owner).expect("id")]
    );
    assert_eq!(found(&mut db, "a@x"), vec![owner]);
}

/// Two stored records holding one unique value cannot be represented by
/// any entry: the check reports them, changes neither record, and the
/// generation stays suspect, across a reopen too, so every lookup keeps
/// answering from the records.
#[test]
fn records_breaking_a_unique_index_are_reported_and_left_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (a, b, c);
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
            .expect("index");
        db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
        db.execute_cypher("CREATE (:U {email: 'b@x'})").expect("b");
        db.execute_cypher("CREATE (:U {email: 'c@x'})").expect("c");
        a = id_of(&mut db, "a@x");
        b = id_of(&mut db, "b@x");
        c = id_of(&mut db, "c@x");
        // b's record changed to a@x behind the index's back: written by the
        // node store alone, in a direct-mode transaction whose writes land
        // as they are staged, so no index maintenance runs.
        {
            use coordinode_modality::{LocalNodeStore, NodeStore as _};
            let node = NodeId::from_raw(u64::try_from(b).expect("id"));
            let mut txn = coordinode_storage::engine::transaction::Transaction::new(
                db.engine(),
                None,
                coordinode_core::txn::timestamp::Timestamp::ZERO,
                None,
            );
            let mut record = LocalNodeStore
                .get(&txn, 1, node)
                .expect("read b")
                .expect("b exists");
            let email = db
                .interner()
                .expect("field dictionary")
                .lookup("email")
                .expect("email field");
            record.set(email, Value::String("a@x".into()));
            LocalNodeStore
                .put(&mut txn, 1, node, &record)
                .expect("write b");
        }

        let (status, outcome) = check(&db, "u_email");
        assert!(
            matches!(&outcome, CheckOutcome::SourceConflicts { conflicts } if !conflicts.is_empty()),
            "a source conflict: {outcome:?}"
        );
        assert_eq!(status.record.integrity, Integrity::Suspect);
        assert_eq!(found(&mut db, "a@x"), vec![a, b], "both records answer");
    }
    let mut db = Database::open(dir.path()).expect("reopen db");
    let checks = db.index_checks().expect("checks");
    assert!(
        checks
            .iter()
            .any(|s| s.record.integrity == Integrity::Suspect),
        "the suspicion survives the reopen"
    );
    // c's entry lost after the reopen: no read could tell, yet the suspect
    // generation answers c from the records.
    let index = index_named(db.engine(), "u_email").expect("index");
    let tuple = encode_tuple(&[Value::String("c@x".into())]).expect("tuple");
    drop_entries(&db, index.generation, &tuple);
    assert_eq!(found(&mut db, "c@x"), vec![c]);
}

/// A member that found its own copy of a generation disagreeing keeps
/// answering from the records after a restart, though no report reached the
/// catalog: the mark is this member's. Read back at open, it admits the
/// check no report did, and that check, run here, repairs the copy and
/// lifts the mark from memory and storage.
#[test]
fn a_copy_found_unfit_here_stays_unfit_across_a_restart() {
    let dir = tempfile::tempdir().expect("tempdir");
    let generation;
    let c;
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
            .expect("index");
        db.execute_cypher("CREATE (:U {email: 'c@x'})").expect("c");
        c = id_of(&mut db, "c@x");
        generation = index_named(db.engine(), "u_email")
            .expect("index")
            .generation;
        let holder = [u64::try_from(c).expect("id")];
        assert_eq!(holders(&db, "u_email", "c@x"), holder, "c's entry");
        // c's entry lost and this member's copy marked, with no report made.
        let tuple = encode_tuple(&[Value::String("c@x".into())]).expect("tuple");
        drop_entries(&db, generation, &tuple);
        assert!(holders(&db, "u_email", "c@x").is_empty(), "the entry lost");
        let store = LocalIndexStore::new(db.engine());
        let copy = store.local_copy(generation).expect("c's copy is here");
        store
            .mark_unfit_here(copy)
            .expect("mark this member's copy");
    }
    {
        // What the restart finds, before anything checks it: the storage
        // alone, its journal replayed and no index layer over it.
        let engine = super::lost_tables::open_storage(dir.path());
        assert!(
            entry_holders(&engine, "u_email", "c@x").is_empty(),
            "the entry is still lost after the replay"
        );
        assert_eq!(
            index_named(&engine, "u_email").expect("index").generation,
            generation
        );
        let marked = LocalIndexStore::new(&engine)
            .list_unfit_here()
            .expect("marks");
        assert_eq!(
            marked.iter().map(|m| m.generation).collect::<Vec<_>>(),
            [generation]
        );
    }
    let mut db = Database::open(dir.path()).expect("reopen db");
    // Before or after the check repairs c's entry, c is found: from the
    // records while the mark stands, through the index once it is lifted.
    // Without the mark read back, the index would answer nothing.
    assert_eq!(found(&mut db, "c@x"), vec![c], "answered from the records");

    let (status, outcome) = db
        .index_check(generation, std::time::Duration::from_secs(30))
        .expect("read the check")
        .expect("the mark admitted a check");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    assert!(status.record.check.as_ref().is_some_and(|c| c.repaired > 0));
    assert!(
        LocalIndexStore::new(db.engine())
            .list_unfit_here()
            .expect("marks")
            .is_empty(),
        "the check run here lifted the stored mark"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    assert_eq!(
        index_named(db.engine(), "u_email")
            .expect("index")
            .generation,
        generation,
        "repaired in place, not rebuilt"
    );
    assert_eq!(
        holders(&db, "u_email", "c@x"),
        [u64::try_from(c).expect("id")],
        "the entry is back"
    );
    assert_eq!(found(&mut db, "c@x"), vec![c]);
}

/// A check interrupted half way through a pass proves nothing about what it
/// read before the restart: the executor taking it after the restart reads
/// every record and every entry again, so the pass that verifies is a whole
/// one.
#[test]
fn a_check_interrupted_mid_pass_reads_everything_again_after_a_restart() {
    use coordinode_modality::index_def::{CheckState, IndexCheck, IndexIntegrityRecord};
    let dir = tempfile::tempdir().expect("tempdir");
    let generation;
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE INDEX u_city ON :U(city)")
            .expect("index");
        db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
            .expect("a");
        let index = index_named(db.engine(), "u_city").expect("index");
        generation = index.generation;
        // An executor of the previous process held the check and had found
        // and repaired one disagreement when the process ended.
        let mut check = IndexCheck::accepted(0);
        check.state = CheckState::Running { executor: 1 };
        check.mismatches = 1;
        check.repaired = 1;
        let mut record = IndexIntegrityRecord::new(index.id, generation);
        record.check = Some(check);
        let mut txn = coordinode_storage::engine::transaction::Transaction::new(
            db.engine(),
            None,
            coordinode_core::txn::timestamp::Timestamp::ZERO,
            None,
        );
        LocalIndexStore::new(db.engine())
            .put_integrity_txn(&mut txn, &record, None)
            .expect("store the interrupted check");
    }
    let db = Database::open(dir.path()).expect("reopen db");
    let (status, outcome) = db
        .index_check(generation, std::time::Duration::from_secs(30))
        .expect("read the check")
        .expect("the check exists");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    let check = status.record.check.expect("the check");
    assert_eq!(check.passes, 1, "one whole pass after the restart verified");
    assert_eq!(
        check.checked, 2,
        "the pass read the one record and the one entry, none credited from before"
    );
}

/// A check whose pass outgrows its memory and cannot write its scratch
/// files fails with that cause; it never verifies from a part of the
/// comparison, a suspect index stays suspect, and lookups keep answering
/// from the records.
#[test]
fn a_check_that_cannot_spill_fails_and_lookups_keep_answering_from_the_records() {
    let (mut db, _dir) = open_db();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        check_memory: 256,
        ..db.index_build_config()
    });
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher(
        "UNWIND range(1, 50) AS i CREATE (:U {name: 'n' + toString(i), city: 'oslo'})",
    )
    .expect("users");
    db.execute_cypher("CREATE (:U {name: 'r', city: 'rome'})")
        .expect("r");
    // Scratch files go under the data directory; a file in the way of
    // their directory makes every spill fail.
    std::fs::write(db.engine().data_dir().join("index-check"), b"in the way").expect("block");
    // An entry naming r under oslo: the lookup that meets it reports the
    // index and answers from the records.
    let r = scan_id(&mut db, "name", "r");
    db.engine()
        .put(Partition::Idx, &entry_key(&db, "u_city", "oslo", r), &[])
        .expect("plant a stray entry");
    assert_eq!(found_by(&mut db, "city", "oslo").len(), 50);
    // The check must find it suspect for "stays suspect" to mean anything;
    // no check of it can verify it, as none can spill.
    wait_report_recorded(&db, "u_city");

    let (status, outcome) = check(&db, "u_city");
    assert!(
        matches!(&outcome, CheckOutcome::Failed(reason) if reason.contains("scratch")),
        "{outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Suspect);
    assert_eq!(
        found_by(&mut db, "city", "oslo").len(),
        50,
        "still answered from the records, without r"
    );
}

/// A pass that outgrows its memory spills sorted runs and merges them back:
/// the damage it finds and repairs is the damage an in-memory pass would,
/// a lost entry restored and a stray one removed.
#[test]
fn a_check_spilling_to_scratch_repairs_what_it_finds() {
    let (mut db, _dir) = open_db();
    // Room to read one record and to merge the runs, and not for the keys of
    // the entries of all the users.
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        check_memory: 4096,
        ..db.index_build_config()
    });
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    // Made by the first run a check spills, and by nothing else.
    let scratch = db.engine().data_dir().join("index-check");
    assert!(!scratch.exists(), "nothing to spill yet");
    db.execute_cypher(
        "UNWIND range(1, 500) AS i CREATE (:U {name: 'n' + toString(i), city: 'oslo'})",
    )
    .expect("users");
    db.execute_cypher("CREATE (:U {name: 'r', city: 'rome'})")
        .expect("r");
    let lost = scan_id(&mut db, "name", "n7");
    db.engine()
        .delete(Partition::Idx, &entry_key(&db, "u_city", "oslo", lost))
        .expect("lose n7's entry");
    let r = scan_id(&mut db, "name", "r");
    db.engine()
        .put(Partition::Idx, &entry_key(&db, "u_city", "oslo", r), &[])
        .expect("plant a stray entry");

    let (status, outcome) = check(&db, "u_city");
    assert!(
        matches!(outcome, CheckOutcome::Verified { repaired: 2, .. }),
        "{outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    assert!(scratch.is_dir(), "the pass spilled");
    // The entries themselves, which a lookup could answer without.
    let entries = holders(&db, "u_city", "oslo");
    assert_eq!(entries.len(), 500, "n7 back, r gone");
    let owns = |node: i64| entries.contains(&u64::try_from(node).expect("id"));
    assert!(owns(lost), "the lost entry is restored");
    assert!(!owns(r), "the stray entry is removed");
    let oslo = found_by(&mut db, "city", "oslo");
    assert_eq!(oslo.len(), 500);
    assert!(oslo.contains(&lost));
    assert!(!oslo.contains(&r));
}

/// Records and entries are compared at one snapshot, and writers maintain
/// the index in the commits that change the records: writes racing a check
/// are never taken for damage, so a check of an index nothing damaged
/// repairs nothing, here with its pass spilling to scratch files.
#[test]
fn a_check_racing_writers_repairs_nothing() {
    let (mut db, _dir) = open_db();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        check_memory: 4096,
        ..db.index_build_config()
    });
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher(
        "UNWIND range(1, 500) AS i CREATE (:U {name: 'n' + toString(i), city: 'c' + toString(i % 7)})",
    )
    .expect("users");
    let writing = std::sync::atomic::AtomicBool::new(true);
    let outcomes = std::thread::scope(|s| {
        let db = &db;
        let writer = s.spawn(|| {
            let mut i = 0u64;
            while writing.load(std::sync::atomic::Ordering::Relaxed) {
                for query in [
                    format!("CREATE (:U {{name: 'w{i}', city: 'c{}'}})", i % 7),
                    format!(
                        "MATCH (u:U {{name: 'n{}'}}) SET u.city = 'c{}'",
                        i % 500 + 1,
                        i % 5
                    ),
                    format!(
                        "MATCH (u:U {{name: 'w{}'}}) DETACH DELETE u",
                        i.wrapping_sub(3)
                    ),
                ] {
                    db.execute_cypher_shared(&query, None, None, None, None)
                        .expect("write");
                }
                i += 1;
            }
            i
        });
        let outcomes: Vec<_> = (0..3).map(|_| check(db, "u_city")).collect();
        writing.store(false, std::sync::atomic::Ordering::Relaxed);
        let written = writer.join().expect("writer");
        assert!(written > 0, "the writer ran during the checks");
        outcomes
    });
    for (status, outcome) in outcomes {
        assert!(
            matches!(outcome, CheckOutcome::Verified { repaired: 0, .. }),
            "{outcome:?}"
        );
        assert_eq!(status.record.integrity, Integrity::Verified);
    }
    assert!(!found_by(&mut db, "city", "c1").is_empty());
}

/// Damage wider than a check may repair entry by entry rebuilds the index
/// into a fresh generation, which answers every lookup.
#[test]
fn wide_damage_rebuilds_the_index() {
    let (mut db, _dir) = open_db();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        check_max_repairs: 1,
        ..db.index_build_config()
    });
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    let mut ids = Vec::new();
    for name in ["a", "b", "c", "d"] {
        db.execute_cypher(&format!("CREATE (:U {{name: '{name}', city: 'oslo'}})"))
            .expect("node");
        ids.push(scan_id(&mut db, "name", name));
    }
    let before = index_named(db.engine(), "u_city")
        .expect("index")
        .generation;
    for id in &ids[1..] {
        db.engine()
            .delete(Partition::Idx, &entry_key(&db, "u_city", "oslo", *id))
            .expect("lose an entry");
    }

    let (_, outcome) = check(&db, "u_city");
    let CheckOutcome::Rebuilding { generation } = outcome else {
        panic!("a rebuild: {outcome:?}");
    };
    assert_ne!(generation, before);
    db.index_build(generation, WAIT)
        .expect("wait for the build");
    ids.sort_unstable();
    assert_eq!(found_by(&mut db, "city", "oslo"), ids);
}

/// While a unique index is rebuilt, and after, every lookup answers what a
/// scan of the records answers, a value a node holds is refused to another
/// node naming the holder, and a free value is taken: exact reads and
/// admission follow the records, not the state of the build.
#[test]
fn reads_and_admission_follow_the_records_through_a_rebuild() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("UNWIND range(1, 300) AS i CREATE (:U {email: 'u' + toString(i) + '@x'})")
        .expect("users");
    let generation = db
        .reindex(
            &IndexSelector::Name("u_email".into()),
            std::time::Duration::ZERO,
        )
        .expect("start the rebuild");

    let agree = |db: &mut Database, round: &str| {
        for i in [1, 77, 150, 299] {
            let email = format!("u{i}@x");
            let holder = id_of(db, &email);
            assert_eq!(
                found(db, &email),
                vec![holder],
                "{round}: lookup of {email}"
            );
            let refused = db
                .execute_cypher(&format!("CREATE (:U {{email: '{email}'}})"))
                .expect_err("a held value is refused");
            assert!(
                refused.to_string().contains(&format!("{holder}"))
                    || refused.to_string().contains("unique"),
                "{round}: the refusal of {email}: {refused}"
            );
        }
        assert!(
            found(db, "nobody@x").is_empty(),
            "{round}: nothing holds it"
        );
    };
    agree(&mut db, "during the rebuild");
    db.execute_cypher("CREATE (:U {email: 'new1@x'})")
        .expect("a free value is taken during the rebuild");

    db.index_build(generation, WAIT)
        .expect("wait for the build");
    agree(&mut db, "after the rebuild");
    let new1 = id_of(&mut db, "new1@x");
    assert_eq!(
        found(&mut db, "new1@x"),
        vec![new1],
        "the value taken during it"
    );
    db.execute_cypher("CREATE (:U {email: 'new2@x'})")
        .expect("a free value is taken after it");
}

/// Two writers race for one value of a unique index whose entries are
/// suspect, so the value's freedom is proved from the records at each
/// commit: exactly one of them commits, whatever the order, and the other is
/// refused naming a holder or as a conflict to run again. The winner's node is
/// found by a view holding its commit; one that names no bound may be earlier.
#[test]
fn writers_racing_for_a_value_of_a_suspect_unique_index_leave_one_holder() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);
    assert_eq!(
        found(&mut db, "a@x"),
        vec![owner],
        "the index is now suspect"
    );

    for round in 0..10 {
        let email = format!("race{round}@x");
        let barrier = std::sync::Barrier::new(2);
        let outcomes: Vec<Result<_, DatabaseError>> = std::thread::scope(|scope| {
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        db.execute_cypher_shared(
                            &format!("CREATE (:U {{email: '{email}'}})"),
                            None,
                            None,
                            None,
                            None,
                        )
                        .map(|written| written.write_stats.commit_ts)
                    })
                })
                .collect();
            writers
                .into_iter()
                .map(|w| w.join().expect("writer"))
                .collect()
        });
        let committed: Vec<u64> = outcomes
            .iter()
            .filter_map(|outcome| outcome.as_ref().ok())
            .map(|commit_ts| commit_ts.expect("the write committed"))
            .collect();
        let [committed] = committed[..] else {
            panic!("round {round}: exactly one writer commits {email}: {outcomes:?}");
        };
        assert!(
            outcomes.iter().filter_map(|o| o.as_ref().err()).all(|e| {
                matches!(
                    e,
                    DatabaseError::UniqueViolation { .. }
                        | DatabaseError::TransactionConflict { .. }
                )
            }),
            "round {round}: the other is refused over the value {email}: {outcomes:?}"
        );
        // Records alone and records of the label, in views holding the commit:
        // a node missing from the second only has lost its label's posting.
        let records = ids(&read_after(
            &mut db,
            &format!("MATCH (u) WHERE u.email + '' = '{email}' RETURN id(u) AS id"),
            committed,
        ));
        let labelled = ids(&read_after(&mut db, &scan_for(&email), committed));
        assert_eq!(
            (records.len(), &labelled),
            (1, &records),
            "round {round}: the write acknowledged at {committed} holds {email}: {outcomes:?}"
        );
    }
}

/// REINDEX by name and by identity rebuilds into a fresh generation each
/// time, and lookups answer throughout.
#[test]
fn reindex_by_name_and_by_identity() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    let a = scan_id(&mut db, "name", "a");
    let first = index_named(db.engine(), "u_city").expect("index");

    let second = db
        .reindex(&IndexSelector::Name("u_city".into()), WAIT)
        .expect("reindex by name");
    assert_ne!(second, first.generation);
    let third = db
        .reindex(&IndexSelector::Id(first.id), WAIT)
        .expect("reindex by identity");
    assert_ne!(third, second);
    assert_eq!(
        index_named(db.engine(), "u_city")
            .expect("index")
            .generation,
        third
    );
    assert_eq!(found_by(&mut db, "city", "oslo"), vec![a]);

    let err = db
        .reindex(&IndexSelector::Name("no_such".into()), WAIT)
        .expect_err("no such index");
    assert!(err.to_string().contains("no_such"), "{err}");
}

/// `REINDEX` rebuilds into a fresh generation, reports the build like
/// `CREATE INDEX`, refuses a label the index is not on and an index that
/// does not exist.
#[test]
fn reindex_statement() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    let a = scan_id(&mut db, "name", "a");
    let before = index_named(db.engine(), "u_city")
        .expect("index")
        .generation;

    let rows = db.execute_cypher("REINDEX u_city ON :U").expect("reindex");
    assert_eq!(rows[0].get("state"), Some(&Value::String("READY".into())));
    let after = index_named(db.engine(), "u_city")
        .expect("index")
        .generation;
    assert_ne!(after, before);
    assert_eq!(
        rows[0].get("operation"),
        Some(&Value::Int(
            i64::try_from(after.as_raw()).expect("operation")
        ))
    );
    assert_eq!(found_by(&mut db, "city", "oslo"), vec![a]);

    let wrong_label = db
        .execute_cypher("REINDEX u_city ON :V")
        .expect_err("not on :V");
    assert!(wrong_label.to_string().contains(":U"), "{wrong_label}");
    assert!(db.execute_cypher("REINDEX no_such").is_err());
}

/// The maintenance procedures: a check started by name reaches its
/// outcome, inspection shows it verified, and REINDEX by identity reports
/// its build.
#[test]
fn maintenance_procedures() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    let a = scan_id(&mut db, "name", "a");
    db.engine()
        .delete(Partition::Idx, &entry_key(&db, "u_city", "oslo", a))
        .expect("lose a's entry");

    let started = db
        .execute_cypher("CALL db.checkIndex('u_city')")
        .expect("start a check");
    let Some(Value::Int(operation)) = started[0].get("operation").cloned() else {
        panic!("an operation: {started:?}");
    };
    let inspected = db
        .execute_cypher(&format!(
            "CALL db.indexCheck({operation}, 60000) YIELD integrity, repaired \
             RETURN integrity, repaired"
        ))
        .expect("inspect the check");
    assert_eq!(
        inspected[0].get("integrity"),
        Some(&Value::String("VERIFIED".into()))
    );
    assert_eq!(inspected[0].get("repaired"), Some(&Value::Int(1)));
    let listed = db
        .execute_cypher("CALL db.indexChecks()")
        .expect("list checks");
    assert_eq!(listed.len(), 1);
    assert_eq!(found_by(&mut db, "city", "oslo"), vec![a]);

    let id = index_named(db.engine(), "u_city").expect("index").id;
    let rebuilt = db
        .execute_cypher(&format!("CALL db.reindex({}, 60000)", id.as_raw()))
        .expect("reindex by identity");
    assert_eq!(
        rebuilt[0].get("state"),
        Some(&Value::String("PUBLISHED".into()))
    );
    let err = db
        .execute_cypher("CALL db.checkIndex('no_such')")
        .expect_err("no such index");
    assert!(err.to_string().contains("no_such"), "{err}");
}

/// A repair fixes the entries from its commit on; a snapshot older than the
/// repair still holds the damaged entries. A read at that snapshot answers
/// from the records, so it is complete for its time, while a current read
/// uses the repaired index.
#[test]
fn a_snapshot_older_than_a_repair_answers_from_the_records() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    let a = scan_id(&mut db, "name", "a");
    db.engine()
        .delete(Partition::Idx, &entry_key(&db, "u_city", "oslo", a))
        .expect("lose a's entry");
    // b commits after the damage: its snapshot still lacks a's entry.
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (:U {name: 'b', city: 'oslo'})", None)
        .expect("b");
    let at = db
        .commit_transaction(tx)
        .expect("commit")
        .commit_ts
        .as_raw();
    let b = scan_id(&mut db, "name", "b");

    let (status, outcome) = check(&db, "u_city");
    assert!(
        matches!(outcome, CheckOutcome::Verified { .. }),
        "{outcome:?}"
    );
    assert!(
        status.record.trusted_from.is_some_and(|from| from > at),
        "verified from after the damaged snapshot: {:?}",
        status.record.trusted_from
    );

    let mut expected = vec![a, b];
    expected.sort_unstable();
    let rows = db
        .execute_cypher(&format!(
            "MATCH (u:U {{city: 'oslo'}}) RETURN id(u) AS id AS OF TIMESTAMP {at}"
        ))
        .expect("read at the older snapshot");
    let mut then: Vec<i64> = rows
        .iter()
        .map(|row| match row.get("id") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected an id, got {other:?}"),
        })
        .collect();
    then.sort_unstable();
    assert_eq!(then, expected, "the older snapshot answers completely");
    assert_eq!(found_by(&mut db, "city", "oslo"), expected);
}

/// Dropping an index removes its integrity records with it.
#[test]
fn dropping_an_index_removes_its_integrity_records() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    let (_, outcome) = check(&db, "u_city");
    assert!(
        matches!(outcome, CheckOutcome::Verified { .. }),
        "{outcome:?}"
    );
    assert_eq!(db.index_checks().expect("checks").len(), 1);
    db.execute_cypher("DROP INDEX u_city").expect("drop");
    assert!(db.index_checks().expect("checks").is_empty());
}

/// A check of an index that is not a B-tree index, or of no index, is
/// refused rather than reported verified.
#[test]
fn a_check_of_a_missing_index_is_refused() {
    let (db, _dir) = open_db();
    let err = db
        .check_index(&IndexSelector::Name("no_such".into()))
        .expect_err("no such index");
    assert!(err.to_string().contains("no_such"), "{err}");
}

/// A list holding the looked-up value is a legitimate candidate the query's
/// own equality rejects, not a damaged entry: nothing is reported.
#[test]
fn a_multikey_candidate_is_not_reported() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE INDEX u_tags ON :U(tags)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', tags: ['red', 'blue']})")
        .expect("a");
    assert!(found_by(&mut db, "tags", "red").is_empty());
    std::thread::sleep(std::time::Duration::from_millis(1500));
    assert!(
        db.index_checks().expect("checks").is_empty(),
        "no disagreement was reported"
    );
}

/// `count` `:U` nodes whose padding makes each record about 2 KiB, plus the
/// node holding `a@x`, with a unique index on `email` whose entry for `a@x`
/// names another node: a lookup of `a@x` answers from the label's records.
/// Returns the real holder's id.
fn label_answered_by_its_records(db: &mut Database, count: usize) -> i64 {
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher(&format!(
        "UNWIND range(1, {count}) AS i \
         CREATE (:U {{email: 'n' + toString(i) + '@x', pad: reduce(s = '', k IN range(1, 64) \
         | s + 'abcdefghijklmnopqrstuvwxyz012345')}})"
    ))
    .expect("the label");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    let owner = id_of(db, "a@x");
    let wrong = id_of(db, "n1@x");
    misattribute(db, "u_email", "a@x", wrong);
    owner
}

/// The lookup of `a@x` under a statement memory limit of `limit` bytes.
fn found_within(
    db: &Database,
    limit: u64,
) -> Result<Vec<coordinode_query::executor::row::Row>, coordinode_embed::db::DatabaseError> {
    let options = coordinode_embed::db::StatementOptions {
        query_memory_limit: Some(limit),
        ..Default::default()
    };
    db.execute_cypher_shared_with(
        "MATCH (u:U {email: 'a@x'}) RETURN id(u) AS id",
        None,
        None,
        &options,
    )
    .map(|result| result.rows)
}

/// A lookup the index cannot answer reads the label's records within the
/// statement's memory limit: it holds the record in hand and the rows it
/// keeps, never the whole label. A limit far below the label's size answers
/// exactly what the healthy index would.
#[test]
fn a_lookup_answered_by_the_records_stays_within_its_memory_limit() {
    let (mut db, _dir) = open_db();
    // About 4 MiB of records against a 1 MiB limit.
    let owner = label_answered_by_its_records(&mut db, 2_000);
    let rows = found_within(&db, 1 << 20).expect("within the limit");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("id"), Some(&Value::Int(owner)));
}

/// Let the check a lookup through the wrong entry started finish, then make
/// the entry of 'a@x' in `u_email` name `wrong` again: the next lookup by
/// the value finds it wrong and answers from the records.
fn wrong_again(db: &Database, wrong: i64) {
    check(db, "u_email");
    misattribute(db, "u_email", "a@x", wrong);
}

/// The commit that last changed who holds `value` in the unique index
/// `name`. A repair putting the owner's entry back and the one removing the
/// wrong entry are two commits, and each moves it.
fn owner_changed_at(db: &Database, name: &str, value: &str) -> u64 {
    let index = index_named(db.engine(), name).expect("index");
    let tuple = encode_tuple(&[Value::String(value.into())]).expect("tuple");
    db.engine()
        .record_version(
            Partition::Idx,
            &encode_unique_claim_key(index.id.as_raw(), &tuple),
        )
        .expect("read the revision")
        .expect("the value was taken")
}

/// Run the write `query` through a wrong entry, in a view holding the commit
/// at `after_ts`. Its lookup starts a check
/// that repairs the entry in the background, conditioned on the holder's
/// record; a write to that node committing while the repair is in flight is
/// refused as a conflict, and is run again, as a client retries a conflict,
/// once the check has finished: in a view holding the repair, which a commit
/// of the background in flight beside it could otherwise leave out.
fn write_through_wrong_entry(
    db: &mut Database,
    wrong: i64,
    query: &str,
    after_ts: u64,
) -> CypherResult {
    wrong_again(db, wrong);
    match run_after(db, query, after_ts) {
        Ok(result) => result,
        Err(DatabaseError::TransactionConflict {
            transaction: None, ..
        }) => {
            let owner = id_of_after(db, "a@x", after_ts);
            let (_, outcome) = check(db, "u_email");
            assert!(
                matches!(outcome, CheckOutcome::Verified { .. }),
                "{query}: {outcome:?}"
            );
            assert_eq!(
                holders(db, "u_email", "a@x"),
                [u64::try_from(owner).expect("id")],
                "{query}: the entry names the node holding the value"
            );
            let repaired = owner_changed_at(db, "u_email", "a@x");
            run_after(db, query, repaired).unwrap_or_else(|e| {
                // A later commit tells that the owner was written once more
                // after the check ended; an equal one does not tell which
                // key was refused, nor why.
                let last = owner_changed_at(db, "u_email", "a@x");
                panic!("{query}: {e:?}; the value's owner changed at {repaired}, last at {last}")
            })
        }
        Err(e) => panic!("{query}: {e:?}"),
    }
}

/// A lookup the index cannot answer is answered from the records under every
/// operator a statement can run over it (a traversal, an optional match, a
/// pattern subquery, an aggregate, a shortest path, a procedure call, an
/// UPSERT, a relationship MERGE, a detaching delete), exactly as the sound
/// index would; each runs right after the entry is made wrong again, so each
/// answers from the records. The writes change the node that holds the
/// value, not the one the wrong entry named.
#[test]
fn a_lookup_answered_by_the_records_runs_under_every_accounted_operator() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})-[:R]->(:T {n: 1})")
        .expect("a");
    let stored = commit(&mut db, "CREATE (:U {email: 'z@x'})");
    let optional = "MATCH (u:U {email: 'a@x'}) OPTIONAL MATCH (u)-[:R]->(t:T) RETURN t.n AS n";
    let traverse = "MATCH (u:U {email: 'a@x'})-[:R]->(t:T) RETURN t.n AS n";
    let exists = "MATCH (u:U {email: 'a@x'}) WHERE EXISTS { MATCH (u)-[:R]->(:T) } \
                  RETURN count { MATCH (u)-[:R]->(:T) } AS n";
    let count = "MATCH (u:U {email: 'a@x'}) RETURN count(u) AS n";
    let shortest =
        "MATCH p = shortestPath((u:U {email: 'a@x'})-[:R*..3]->(t:T)) RETURN length(p) AS n";

    let procedure = "MATCH (u:U {email: 'a@x'}) CALL dbms.procedures() YIELD name \
                     RETURN count(DISTINCT u) AS n";

    let wrong = id_of_after(&mut db, "z@x", stored);
    for query in [optional, traverse, exists, count, shortest, procedure] {
        wrong_again(&db, wrong);
        let rows = read_after(&mut db, query, stored);
        assert_eq!(rows.len(), 1, "{query}");
        assert_eq!(rows[0].get("n"), Some(&Value::Int(1)), "{query}");
    }

    // An UPSERT matches through the same lookup: the node holding the value
    // is updated, the one the wrong entry named is not, nothing is created.
    let plan = db
        .explain_cypher("MERGE (u:U {email: 'a@x'}) ON MATCH SET u.seen = 1")
        .expect("explain");
    assert!(plan.contains("IndexScan"), "{plan}");
    let plan = db
        .explain_cypher(
            "UPSERT MATCH (u:U {email: 'a@x'}) ON MATCH SET u.seen = 1 \
             ON CREATE CREATE (u:U {email: 'a@x', seen: 0})",
        )
        .expect("explain");
    assert!(plan.contains("IndexScan"), "{plan}");
    let upserted = write_through_wrong_entry(
        &mut db,
        wrong,
        "UPSERT MATCH (u:U {email: 'a@x'}) ON MATCH SET u.seen = 1 \
         ON CREATE CREATE (u:U {email: 'a@x', seen: 0})",
        stored,
    );
    assert_eq!(upserted.rows.len(), 1);
    let updated = upserted.write_stats.commit_ts.expect("updated");
    let seen = read_after(
        &mut db,
        "MATCH (u:U) WHERE u.seen = 1 RETURN u.email AS e",
        updated,
    );
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].get("e"), Some(&Value::String("a@x".into())));

    // A relationship MERGE walks the source's edges within the budget: the
    // existing edge is matched, a new one is created once.
    let merge = "MATCH (u:U {email: 'a@x'}), (t:T) MERGE (u)-[:R]->(t) RETURN t.n AS n";
    for _ in 0..2 {
        let rows = write_through_wrong_entry(&mut db, wrong, merge, updated).rows;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get("n"), Some(&Value::Int(1)));
    }
    // The merge itself has to read the second target, or it has no edge to it
    // to create.
    let targeted = commit(&mut db, "CREATE (:T {n: 2})");
    let merged = write_through_wrong_entry(&mut db, wrong, merge, targeted);
    assert_eq!(merged.rows.len(), 2, "both targets are matched");
    let merged = merged.write_stats.commit_ts.expect("the new edge");
    let edges = read_after(
        &mut db,
        "MATCH (u:U {email: 'a@x'})-[:R]->(t:T) RETURN count(t) AS n",
        merged,
    );
    assert_eq!(edges[0].get("n"), Some(&Value::Int(2)));

    let delete = "MATCH (u:U {email: 'a@x'}) DETACH DELETE u";
    let deleted = write_through_wrong_entry(&mut db, wrong, delete, merged);
    let deleted = deleted.write_stats.commit_ts.expect("deleted");
    assert_eq!(
        found_after(&mut db, "a@x", deleted),
        Vec::<i64>::new(),
        "the holder is gone"
    );
    assert_eq!(
        id_of_after(&mut db, "z@x", deleted),
        wrong,
        "the wrongly named node stays"
    );
}

/// A detaching delete right after relationship MERGEs on the same node
/// commits: the statements before it hold nothing it writes.
#[test]
fn a_detaching_delete_after_relationship_merges_commits() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})-[:R]->(:T {n: 1})")
        .expect("a");
    let merge = "MATCH (u:U {email: 'a@x'}), (t:T) MERGE (u)-[:R]->(t) RETURN t.n AS n";
    db.execute_cypher(merge).expect("merge");
    db.execute_cypher("CREATE (:T {n: 2})")
        .expect("second target");
    db.execute_cypher(merge)
        .expect("merge creates the missing edge");
    db.execute_cypher("MATCH (u:U {email: 'a@x'}) DETACH DELETE u")
        .expect("detaching delete");
    assert_eq!(found(&mut db, "a@x"), Vec::<i64>::new());
}

/// Records and catalog rows last written before the retention horizon are
/// the present state: a check of the index and a rebuild read them, and
/// succeed, after compaction has settled them below the horizon. A store
/// opened long after its last write is in this state at once.
#[test]
fn a_check_and_a_rebuild_read_records_older_than_the_horizon() {
    use coordinode_storage::engine::partition::Partition;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    // The horizon passes every record: a short window, time beyond it, one
    // later write to move the clock, and a compaction of every partition
    // that records its retention floor.
    db.set_retention_window(std::time::Duration::from_millis(200));
    std::thread::sleep(std::time::Duration::from_millis(500));
    db.execute_cypher("CREATE (:Other {n: 1})")
        .expect("later write");
    db.engine().advance_gc_watermark();
    for part in Partition::all() {
        db.engine().force_compaction(*part).expect("compact");
    }

    let operation = db
        .check_index(&IndexSelector::Name("u_email".into()))
        .expect("check admitted");
    let (_, outcome) = db
        .index_check(operation, std::time::Duration::from_secs(30))
        .expect("check readable")
        .expect("check known");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1.., .. })),
        "{outcome:?}"
    );
    assert_eq!(found(&mut db, "a@x"), vec![owner]);

    db.reindex(
        &IndexSelector::Name("u_email".into()),
        std::time::Duration::from_secs(30),
    )
    .expect("rebuilt");
    assert_eq!(found(&mut db, "a@x"), vec![owner]);
    assert_eq!(found(&mut db, "z@x"), vec![wrong]);
}

/// A lookup driven per outer row (UNWIND, then MATCH by the unwound value)
/// through an index whose entry is wrong answers every row from the
/// records, within the statement's budget: the right holder for the damaged
/// value, the indexed holder for the rest.
#[test]
fn a_correlated_lookup_answered_by_the_records_finds_every_holder() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    for email in ["a@x", "b@x", "z@x"] {
        db.execute_cypher(&format!("CREATE (:U {{email: '{email}'}})"))
            .expect("node");
    }
    let a = id_of(&mut db, "a@x");
    let b = id_of(&mut db, "b@x");
    let z = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", z);

    let mut rows: Vec<(String, i64)> = db
        .execute_cypher(
            "UNWIND ['a@x', 'b@x', 'q@x'] AS e MATCH (u:U {email: e}) RETURN e, id(u) AS id",
        )
        .expect("correlated lookup")
        .iter()
        .map(|row| match (row.get("e"), row.get("id")) {
            (Some(Value::String(e)), Some(Value::Int(id))) => (e.clone(), *id),
            other => panic!("unexpected row {other:?}"),
        })
        .collect();
    rows.sort();
    assert_eq!(rows, vec![("a@x".into(), a), ("b@x".into(), b)]);
}

/// A correlated join whose left rows share keys, through an index with a
/// wrong entry: the first statement meets the entry inside its batch of
/// keys, the next finds the index unable to answer for the whole batch.
/// Both answer every left row from the records, the same rows each time.
#[test]
fn a_correlated_join_through_a_damaged_index_answers_every_shared_key() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    for email in ["a@x", "b@x", "z@x"] {
        db.execute_cypher(&format!("CREATE (:U {{email: '{email}'}})"))
            .expect("node");
    }
    db.execute_cypher("UNWIND ['a@x', 'b@x', 'a@x', 'q@x', 'b@x', 'a@x'] AS e CREATE (:S {e: e})")
        .expect("left rows");
    let a = id_of(&mut db, "a@x");
    let b = id_of(&mut db, "b@x");
    let z = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", z);

    let query = "MATCH (s:S) MATCH (u:U) WHERE u.email = s.e RETURN s.e AS e, id(u) AS id";
    let plan = db.explain_cypher(query).expect("plan");
    assert!(
        plan.contains("IndexScan"),
        "the join reads the index: {plan}"
    );
    let want: Vec<(String, i64)> = vec![
        ("a@x".into(), a),
        ("a@x".into(), a),
        ("a@x".into(), a),
        ("b@x".into(), b),
        ("b@x".into(), b),
    ];
    for statement in ["meets the entry", "index unable to answer"] {
        let mut rows: Vec<(String, i64)> = db
            .execute_cypher(query)
            .expect("correlated join")
            .iter()
            .map(|row| match (row.get("e"), row.get("id")) {
                (Some(Value::String(e)), Some(Value::Int(id))) => (e.clone(), *id),
                other => panic!("unexpected row {other:?}"),
            })
            .collect();
        rows.sort();
        assert_eq!(rows, want, "{statement}");
    }
}

/// Inside an interactive transaction, a lookup answered from the records
/// sees the transaction's own writes exactly as the sound index would: a
/// value written by the transaction is found, a value it removed is not,
/// with the damaged entry in the store.
#[test]
fn a_lookup_answered_by_the_records_sees_the_transactions_own_writes() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let z = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", z);

    let txid = db.begin_transaction().expect("begin");
    for i in 0..200 {
        db.execute_in_transaction(txid, &format!("CREATE (:U {{email: 'own{i}@x'}})"), None)
            .expect("own write");
    }
    db.execute_in_transaction(
        txid,
        "MATCH (u:U {email: 'a@x'}) SET u.email = 'moved@x'",
        None,
    )
    .expect("own change");
    let found = |query: &str| {
        db.execute_in_transaction(txid, query, None)
            .expect("lookup")
            .len()
    };
    assert_eq!(found("MATCH (u:U {email: 'own150@x'}) RETURN u"), 1);
    assert_eq!(found("MATCH (u:U {email: 'moved@x'}) RETURN u"), 1);
    assert_eq!(found("MATCH (u:U {email: 'a@x'}) RETURN u"), 0);
    db.rollback_transaction(txid).expect("rollback");
}

/// A lookup the index cannot answer reads the label's records through a
/// shard that is mostly other labels' records, within a limit far below
/// the shard's size: records of other labels are passed over and never
/// held.
#[test]
fn a_lookup_answered_by_the_records_passes_over_other_labels_within_the_limit() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "UNWIND range(1, 3000) AS i CREATE (:Other {i: i, pad: reduce(s = '', k IN range(1, 32) \
         | s + 'abcdefghijklmnopqrstuvwxyz012345')})",
    )
    .expect("other labels");
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    misattribute(&db, "u_email", "a@x", wrong);

    // About 3 MiB of other labels' records against a 512 KiB limit.
    let rows = found_within(&db, 512 << 10).expect("within the limit");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("id"), Some(&Value::Int(owner)));
}

/// Damage found after the statement has spent most of its budget gives no
/// fresh allowance: the answer from the records spends from what is left.
/// The same statement holding a large value fits its limit while the index
/// is sound, and is refused for memory once the lookup has to read records
/// it cannot hold beside that value.
#[test]
fn damage_found_after_spent_work_answers_from_what_is_left() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::{DatabaseError, StatementOptions};
    let (mut db, _dir) = open_db();
    // The held value is kept three times (the parameter put into the plan,
    // its row and the row joined to the node), which fits; the two there are
    // before the lookup, beside one record of about 64 KiB, do not.
    let limit: u64 = 150 << 10;
    let options = StatementOptions {
        query_memory_limit: Some(limit),
        ..Default::default()
    };
    let held = Value::String("x".repeat(45 << 10));
    let run = |db: &Database| {
        db.execute_cypher_shared_with(
            "WITH $held AS held MATCH (u:U {email: 'a@x'}) RETURN id(u) AS id, size(held) AS n",
            Some([("held".to_string(), held.clone())].into_iter().collect()),
            None,
            &options,
        )
        .map(|result| result.rows)
    };

    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher(
        "UNWIND range(1, 4) AS i \
         CREATE (:U {email: 'n' + toString(i) + '@x', pad: reduce(s = '', k IN range(1, 2048) \
         | s + 'abcdefghijklmnopqrstuvwxyz012345')})",
    )
    .expect("large records");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    let owner = id_of(&mut db, "a@x");
    let sound = run(&db).expect("the sound index fits beside the held value");
    assert_eq!(sound[0].get("id"), Some(&Value::Int(owner)));

    let wrong = id_of(&mut db, "n1@x");
    misattribute(&db, "u_email", "a@x", wrong);
    let refused = run(&db);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { limit: l, .. })) if l == limit
        ),
        "{refused:?}"
    );
}

/// A sparse index holds no entry for a node without the property; a lookup
/// through a wrong entry of it answers from the records within a small
/// limit, the nodes without the property passed over as they are by the
/// sound index.
#[test]
fn a_sparse_lookup_through_a_wrong_entry_answers_from_the_records() {
    use coordinode_embed::db::StatementOptions;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE SPARSE INDEX u_city ON :U(city)")
        .expect("index");
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo'})")
        .expect("a");
    db.execute_cypher("CREATE (:U {name: 'c', city: 'rome'})")
        .expect("c");
    db.execute_cypher(
        "UNWIND range(1, 500) AS i CREATE (:U {name: 'n' + toString(i), \
         pad: reduce(s = '', k IN range(1, 64) | s + 'abcdefghijklmnopqrstuvwxyz012345')})",
    )
    .expect("nodes without the property");
    let a = scan_id(&mut db, "name", "a");
    let c = scan_id(&mut db, "name", "c");
    db.engine()
        .put(Partition::Idx, &entry_key(&db, "u_city", "oslo", c), &[])
        .expect("an entry naming a node that does not hold the value");

    let options = StatementOptions {
        query_memory_limit: Some(256 << 10),
        ..Default::default()
    };
    let rows = db
        .execute_cypher_shared_with(
            "MATCH (u:U {city: 'oslo'}) RETURN id(u) AS id",
            None,
            None,
            &options,
        )
        .expect("within the limit")
        .rows;
    let ids: Vec<&Value> = rows.iter().filter_map(|row| row.get("id")).collect();
    assert_eq!(ids, vec![&Value::Int(a)]);
}

/// A node with a deep history (hundreds of versions, far more than the
/// statement's limit in all) is answered from the records within that
/// limit, at the present and as of a timestamp inside the history: only the
/// version the read sees is held.
#[test]
fn a_deep_history_is_answered_from_the_records_within_the_limit() {
    let (mut db, _dir) = open_db();
    let owner = label_answered_by_its_records(&mut db, 8);
    let mut middle = 0;
    for i in 0..300 {
        let tx = db.begin_transaction().expect("begin");
        db.execute_in_transaction(
            tx,
            &format!(
                "MATCH (u:U) WHERE id(u) = {owner} SET u.v = {i}, u.pad = reduce(s = '', k IN \
                 range(1, 64) | s + 'abcdefghijklmnopqrstuvwxyz01234{}')",
                i % 10
            ),
            None,
        )
        .expect("a version");
        let at = db
            .commit_transaction(tx)
            .expect("commit")
            .commit_ts
            .as_raw();
        if i == 150 {
            middle = at;
        }
    }
    // The entry still names another node: the lookup answers from the
    // records, about 600 KiB of the holder's history against 256 KiB.
    let options = coordinode_embed::db::StatementOptions {
        query_memory_limit: Some(256 << 10),
        ..Default::default()
    };
    for (query, v) in [
        (
            "MATCH (u:U {email: 'a@x'}) RETURN id(u) AS id, u.v AS v".to_string(),
            299,
        ),
        (
            format!(
                "MATCH (u:U {{email: 'a@x'}}) RETURN id(u) AS id, u.v AS v AS OF TIMESTAMP {middle}"
            ),
            150,
        ),
    ] {
        let rows = db
            .execute_cypher_shared_with(&query, None, None, &options)
            .unwrap_or_else(|e| panic!("{query}: {e:?}"))
            .rows;
        assert_eq!(rows.len(), 1, "{query}");
        assert_eq!(rows[0].get("id"), Some(&Value::Int(owner)), "{query}");
        assert_eq!(rows[0].get("v"), Some(&Value::Int(v)), "{query}");
    }
}

/// A deadline reached while the lookup reads the label's records stops it
/// with the deadline refusal, never with the holders read so far; without
/// the deadline the same lookup answers the holder.
#[test]
fn a_deadline_reached_while_reading_the_records_stops_the_lookup() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::{DatabaseError, StatementOptions};
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("UNWIND range(1, 20000) AS i CREATE (:U {email: 'n' + toString(i) + '@x'})")
        .expect("the label");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "n1@x");
    let query = "MATCH (u:U {email: 'a@x'}) RETURN id(u) AS id";

    misattribute(&db, "u_email", "a@x", wrong);
    let stopped = db.execute_cypher_shared_with(
        query,
        None,
        None,
        &StatementOptions {
            deadline: Some(std::time::Instant::now() + std::time::Duration::from_millis(5)),
            ..Default::default()
        },
    );
    assert!(
        matches!(stopped, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "{:?}",
        stopped.map(|r| r.rows)
    );

    wrong_again(&db, wrong);
    let rows = db
        .execute_cypher_shared_with(query, None, None, &StatementOptions::default())
        .expect("no deadline")
        .rows;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("id"), Some(&Value::Int(owner)));
}

/// A limit smaller than one record of the label stops the lookup with the
/// memory refusal, rather than answering with what it read before it or
/// with nothing.
#[test]
fn a_lookup_answered_by_the_records_past_its_memory_limit_is_refused() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::DatabaseError;
    let (mut db, _dir) = open_db();
    label_answered_by_its_records(&mut db, 16);
    let refused = found_within(&db, 1024);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory {
                limit: 1024,
                ..
            }))
        ),
        "{refused:?}"
    );
}

/// The entries the index `name` holds, as `(encoded value, node)` pairs.
fn stored_entries(db: &Database, name: &str) -> std::collections::BTreeSet<(Vec<u8>, i64)> {
    let index = index_named(db.engine(), name).expect("index");
    let mut txn = coordinode_storage::engine::transaction::Transaction::new(
        db.engine(),
        None,
        coordinode_core::txn::timestamp::Timestamp::ZERO,
        None,
    );
    let page = LocalIndexStore::new(db.engine())
        .entries_page(&mut txn, &index, None, 1 << 16)
        .expect("read the entries");
    assert!(page.exhausted, "a test index fits one page");
    page.entries
        .iter()
        .map(|entry| {
            let node = entry.owner.expect("an entry names its node").node_id;
            (entry.tuple.clone(), i64::try_from(node).expect("id"))
        })
        .collect()
}

/// A `:U` node as stored: `(id, city, active, zip)`.
type StoredUser = (i64, String, bool, Option<String>);

/// The `:U` nodes as stored, read by a label scan.
fn stored_users(db: &mut Database) -> Vec<StoredUser> {
    db.execute_cypher(
        "MATCH (u:U) RETURN id(u) AS id, u.city AS city, u.active AS active, u.zip AS zip",
    )
    .expect("scan")
    .iter()
    .map(|row| {
        let text = |key: &str| match row.get(key) {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        };
        (
            match row.get("id") {
                Some(Value::Int(id)) => *id,
                other => panic!("expected an id, got {other:?}"),
            },
            text("city").expect("every user has a city"),
            matches!(row.get("active"), Some(Value::Bool(true))),
            text("zip"),
        )
    })
    .collect()
}

/// A check reads each index by its own rules: a partial index holds no
/// entry for a node its predicate rejects, a sparse one none for a node
/// without the property, and a DERIVED index the same entries a RESOLVED one
/// would. Entries missing and entries those rules forbid are repaired in each,
/// and afterwards every index holds exactly what the records give it by
/// those rules, computed here from the records alone.
#[test]
fn a_check_repairs_partial_sparse_and_derived_indexes_by_their_rules() {
    let (mut db, _dir) = open_db();
    for ddl in [
        "CREATE INDEX u_active_city ON :U(city) WHERE n.active = true",
        "CREATE SPARSE INDEX u_zip ON :U(zip)",
        "CREATE INDEX u_city ON :U(city) OPTIONS { maintenance: 'derived' }",
    ] {
        db.execute_cypher(ddl).expect("index");
    }
    db.execute_cypher("CREATE (:U {name: 'a', city: 'oslo', active: true, zip: 'z1'})")
        .expect("a");
    db.execute_cypher("CREATE (:U {name: 'b', city: 'oslo', active: false})")
        .expect("b");
    db.execute_cypher("CREATE (:U {name: 'c', city: 'rome', active: true})")
        .expect("c");
    let a = scan_id(&mut db, "name", "a");
    let b = scan_id(&mut db, "name", "b");
    let c = scan_id(&mut db, "name", "c");
    let engine = db.engine();
    // In each index: one entry lost, one entry its rules forbid.
    engine
        .delete(Partition::Idx, &entry_key(&db, "u_active_city", "oslo", a))
        .expect("lose a's entry");
    engine
        .put(
            Partition::Idx,
            &entry_key(&db, "u_active_city", "oslo", b),
            &[],
        )
        .expect("an entry b's predicate rejects");
    engine
        .delete(Partition::Idx, &entry_key(&db, "u_zip", "z1", a))
        .expect("lose a's zip");
    engine
        .put(Partition::Idx, &entry_key(&db, "u_zip", "z9", b), &[])
        .expect("an entry b, without a zip, cannot have");
    engine
        .delete(Partition::Idx, &entry_key(&db, "u_city", "rome", c))
        .expect("lose c's entry");
    engine
        .put(Partition::Idx, &entry_key(&db, "u_city", "rome", a), &[])
        .expect("an entry a, in oslo, cannot have");

    for name in ["u_active_city", "u_zip", "u_city"] {
        let (status, outcome) = check(&db, name);
        assert!(
            matches!(outcome, CheckOutcome::Verified { repaired: 2, .. }),
            "{name}: {outcome:?}"
        );
        assert_eq!(status.record.integrity, Integrity::Verified, "{name}");
    }

    let users = stored_users(&mut db);
    let expected = |keep: &dyn Fn(&StoredUser) -> Option<String>| {
        users
            .iter()
            .filter_map(|user| {
                keep(user).map(|value| {
                    let tuple = encode_tuple(&[Value::String(value)]).expect("tuple");
                    (tuple, user.0)
                })
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(
        stored_entries(&db, "u_active_city"),
        expected(&|(_, city, active, _)| active.then(|| city.clone())),
        "the partial index holds the active users only"
    );
    assert_eq!(
        stored_entries(&db, "u_zip"),
        expected(&|(_, _, _, zip)| zip.clone()),
        "the sparse index holds the users with a zip only"
    );
    assert_eq!(
        stored_entries(&db, "u_city"),
        expected(&|(_, city, _, _)| Some(city.clone())),
        "the derived index holds every user"
    );
    assert_eq!(found_by(&mut db, "city", "rome"), vec![c]);
}

/// A compound unique index is checked by its combinations: an entry lost
/// for one combination, and the wrong owner's entry in place of the right
/// one for another, are repaired (the lost entries written back, the wrong
/// one removed), and afterwards a combination is held by its record alone.
#[test]
fn a_check_repairs_a_compound_unique_index_by_its_combinations() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE CONSTRAINT u_key FOR (n:U) REQUIRE (n.a, n.b) IS UNIQUE")
        .expect("compound constraint");
    for (a, b, name) in [("x", "y", "p"), ("x", "z", "q"), ("w", "y", "r")] {
        db.execute_cypher(&format!(
            "CREATE (:U {{a: '{a}', b: '{b}', name: '{name}'}})"
        ))
        .expect("node");
    }
    let p = scan_id(&mut db, "name", "p");
    let q = scan_id(&mut db, "name", "q");
    let r = scan_id(&mut db, "name", "r");
    let index = index_named(db.engine(), "u_key").expect("the constraint's index");
    let tuple = |a: &str, b: &str| {
        encode_tuple(&[Value::String(a.into()), Value::String(b.into())]).expect("tuple")
    };
    let holders = |db: &Database, a: &str, b: &str| {
        use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};
        db.engine()
            .prefix_scan(
                Partition::Idx,
                &entry_value_prefix(index.generation, &tuple(a, b)),
            )
            .expect("scan")
            .filter_map(|guard| {
                let (key, _) = guard.into_inner().expect("entry");
                decode_entry(index.generation, &key).map(|(node, _)| node)
            })
            .collect::<Vec<u64>>()
    };
    let id = |node: i64| u64::try_from(node).expect("id");
    assert_eq!(
        holders(&db, "x", "z"),
        [id(q)],
        "precondition: the entry is keyed by the combination"
    );
    drop_entries(&db, index.generation, &tuple("x", "y"));
    drop_entries(&db, index.generation, &tuple("w", "y"));
    db.engine()
        .put(
            Partition::Idx,
            &encode_entry_key(index.generation, &tuple("w", "y"), id(q)),
            b"",
        )
        .expect("q's entry for r's combination");

    let (status, outcome) = check(&db, "u_key");
    // p's and r's entries written back, q's wrong one removed.
    assert!(
        matches!(outcome, CheckOutcome::Verified { repaired: 3, .. }),
        "{outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);
    for (a, b, node) in [("x", "y", p), ("x", "z", q), ("w", "y", r)] {
        assert_eq!(
            holders(&db, a, b),
            [id(node)],
            "({a}, {b}) is held by its record"
        );
    }
    let err = db
        .execute_cypher("CREATE (:U {a: 'w', b: 'y'})")
        .expect_err("held by r");
    let r_element = NodeId::from_raw(u64::try_from(r).expect("id")).to_element_id();
    assert!(err.to_string().contains(&r_element), "{err}");
}

/// A temporal node keeps an entry per version: entries a check finds for
/// an earlier version's value are the index's, not damage, and a check of a
/// temporal index with nothing wrong repairs nothing. An entry no version
/// holds is removed.
#[test]
fn a_check_of_a_temporal_index_repairs_damage_only() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (code: STRING, name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal label");
    db.execute_cypher("CREATE INDEX emp_code ON :Emp(code)")
        .expect("index");
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_micros() as i64
        - 1_000_000;
    for (code, name) in [("a", "x"), ("b", "y")] {
        db.execute_cypher(&format!(
            "CREATE (:Emp {{code: '{code}', name: '{name}', valid_from: {since}}})"
        ))
        .expect("create");
    }
    db.execute_cypher("MATCH (n:Emp {name: 'x'}) SET n.code = 'c'")
        .expect("x moves to c");

    let (status, outcome) = check(&db, "emp_code");
    assert!(
        matches!(outcome, CheckOutcome::Verified { repaired: 0, .. }),
        "the versions' own entries are not damage: {outcome:?}"
    );
    assert_eq!(status.record.integrity, Integrity::Verified);

    let y = {
        let rows = db
            .execute_cypher("MATCH (n:Emp) WHERE n.name + '' = 'y' RETURN id(n) AS id")
            .expect("scan");
        match rows[0].get("id") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected an id, got {other:?}"),
        }
    };
    let stray = entry_key(&db, "emp_code", "zz", y);
    db.engine()
        .put(Partition::Idx, &stray, &[])
        .expect("an entry no version of y holds");
    let (_, outcome) = check(&db, "emp_code");
    assert!(
        matches!(outcome, CheckOutcome::Verified { repaired: 1, .. }),
        "{outcome:?}"
    );
    assert!(
        db.engine()
            .get(Partition::Idx, &stray)
            .expect("read")
            .is_none(),
        "the stray entry is gone"
    );
    let codes = |db: &mut Database, code: &str| {
        db.execute_cypher(&format!(
            "MATCH (n:Emp {{code: '{code}'}}) RETURN n.name AS name"
        ))
        .expect("lookup")
        .len()
    };
    assert_eq!(codes(&mut db, "c"), 1);
    assert_eq!(codes(&mut db, "b"), 1);
    assert_eq!(codes(&mut db, "zz"), 0);
}

/// The generations of this member's stored marks.
fn marked(db: &Database) -> Vec<u64> {
    let mut out: Vec<u64> = LocalIndexStore::new(db.engine())
        .list_unfit_here()
        .expect("marks")
        .into_iter()
        .map(|copy| copy.generation.as_raw())
        .collect();
    out.sort_unstable();
    out
}

/// Set by the parent of the guard test; the child does nothing without it.
const GUARD_CHILD_DIR: &str = "COORDINODE_GUARD_CHILD_DIR";

/// Child half of `a_copy_in_use_when_the_process_died_is_checked_before_it_serves`:
/// an index, a node, a lookup that uses the index's copy, then death without
/// destructors, as under SIGKILL. Run on its own it has no directory and
/// returns.
#[test]
fn guard_child_uses_an_index_then_aborts() {
    let Some(dir) = std::env::var_os(GUARD_CHILD_DIR) else {
        return;
    };
    let mut db = Database::open(std::path::Path::new(&dir)).expect("open in child");
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index in child");
    db.execute_cypher("CREATE (:U {email: 'c@x'})")
        .expect("node in child");
    // The copy on disk, as one that has served for a while is: a copy whose
    // installation never reached the disk is rebuilt whole from the log at
    // the next open, and its guard names an installation that is gone.
    db.engine().persist().expect("the copy on disk");
    assert_eq!(found(&mut db, "c@x").len(), 1, "the lookup used the index");
    super::helpers::die_killed();
}

/// A process that dies while an index copy is in use may have found damage
/// in it that it never stored. The next open takes the copy as unfit: it
/// answers from the records, and the check the open admits verifies it
/// before it serves again. A clean close leaves nothing to check.
#[test]
fn a_copy_in_use_when_the_process_died_is_checked_before_it_serves() {
    let dir = tempfile::tempdir().expect("tempdir");
    let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "integration::index_repair::guard_child_uses_an_index_then_aborts",
            "--nocapture",
        ])
        .env(GUARD_CHILD_DIR, dir.path())
        .status()
        .expect("run the child");
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            status.signal(),
            Some(super::helpers::CHILD_KILL_SIGNAL),
            "the child must be killed after its lookup, got {status:?}"
        );
    }
    #[cfg(not(unix))]
    assert!(!status.success(), "the child must die, got {status:?}");

    let generation;
    {
        let mut db = Database::open(dir.path()).expect("reopen after the kill");
        generation = index_named(db.engine(), "u_email")
            .expect("index")
            .generation;
        let c = id_of(&mut db, "c@x");
        assert_eq!(found(&mut db, "c@x"), vec![c]);
        let (_, outcome) = db
            .index_check(generation, std::time::Duration::from_secs(30))
            .expect("read the check")
            .expect("the copy left in use admitted a check");
        assert!(
            matches!(outcome, Some(CheckOutcome::Verified { .. })),
            "{outcome:?}"
        );
        assert!(marked(&db).is_empty(), "the check lifted the mark");
        assert_eq!(found(&mut db, "c@x"), vec![c]);
    }
    // Closed cleanly this time: the next open finds no copy to check.
    let db = Database::open(dir.path()).expect("reopen after a clean close");
    assert!(marked(&db).is_empty(), "a clean close leaves no mark");
    assert!(
        LocalIndexStore::new(db.engine())
            .list_armed_here()
            .expect("guards")
            .is_empty(),
        "and no guard"
    );
}

/// `db.indexCopies()` shows this member's copy apart from the generation:
/// its installation, that a lookup put it in use, and that a lookup finding
/// it wrong made it unfit here with the finding stored.
#[test]
fn index_copies_show_this_members_copy() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'a@x'})").expect("a");
    db.execute_cypher("CREATE (:U {email: 'z@x'})").expect("z");
    let owner = id_of(&mut db, "a@x");
    let wrong = id_of(&mut db, "z@x");
    // The index's copy, beside the built-in label lookup's.
    let copy = |db: &mut Database| {
        let rows: Vec<_> = db
            .execute_cypher("CALL db.indexCopies()")
            .expect("copies")
            .into_iter()
            .filter(|row| row.get("builtin") == Some(&Value::Bool(false)))
            .collect();
        assert_eq!(rows.len(), 1, "one copy: {rows:?}");
        rows[0].clone()
    };
    let generation = index_named(db.engine(), "u_email")
        .expect("index")
        .generation;
    let row = copy(&mut db);
    assert_eq!(
        row.get("generation"),
        Some(&Value::Int(i64::try_from(generation.as_raw()).expect("id")))
    );
    assert!(matches!(row.get("installation"), Some(Value::Int(_))));
    assert_eq!(row.get("unfit"), Some(&Value::Bool(false)));

    assert_eq!(found(&mut db, "a@x"), vec![owner]);
    assert_eq!(copy(&mut db).get("inUse"), Some(&Value::Bool(true)));

    misattribute(&db, "u_email", "a@x", wrong);
    assert_eq!(found(&mut db, "a@x"), vec![owner]);
    let row = copy(&mut db);
    let state = row.get("unfit").cloned();
    // A check the finding started may already have verified the copy again.
    if state == Some(Value::Bool(true)) {
        assert_eq!(row.get("findingStored"), Some(&Value::Bool(true)));
    }
}

/// A copy is guarded once per run: its first lookup stores the guard, and
/// no later lookup or write through it touches the recovery state.
#[test]
fn lookups_through_a_guarded_copy_store_nothing() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX u_email ON :U(email)")
        .expect("index");
    db.execute_cypher("CREATE (:U {email: 'c@x'})").expect("c");
    let c = id_of(&mut db, "c@x");
    assert_eq!(found(&mut db, "c@x"), vec![c]);
    let after_first = db.index_recovery_flushes();
    assert!(after_first >= 1, "the first use stored the guard");
    for i in 0..50 {
        assert_eq!(found(&mut db, "c@x"), vec![c]);
        db.execute_cypher(&format!("CREATE (:U {{email: 'n{i}@x'}})"))
            .expect("write through the unique index");
    }
    assert_eq!(
        db.index_recovery_flushes(),
        after_first,
        "no guard I/O after the first use"
    );
}
