//! Types linked by `IMPLIES` while their definitions change beside each
//! other: what may be in force together, what the catalog records of who
//! implies a label, and how little of the catalog a change of one reads.

use std::collections::BTreeMap;

use coordinode_core::schema::definition::{
    LabelSchema, PropertyDef, PropertyType, SchemaMode, encode_label_current_revision_key,
    encode_label_schema_key,
};
use coordinode_core::schema::label_id::{
    IMPLIED_BY_KEY_PREFIX, ImplicationState, LabelId, decode_implied_by_key, implied_by_prefix,
    label_id_key,
};
use coordinode_core::txn::invariant::{ClaimPredicate, ClaimScope};
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_storage::engine::catalog_trace::CatalogWork;
use coordinode_storage::engine::partition::Partition;

use super::super::{Existing, Published, StagedPackage};
use super::{WAIT, occupy_the_only_seat, open, user_named};
use crate::db::package::{Intent, LabelDeclaration, SchemaPackage, SchemaPublication};
use crate::db::{Database, DatabaseError};

/// Every recorded reverse implication, `(implied, implying)` with its state.
fn recorded(db: &Database) -> BTreeMap<(LabelId, LabelId), ImplicationState> {
    db.engine()
        .prefix_scan(Partition::Schema, IMPLIED_BY_KEY_PREFIX)
        .expect("scan")
        .map(|guard| {
            let (key, value) = guard.into_inner().expect("record");
            (
                decode_implied_by_key(&key).expect("a reverse implication key"),
                ImplicationState::decode(&value).expect("a state"),
            )
        })
        .collect()
}

/// The records hold exactly what the definitions state, each under the
/// identities the two names are bound to now.
fn assert_recorded_as_defined(db: &Database, when: &str) {
    let store = LocalSchemaStore::new(db.engine());
    let id = |name: &str| store.label_id(name).expect("binding").expect("bound");
    let mut stated = BTreeMap::new();
    for schema in db.label_schemas().expect("schemas") {
        for (implied, state) in schema.implications() {
            stated.insert((id(implied), id(&schema.name)), state);
        }
    }
    assert_eq!(recorded(db), stated, "{when}");
}

/// A type declaring `properties` and implying `implies`.
fn declared(
    name: &str,
    mode: SchemaMode,
    implies: &[&str],
    properties: &[(&str, PropertyType)],
) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_mode(mode);
    for (property, of) in properties {
        schema.add_property(PropertyDef::new(*property, of.clone()));
    }
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    schema
}

/// The declaration changing the definition in force by `change`.
fn changing(db: &Database, name: &str, change: impl FnOnce(&mut LabelSchema)) -> LabelDeclaration {
    let mut schema = user_named(db, name);
    let expected_revision = schema.schema_revision;
    change(&mut schema);
    LabelDeclaration {
        schema,
        intent: Intent::Change { expected_revision },
    }
}

fn publish(
    db: &Database,
    labels: Vec<LabelDeclaration>,
) -> Result<SchemaPublication, DatabaseError> {
    db.publish_schema(SchemaPackage {
        labels,
        ..SchemaPackage::default()
    })
}

fn publish_ready(db: &Database, labels: Vec<LabelDeclaration>) {
    let published = publish(db, labels).expect("publish");
    let readiness = db.await_schema(&published, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
}

/// Stage `schema` as a new label in a transaction of its own, whose view is
/// the catalog as it stands now.
fn staged<'a>(
    db: &'a Database,
    schema: &LabelSchema,
) -> (
    coordinode_storage::engine::transaction::Transaction<'a>,
    StagedPackage,
) {
    db.bind_declared_labels(None, std::iter::once(schema), std::iter::empty())
        .expect("bind");
    let mut txn = db.begin_catalog_txn();
    let staged = db
        .stage_declarations(
            &mut txn,
            vec![(schema.clone(), Existing::Refuse)],
            Vec::new(),
            Vec::new(),
        )
        .unwrap_or_else(|_| panic!("{} is not admitted", schema.name));
    (txn, staged)
}

fn ready(db: &Database, published: &Published) {
    let readiness = db.await_schema(&published.report, WAIT).expect("await");
    assert!(readiness.all_ready(), "{readiness:?}");
}

fn count_text(db: &mut Database, query: &str) -> usize {
    db.execute_cypher(query).expect(query).len()
}

/// A type implying a label nothing declares yet, and a definition of that
/// label the type does not fit, are staged each without sight of the other:
/// whichever commits first stands, and the other is refused, though no node
/// of either exists. Every mode, since one publishes in place and another as
/// a candidate.
/// Bug prevented: the one committing second had looked for implying types
/// before the other was there, found none, and both were in force.
#[test]
fn a_label_and_a_type_implying_it_that_disagree_are_not_both_published() {
    for mode in [SchemaMode::Flexible, SchemaMode::Strict] {
        for label_first in [true, false] {
            let (db, _dir) = open();
            let label = declared("Thing", mode, &[], &[("due", PropertyType::Int)]);
            let implying = declared("Task", mode, &["Thing"], &[("title", PropertyType::String)]);
            let (first, second) = if label_first {
                (&label, &implying)
            } else {
                (&implying, &label)
            };
            let (first_txn, first_staged) = staged(&db, first);
            let (second_txn, second_staged) = staged(&db, second);

            let published = db
                .finish_publication(first_txn, first_staged)
                .unwrap_or_else(|e| panic!("{mode:?}, {} first: {e}", first.name));
            let refused = db
                .finish_publication(second_txn, second_staged)
                .map(|p| p.report);
            assert!(
                refused.is_err(),
                "{mode:?}: both published, {} first: {refused:?}",
                first.name
            );
            ready(&db, &published);

            let names: Vec<_> = db
                .label_schemas()
                .expect("schemas")
                .into_iter()
                .map(|s| s.name)
                .collect();
            assert_eq!(names, [first.name.as_str()], "{mode:?}");
            assert_recorded_as_defined(&db, "after the refusal");

            // Seen this time, the disagreement itself is named.
            let again = publish(
                &db,
                vec![LabelDeclaration {
                    schema: second.clone(),
                    intent: Intent::Ensure,
                }],
            );
            assert!(
                matches!(&again, Err(DatabaseError::CatalogRefused(why))
                    if why.contains("Task") && why.contains("due")),
                "{mode:?}: {again:?}"
            );
        }
    }
}

/// Types implying one label are declared beside each other: neither reads
/// nor changes what the other states, so both commit at their first attempt,
/// and beside a compatible definition of the label.
#[test]
fn types_over_one_label_are_declared_beside_each_other() {
    let (mut db, _dir) = open();
    db.execute_cypher("CREATE NODE TYPE Thing WITH (title: STRING)")
        .expect("Thing");
    let title = [("title", PropertyType::String)];
    let one = declared("Task", SchemaMode::Flexible, &["Thing"], &title);
    let other = declared("Errand", SchemaMode::Flexible, &["Thing"], &title);
    let (one_txn, one_staged) = staged(&db, &one);
    let (other_txn, other_staged) = staged(&db, &other);
    for (txn, staged) in [(one_txn, one_staged), (other_txn, other_staged)] {
        let published = db.finish_publication(txn, staged).expect("first attempt");
        ready(&db, &published);
    }
    assert_recorded_as_defined(&db, "two over one");
    assert_eq!(recorded(&db).len(), 2, "an entry each");
    for create in [
        "CREATE (:Task {title: 't'})",
        "CREATE (:Errand {title: 'e'})",
    ] {
        db.execute_cypher(create).expect(create);
    }
    assert_eq!(count_text(&mut db, "MATCH (n:Thing) RETURN n"), 2);
}

/// While a type's implication of a label is still being proved, the label may
/// change only as that candidate allows: a property the type lacks is
/// refused though nothing in force implies the label and no node exists, one
/// it declares is published, and both changes then come into force.
#[test]
fn a_label_changed_under_a_pending_implication_still_fits_it() {
    let (mut db, _dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING, note: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let task = changing(&db, "Task", |s| s.set_implies(vec!["Thing".into()]));
    let pending = publish(&db, vec![task]).expect("publish");
    let operation = pending.objects[0].operation.expect("certified");
    assert_eq!(
        recorded(&db).into_values().collect::<Vec<_>>(),
        [ImplicationState::Candidate(operation)]
    );

    let gains = |property: &str, of: PropertyType| {
        changing(&db, "Thing", |s| {
            s.add_property(PropertyDef::new(property, of));
        })
    };
    for unfit in [
        gains("due", PropertyType::Int),
        gains("note", PropertyType::Int),
    ] {
        let refused = publish(&db, vec![unfit]);
        assert!(
            matches!(&refused, Err(DatabaseError::CatalogRefused(why)) if why.contains("Task")),
            "{refused:?}"
        );
        assert_recorded_as_defined(&db, "after a refusal");
    }
    let fits = publish(&db, vec![gains("note", PropertyType::String)]).expect("publish");

    drop(older);
    for published in [&pending, &fits] {
        let readiness = db.await_schema(published, WAIT).expect("await");
        assert!(readiness.all_ready(), "{readiness:?}");
    }
    assert_eq!(user_named(&db, "Task").implies(), ["Thing"]);
    assert!(user_named(&db, "Thing").get_property("note").is_some());
    assert_recorded_as_defined(&db, "in force");
}

/// The records follow a type's implication through a rollback, a withdrawn
/// candidate, the same change again, a change of one of several, a reopen and
/// the end of it; none outlives the definition stating it.
#[test]
fn the_record_of_an_implication_lives_as_long_as_its_definition() {
    let (mut db, dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let title = [("title", PropertyType::String)];
    let (txn, abandoned) = staged(
        &db,
        &declared("Never", SchemaMode::Strict, &["Thing"], &title),
    );
    drop(abandoned);
    drop(txn);
    assert!(recorded(&db).is_empty(), "rolled back");

    let older = db.begin_catalog_txn();
    occupy_the_only_seat(&db);
    let task = changing(&db, "Task", |s| s.set_implies(vec!["Thing".into()]));
    let pending = publish(&db, vec![task]).expect("publish");
    let operation = pending.objects[0].operation.expect("certified");
    assert_recorded_as_defined(&db, "pending");
    assert_eq!(recorded(&db).len(), 1);
    assert!(db.cancel_index_build(operation).expect("cancel"));
    drop(older);
    assert!(recorded(&db).is_empty(), "withdrawn");

    for (change, entries) in [
        ("ALTER NODE TYPE Task SET IMPLIES (Thing)", 1),
        // A name nothing declares yet is implied by identity too.
        ("ALTER NODE TYPE Task SET IMPLIES (Thing, Loose)", 2),
        ("ALTER NODE TYPE Task SET IMPLIES (Loose)", 1),
    ] {
        db.execute_cypher(change).expect(change);
        assert_recorded_as_defined(&db, change);
        assert_eq!(recorded(&db).len(), entries, "{change}");
    }
    drop(db);

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_recorded_as_defined(&db, "reopened");
    let unfit = db.execute_cypher("CREATE NODE TYPE Loose WITH (due: INT)");
    assert!(
        matches!(&unfit, Err(DatabaseError::CatalogRefused(why)) if why.contains("Task")),
        "{unfit:?}"
    );
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("ends");
    assert!(recorded(&db).is_empty(), "nothing implied");
    db.execute_cypher("CREATE NODE TYPE Loose WITH (due: INT)")
        .expect("nothing implies it now");
}

/// A package changing a label and a type implying it so that only the two
/// changes together agree puts them in force together, in whichever order it
/// declares them and whichever of the two would take effect at once alone;
/// the label's change without the type's is refused.
#[test]
fn a_label_and_its_implying_type_change_together_in_either_order() {
    for (label_mode, type_mode) in [
        (SchemaMode::Flexible, SchemaMode::Strict),
        (SchemaMode::Strict, SchemaMode::Flexible),
        (SchemaMode::Strict, SchemaMode::Strict),
        (SchemaMode::Flexible, SchemaMode::Flexible),
    ] {
        for label_first in [true, false] {
            let when = format!("{label_mode:?}/{type_mode:?}, label first: {label_first}");
            let (db, _dir) = open();
            let title = [("title", PropertyType::String)];
            publish_ready(
                &db,
                vec![
                    LabelDeclaration {
                        schema: declared("Thing", label_mode, &[], &title),
                        intent: Intent::Ensure,
                    },
                    LabelDeclaration {
                        schema: declared("Task", type_mode, &["Thing"], &title),
                        intent: Intent::Ensure,
                    },
                ],
            );
            assert_recorded_as_defined(&db, &when);
            let gains_due = |name: &str| {
                changing(&db, name, |s| {
                    s.add_property(PropertyDef::new("due", PropertyType::Int));
                })
            };
            let alone = publish(&db, vec![gains_due("Thing")]);
            assert!(
                matches!(&alone, Err(DatabaseError::CatalogRefused(why)) if why.contains("due")),
                "{when}: {alone:?}"
            );
            let mut both = vec![gains_due("Thing"), gains_due("Task")];
            if !label_first {
                both.reverse();
            }
            publish_ready(&db, both);
            for name in ["Thing", "Task"] {
                assert!(
                    user_named(&db, name).get_property("due").is_some(),
                    "{when}: {name}"
                );
            }
            assert_recorded_as_defined(&db, &when);
        }
    }
}

/// A table a type implies is not dropped, nor is one declared under an
/// implied name with columns the type does not have; once nothing implies
/// it, it is, and what a type implies under the name used again is the new
/// table, never the old one.
#[test]
fn a_dropped_table_is_implied_by_nothing_and_its_name_starts_anew() {
    let (mut db, _dir) = open();
    let create = "CREATE TABLE Place (id BIGINT PRIMARY KEY, title STRING)";
    db.execute_sql(create).expect(create);
    db.execute_cypher("CREATE NODE TYPE Venue IMPLIES (Place, Spot) WITH (id: INT, title: STRING)")
        .expect("Venue");
    assert_recorded_as_defined(&db, "declared");
    let before = LocalSchemaStore::new(db.engine())
        .label_id("Place")
        .expect("binding")
        .expect("bound");

    let refused = db.execute_sql("DROP TABLE Place");
    assert!(
        matches!(&refused, Err(DatabaseError::CatalogRefused(why)) if why.contains("Venue")),
        "{refused:?}"
    );
    let refused = db.execute_sql("CREATE TABLE Spot (seat BIGINT PRIMARY KEY)");
    assert!(
        matches!(&refused, Err(DatabaseError::CatalogRefused(why)) if why.contains("seat")),
        "{refused:?}"
    );
    assert_recorded_as_defined(&db, "after the refusals");

    db.execute_cypher("ALTER NODE TYPE Venue SET IMPLIES ()")
        .expect("implies nothing");
    db.execute_sql("DROP TABLE Place").expect("drop");
    db.execute_sql(create).expect("again");
    assert!(recorded(&db).is_empty(), "the new table is implied by none");
    db.execute_cypher("ALTER NODE TYPE Venue SET IMPLIES (Place)")
        .expect("implies the new one");
    let after = LocalSchemaStore::new(db.engine())
        .label_id("Place")
        .expect("binding")
        .expect("bound");
    assert_ne!(before, after, "a name used again is another label");
    assert_eq!(
        recorded(&db)
            .into_keys()
            .map(|(p, _)| p)
            .collect::<Vec<_>>(),
        [after]
    );
}

/// What a type implies in one namespace asks nothing of the label of that
/// name in another.
#[cfg(feature = "tenancy")]
#[test]
fn an_implication_reaches_no_other_namespace() {
    let (mut db, _dir) = open();
    db.create_namespace("other").expect("create");
    let mut other = db.session("other").expect("session");
    other
        .execute_cypher("CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)")
        .expect("Task");
    db.execute_cypher("CREATE NODE TYPE Thing WITH (due: INT)")
        .expect("no type implies it here");
    let refused = other.execute_cypher("CREATE NODE TYPE Thing WITH (due: INT)");
    assert!(
        matches!(&refused, Err(DatabaseError::CatalogRefused(why)) if why.contains("Task")),
        "{refused:?}"
    );
    assert!(recorded(&db).is_empty());
    assert_recorded_as_defined(&other, "the other");
}

/// A catalog with definitions none of the measured statements concerns:
/// `size` chains of three types, and as many tables dropped again. The labels
/// and every identity they ever had.
fn unrelated_catalog(db: &mut Database, size: usize) -> Vec<(String, LabelId)> {
    let mut names = Vec::new();
    for n in 0..size {
        for ddl in [
            format!("CREATE NODE TYPE Far{n} WITH (title: STRING)"),
            format!("CREATE NODE TYPE Farther{n} IMPLIES (Far{n}) WITH (title: STRING)"),
            format!("CREATE NODE TYPE Farthest{n} IMPLIES (Farther{n}) WITH (title: STRING)"),
        ] {
            db.execute_cypher(&ddl).expect(&ddl);
        }
        names.extend([
            format!("Far{n}"),
            format!("Farther{n}"),
            format!("Farthest{n}"),
        ]);
        for sql in [
            format!("CREATE TABLE Gone{n} (id BIGINT PRIMARY KEY)"),
            format!("DROP TABLE Gone{n}"),
        ] {
            db.execute_sql(&sql).expect(&sql);
        }
        names.push(format!("Gone{n}"));
    }
    LocalSchemaStore::new(db.engine())
        .label_names()
        .expect("names")
        .into_iter()
        .filter(|(_, name)| names.contains(name))
        .map(|(id, name)| (name, id))
        .collect()
}

/// Every catalog record of label `name` under identity `id` a reader could
/// come to it by.
fn records_of(name: &str, id: LabelId) -> [Vec<u8>; 4] {
    // A definition's key without its revision.
    let mut body = encode_label_schema_key(id, 0);
    body.truncate(body.len() - 8);
    [
        encode_label_current_revision_key(name),
        label_id_key(id).to_vec(),
        body,
        implied_by_prefix(id).to_vec(),
    ]
}

/// `work` looked up no record of the `unrelated` labels, scanned no range
/// holding one, and claimed nothing on them.
fn assert_beside(what: &str, work: &CatalogWork, unrelated: &[(String, LabelId)]) {
    for (name, id) in unrelated {
        for record in records_of(name, *id) {
            assert!(
                !work.lookups.iter().any(|key| key.starts_with(&record)),
                "{what}: looked up {name}"
            );
            let through = work
                .scans
                .iter()
                .find(|(prefix, _)| record.starts_with(prefix) || prefix.starts_with(&record));
            assert!(
                through.is_none(),
                "{what}: scanned over {name} by {:?}",
                through.map(|(prefix, given)| (String::from_utf8_lossy(prefix), given))
            );
        }
        for claim in work.commits.iter().flatten() {
            let concerns = match &claim.scope {
                ClaimScope::LabelSchema { label, .. } => label == name,
                ClaimScope::ImplyingTypes { label, .. } => label == id,
                _ => false,
            };
            assert!(!concerns, "{what}: claimed {claim:?}");
        }
    }
}

/// What a statement cost the catalog: keys looked up, definitions among
/// them, records its scans gave, commits, and their claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cost {
    lookups: usize,
    definitions: usize,
    scanned: usize,
    commits: usize,
    claims: usize,
}

fn cost(work: &CatalogWork) -> Cost {
    use coordinode_core::schema::definition::LABEL_SCHEMA_KEY_PREFIX;
    Cost {
        lookups: work.lookups.len(),
        definitions: work
            .lookups
            .iter()
            .filter(|key| key.starts_with(LABEL_SCHEMA_KEY_PREFIX))
            .count(),
        scanned: work.scans.iter().map(|(_, given)| given).sum(),
        commits: work.commits.len(),
        claims: work.commits.iter().map(Vec::len).sum(),
    }
}

/// The labels whose implying types some commit of `work` rests on having
/// seen whole.
fn enumerated(db: &Database, work: &CatalogWork) -> Vec<String> {
    let store = LocalSchemaStore::new(db.engine());
    let mut names: Vec<_> = work
        .commits
        .iter()
        .flatten()
        .filter(|c| matches!(c.predicate, ClaimPredicate::ImplyingTypesComplete))
        .filter_map(|c| match c.scope {
            ClaimScope::ImplyingTypes { label, .. } => {
                Some(store.label_name(label).expect("name").expect("named"))
            }
            _ => None,
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Declaring a type over an implied label, publishing a package, and changing
/// what one branch implies through its activation read and claim only the
/// labels linked to what they change: no unrelated definition, chain of
/// implications or retired identity, however many the catalog holds. A label
/// of the same package whose properties alone change brings in none of the
/// types implying it, and one declared over it meanwhile does not disturb the
/// activation.
/// Bug prevented: every one of them read every definition, and depended on
/// each.
#[test]
fn a_change_of_an_implication_reads_only_what_is_linked_to_it() {
    let mut costs = Vec::new();
    for size in [2, 24] {
        let (mut db, _dir) = open();
        for ddl in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING, note: STRING)",
            "CREATE NODE TYPE Sub IMPLIES (Task) WITH (title: STRING, note: STRING)",
            "CREATE NODE TYPE Note WITH (title: STRING)",
            "CREATE NODE TYPE Memo IMPLIES (Note) WITH (title: STRING, note: STRING)",
        ] {
            db.execute_cypher(ddl).expect(ddl);
        }
        let unrelated = unrelated_catalog(&mut db, size);
        assert!(unrelated.len() >= 4 * size);

        db.engine().trace_catalog();
        db.execute_cypher("CREATE NODE TYPE Errand IMPLIES (Thing) WITH (title: STRING)")
            .expect("Errand");
        let created = db.engine().take_catalog_trace();
        assert_beside("CREATE", &created, &unrelated);

        let ensure = |schema| LabelDeclaration {
            schema,
            intent: Intent::Ensure,
        };
        let title = [("title", PropertyType::String)];
        db.engine().trace_catalog();
        publish_ready(
            &db,
            vec![
                ensure(declared("Chore", SchemaMode::Strict, &["Duty"], &title)),
                ensure(declared("Duty", SchemaMode::Strict, &["Thing"], &title)),
            ],
        );
        let package = db.engine().take_catalog_trace();
        assert_beside("package", &package, &unrelated);

        let older = db.begin_catalog_txn();
        occupy_the_only_seat(&db);
        let change = vec![
            changing(&db, "Task", |s| s.set_implies(Vec::new())),
            changing(&db, "Note", |s| {
                s.add_property(PropertyDef::new("note", PropertyType::String));
            }),
        ];
        db.engine().trace_catalog();
        let published = publish(&db, change).expect("publish");
        let beside = declared(
            "Reminder",
            SchemaMode::Flexible,
            &["Note"],
            &[
                ("title", PropertyType::String),
                ("note", PropertyType::String),
            ],
        );
        assert!(
            publish(&db, vec![ensure(beside)])
                .expect("beside")
                .committed
        );
        drop(older);
        let readiness = db.await_schema(&published, WAIT).expect("await");
        assert!(readiness.all_ready(), "{readiness:?}");
        let activated = db.engine().take_catalog_trace();
        assert_beside("activation", &activated, &unrelated);
        assert_eq!(
            enumerated(&db, &activated),
            ["Sub", "Task"],
            "only the types that move with Task"
        );
        assert_recorded_as_defined(&db, "in force");

        costs.push([cost(&created), cost(&package)]);
        println!(
            "unrelated {}: CREATE {:?}, package {:?}, one branch {:?}",
            unrelated.len(),
            cost(&created),
            cost(&package),
            cost(&activated)
        );
    }
    assert_eq!(costs[0], costs[1], "no cost grows with the catalog");
}

/// Writing nodes, the first of a type implying a label, one under a name
/// never used and one after a reopen among them, neither reads nor changes
/// nor claims anything of who implies a label.
#[test]
fn node_writes_have_nothing_to_do_with_reverse_implications() {
    let (mut db, dir) = open();
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    let writes = [
        "CREATE (:Task {title: 'a'})",
        "CREATE (:Fresh {title: 'a'})",
        "CREATE (:Task {title: 'b'})",
        "MATCH (n:Task {title: 'b'}) SET n.title = 'c'",
        "MATCH (n:Task {title: 'c'}) DELETE n",
    ];
    let write_all = |db: &mut Database, when: &str| {
        let before = recorded(db);
        for write in writes {
            db.engine().trace_catalog();
            db.execute_cypher(write).expect(write);
            let work = db.engine().take_catalog_trace();
            println!("{when}: {write}: {:?}", cost(&work));
            let reverse = |key: &[u8]| {
                key.starts_with(IMPLIED_BY_KEY_PREFIX) || IMPLIED_BY_KEY_PREFIX.starts_with(key)
            };
            assert!(!work.lookups.iter().any(|key| reverse(key)), "{write}");
            assert!(!work.scans.iter().any(|(key, _)| reverse(key)), "{write}");
            assert!(
                !work
                    .commits
                    .iter()
                    .flatten()
                    .any(|c| matches!(c.scope, ClaimScope::ImplyingTypes { .. })),
                "{write}"
            );
        }
        assert_eq!(recorded(db), before, "{when}");
    };
    write_all(&mut db, "first");
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    write_all(&mut db, "reopened");
}
