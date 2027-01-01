//! Two changes that decide together which nodes carry a label: `Device`
//! implying `Asset` or not, and `Asset` implying `Owner` or not, made while
//! the other is certified, withdrawn, put in force or folded. Whatever the
//! order and the outcomes, each label holds exactly the nodes the
//! implications in force give it, by a label scan and through an index.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::alter_implies::{
    Held, PARKS_WITHIN, await_folded_after, commit, count, next_fold_wait, refused, run,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
use coordinode_embed::{Database, Intent, LabelDeclaration, SchemaPackage};

const GAIN_LOWER: &str = "ALTER NODE TYPE Device SET IMPLIES (Asset)";
const LOSE_LOWER: &str = "ALTER NODE TYPE Device SET IMPLIES ()";
const GAIN_UPPER: &str = "ALTER NODE TYPE Asset SET IMPLIES (Owner)";

/// `Owner`, `Asset` and `Device`, one node of each titled by its type, and an
/// index on the title of each label the changes move; `Device` implies
/// `Asset` when `lower`.
fn devices(lower: bool) -> Database {
    let mut db = Database::open_in_memory().expect("open");
    let device = if lower {
        "CREATE NODE TYPE Device IMPLIES (Asset) WITH (title: STRING)"
    } else {
        "CREATE NODE TYPE Device WITH (title: STRING)"
    };
    for ddl in [
        "CREATE NODE TYPE Owner WITH (title: STRING)",
        "CREATE NODE TYPE Asset WITH (title: STRING)",
        device,
        "CREATE INDEX owner_title ON :Owner(title)",
        "CREATE INDEX asset_title ON :Asset(title)",
        "CREATE (:Owner {title: 'owner'}), (:Asset {title: 'asset'}), (:Device {title: 'device'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    db
}

/// Titles a query returns as `t`, sorted.
fn titles(db: &mut Database, query: &str) -> Vec<String> {
    let mut titles: Vec<String> = db
        .execute_cypher(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| match row.get("t") {
            Some(Value::String(title)) => title.clone(),
            other => panic!("{query}: title {other:?}"),
        })
        .collect();
    titles.sort();
    titles
}

/// `label` holds the nodes titled `wanted` and no other of `all`: by a scan,
/// by its counter, and by a seek of each title through its index.
#[track_caller]
fn assert_carriers(db: &mut Database, label: &str, wanted: &[&str], all: &[&str], what: &str) {
    let mut wanted = wanted.to_vec();
    wanted.sort_unstable();
    assert_eq!(
        titles(db, &format!("MATCH (n:{label}) RETURN n.title AS t")),
        wanted,
        "{what}: a scan of :{label}"
    );
    let counted = db
        .execute_cypher(&format!("MATCH (n:{label}) RETURN count(n) AS c"))
        .expect("count");
    assert_eq!(
        counted[0].get("c"),
        Some(&Value::Int(
            i64::try_from(wanted.len()).expect("a handful of nodes")
        )),
        "{what}: the counter of :{label}"
    );
    for title in all {
        let seek = format!("MATCH (n:{label} {{title: '{title}'}}) RETURN n.title AS t");
        let plan = db.explain_cypher(&seek).expect("explain");
        let through = format!(
            "IndexScan(n:{label} ON {}_title(title))",
            label.to_lowercase()
        );
        assert!(plan.contains(&through), "{what}: not the seek:\n{plan}");
        let found: Vec<String> = wanted
            .contains(title)
            .then(|| title.to_string())
            .into_iter()
            .collect();
        assert_eq!(titles(db, &seek), found, "{what}: a seek in :{label}");
    }
}

/// A change published and proved, held short of being put in force.
struct Proved {
    operation: coordinode_query::index::GenerationId,
    go_on: std::sync::mpsc::Sender<()>,
}

impl Proved {
    fn of(db: &mut Database, change: &str, changed: &str) -> Self {
        let config = db.index_build_config();
        db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
            statement_wait: std::time::Duration::from_millis(50),
            ..config
        });
        let (go_on, goes_on) = std::sync::mpsc::channel::<()>();
        let (proved, proof) = std::sync::mpsc::channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            proved.send(()).unwrap_or_default();
            // A test that failed lets it go on too.
            goes_on.recv().unwrap_or_default();
        }));
        db.execute_cypher(change).expect(change);
        proof.recv_timeout(PARKS_WITHIN).expect("the proof");
        db.set_index_build_config(config);
        let operation = schema(db, changed)
            .candidate()
            .unwrap_or_else(|| panic!("{change} is not pending"))
            .operation;
        Self { operation, go_on }
    }

    /// Withdraw the change, or let it be put in force, and wait for its end.
    fn conclude(self, db: &Database, withdraw: bool, changed: &str) {
        if withdraw {
            assert!(db.cancel_index_build(self.operation).expect("cancel"));
        }
        self.go_on.send(()).expect("the proof waits");
        let deadline = std::time::Instant::now() + PARKS_WITHIN;
        while schema(db, changed).candidate().is_some() {
            assert!(std::time::Instant::now() < deadline, "never concluded");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

fn schema(db: &Database, name: &str) -> LabelSchema {
    db.label_schemas()
        .expect("schemas")
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("the catalog lists no {name}"))
}

/// Of the two changes one is held while the other is attempted, then
/// withdrawn or put in force; the other is made after it when it was refused
/// beside it. Both start states, both orders and both outcomes, with nodes
/// written while the first is certified, and the reads of a timestamp before
/// both unchanged.
///
/// Bug prevented: the second was admitted with the parts of the first's
/// outcome in mind. Losing `Device` implies `Asset` withdrawn, the devices
/// were missing from `Owner`; gaining it withdrawn, they stayed in `Owner`.
/// The membership is asserted before the refusal, so a build that admits the
/// two fails by the nodes it answers with.
#[test]
fn a_label_holds_its_carriers_whatever_becomes_of_an_overlapping_change() {
    for (start, lower) in [(true, LOSE_LOWER), (false, GAIN_LOWER)] {
        for lower_first in [true, false] {
            for withdraw in [true, false] {
                let what =
                    format!("{lower}, first: {lower_first}, first one withdrawn: {withdraw}");
                let mut db = devices(start);
                let before = commit(&mut db, "CREATE (:Asset {title: 'late asset'})");
                let ((first, changed), second) = if lower_first {
                    ((lower, "Device"), GAIN_UPPER)
                } else {
                    ((GAIN_UPPER, "Asset"), lower)
                };

                let held = Proved::of(&mut db, first, changed);
                db.execute_cypher("CREATE (:Device {title: 'late device'})")
                    .expect("a writer beside the certification");
                let beside = run(&db, second);
                held.conclude(&db, withdraw, changed);
                if beside.is_err() {
                    db.execute_cypher(second)
                        .unwrap_or_else(|e| panic!("{what}: {second}: {e}"));
                }
                await_folded_after(&db, &what);

                let device_is_asset = if lower_first && withdraw {
                    start
                } else {
                    !start
                };
                let asset_is_owner = lower_first || !withdraw;
                let mut assets = vec!["asset", "late asset"];
                if device_is_asset {
                    assets.extend(["device", "late device"]);
                }
                let mut owners = vec!["owner"];
                if asset_is_owner {
                    owners.extend(&assets);
                }
                let all = ["owner", "asset", "late asset", "device", "late device"];
                assert_carriers(&mut db, "Owner", &owners, &all, &what);
                assert_carriers(&mut db, "Asset", &assets, &all, &what);

                let mut assets_then = vec!["asset", "late asset"];
                if start {
                    assets_then.push("device");
                }
                assets_then.sort_unstable();
                for (label, then) in [("Owner", vec!["owner"]), ("Asset", assets_then)] {
                    let as_of =
                        format!("MATCH (n:{label}) RETURN n.title AS t AS OF TIMESTAMP {before}");
                    assert_eq!(titles(&mut db, &as_of), then, "{what}: before both");
                }
                let why = match beside {
                    Ok(rows) => panic!("{what}: admitted beside the first: {rows:?}"),
                    Err(why) => why.to_string(),
                };
                assert!(
                    why.contains(&format!("what :{changed} implies is still being certified")),
                    "{what}: {why}"
                );
            }
        }
    }
}

/// A uniqueness on the label the two changes decide about binds the nodes the
/// outcome gives it: with the losing change withdrawn, the gain over a
/// device holding the title of an owner is refused, and leaves everything as
/// it was. Bug prevented: the gain was proved without the devices, and two
/// owners held the title.
#[test]
fn a_uniqueness_holds_over_the_nodes_an_overlapping_change_decides_about() {
    let mut db = devices(true);
    db.execute_cypher("CREATE CONSTRAINT one_title FOR (n:Owner) REQUIRE n.title IS UNIQUE")
        .expect("constraint");
    db.execute_cypher("CREATE (:Owner {title: 'device'})")
        .expect("a device is no owner yet");

    let held = Proved::of(&mut db, LOSE_LOWER, "Device");
    let beside = run(&db, GAIN_UPPER);
    held.conclude(&db, true, "Device");
    if beside.is_err() {
        let why = refused(&mut db, GAIN_UPPER);
        assert!(why.contains("device") || why.contains("unique"), "{why}");
    }
    await_folded_after(&db, "the refused gain");

    assert_eq!(
        titles(&mut db, "MATCH (n:Owner) RETURN n.title AS t"),
        ["device", "owner"]
    );
    assert!(beside.is_err(), "admitted beside the change it overlaps");
    assert!(schema(&db, "Asset").implies().is_empty());
    db.execute_cypher("CREATE (:Device {title: 'owner'})")
        .expect("the uniqueness does not bind devices");
}

/// Full-text and vector searches of the label answer by the same
/// implications: the devices are found through both once the withdrawn loss
/// and the gain have ended.
#[test]
fn text_and_vector_searches_follow_overlapping_changes() {
    // On disk: a full-text index keeps files.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Owner WITH (title: STRING)",
        "ALTER LABEL Owner SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Asset WITH (title: STRING)",
        "ALTER LABEL Asset SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Device IMPLIES (Asset) WITH (title: STRING)",
        "ALTER LABEL Device SET SCHEMA FLEXIBLE",
        "CREATE TEXT INDEX owner_text ON :Owner(title)",
        r#"CREATE VECTOR INDEX owner_emb ON :Owner(emb) OPTIONS {metric: "l2"}"#,
        "CREATE (:Owner {title: 'red owner', emb: [0.0, 9.0]}), \
         (:Asset {title: 'red asset', emb: [1.0, 1.0]}), \
         (:Device {title: 'red device', emb: [1.0, 0.0]})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let held = Proved::of(&mut db, LOSE_LOWER, "Device");
    let beside = run(&db, GAIN_UPPER);
    held.conclude(&db, true, "Device");
    if beside.is_err() {
        db.execute_cypher(GAIN_UPPER).expect(GAIN_UPPER);
    }
    await_folded_after(&db, "both changes");

    assert_eq!(
        titles(
            &mut db,
            "MATCH (n:Owner) WHERE text_match(n.title, 'red') RETURN n.title AS t"
        ),
        ["red asset", "red device", "red owner"]
    );
    let nearest = "MATCH (n:Owner) WITH n, vector_distance(n.emb, [1.0, 0.0]) AS d \
                   ORDER BY d LIMIT 2 RETURN n.title AS t";
    let plan = db.explain_cypher(nearest).expect("explain");
    assert!(plan.contains("HnswScan("), "not the index path:\n{plan}");
    assert_eq!(titles(&mut db, nearest), ["red asset", "red device"]);
    assert!(beside.is_err(), "admitted beside the change it overlaps");
}

/// A change overlapping one in force whose parts a commit in flight keeps
/// unfolded waits for the fold and is made at its one run, whichever of the
/// two is above.
#[test]
fn an_overlapping_change_waits_for_the_fold_of_the_other() {
    for (start, first, second, assets, owners) in [
        (false, GAIN_LOWER, GAIN_UPPER, 2, 3),
        (false, GAIN_UPPER, GAIN_LOWER, 2, 3),
        (true, LOSE_LOWER, GAIN_UPPER, 1, 2),
    ] {
        let mut db = devices(start);
        let held = Held::under(&db, first);
        let waits = next_fold_wait();
        let changed = std::thread::scope(|scope| {
            let waiting = scope.spawn(|| run(&db, second));
            if waits.recv_timeout(PARKS_WITHIN).is_err() {
                assert!(waiting.is_finished(), "{second}: neither waits nor ends");
                panic!("{second} did not wait: {:?}", waiting.join());
            }
            held.end();
            waiting.join().expect("the statement ends")
        });
        let rows = changed.unwrap_or_else(|e| panic!("{second}: {e}"));
        assert_eq!(rows[0].get("operation"), Some(&Value::Null), "{rows:?}");
        await_folded_after(&db, second);
        assert_eq!(
            [
                count(&mut db, "MATCH (n:Asset) RETURN n"),
                count(&mut db, "MATCH (n:Owner) RETURN n")
            ],
            [assets, owners],
            "{first}, then {second}"
        );
    }
}

/// Two types that share only an unchanged label above them are changed side
/// by side, the second at its first run while the first is still certified.
#[test]
fn independent_changes_under_one_label_do_not_wait_for_each_other() {
    let mut db = Database::open_in_memory().expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Alpha WITH (title: STRING)",
        "CREATE NODE TYPE Beta WITH (title: STRING)",
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
        "CREATE NODE TYPE Errand IMPLIES (Thing) WITH (title: STRING)",
        "CREATE (:Task {title: 'task'}), (:Errand {title: 'errand'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let held = Proved::of(
        &mut db,
        "ALTER NODE TYPE Task SET IMPLIES (Thing, Alpha)",
        "Task",
    );
    let rows = run(&db, "ALTER NODE TYPE Errand SET IMPLIES (Thing, Beta)")
        .expect("it shares nothing with the change of Task");
    assert_eq!(rows[0].get("operation"), Some(&Value::Null), "{rows:?}");
    held.conclude(&db, false, "Task");
    await_folded_after(&db, "both changes");
    for (label, wanted) in [
        ("Alpha", vec!["task"]),
        ("Beta", vec!["errand"]),
        ("Thing", vec!["errand", "task"]),
    ] {
        let scan = format!("MATCH (n:{label}) RETURN n.title AS t");
        assert_eq!(titles(&mut db, &scan), wanted, "{label}");
    }
}

/// A node reaching a label two ways carries it once and stays in it while
/// one of the ways is left: the ways are removed one after the other.
#[test]
fn a_label_reached_two_ways_is_left_with_the_last_of_them() {
    let mut db = devices(false);
    let all = ["owner", "asset", "device"];
    for (change, owners) in [
        (GAIN_UPPER, vec!["owner", "asset"]),
        (
            "ALTER NODE TYPE Device SET IMPLIES (Asset, Owner)",
            vec!["owner", "asset", "device"],
        ),
        (GAIN_LOWER, vec!["owner", "asset", "device"]),
        ("ALTER NODE TYPE Asset SET IMPLIES ()", vec!["owner"]),
    ] {
        db.execute_cypher(change).expect(change);
        await_folded_after(&db, change);
        assert_carriers(&mut db, "Owner", &owners, &all, change);
    }
}

/// `name` declared as it is, implying `implies`.
fn declaration(db: &Database, name: &str, implies: &[&str]) -> LabelDeclaration {
    let mut schema = schema(db, name);
    let expected_revision = schema.schema_revision;
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    LabelDeclaration {
        schema,
        intent: Intent::Change { expected_revision },
    }
}

/// A schema package is held to the changes of others as a statement is, and
/// its own changes go in force together: both implications in one package,
/// refused while another change of one of them is certified and made after
/// it, do not stand in each other's way.
#[test]
fn a_package_changes_both_at_once_and_waits_for_nobody_of_its_own() {
    let mut db = devices(true);
    let held = Proved::of(&mut db, LOSE_LOWER, "Device");
    let upper = SchemaPackage {
        labels: vec![declaration(&db, "Asset", &["Owner"])],
        ..SchemaPackage::default()
    };
    let beside = db.publish_schema(upper);
    held.conclude(&db, true, "Device");
    let why = match beside {
        Ok(published) => panic!("admitted beside the change it overlaps: {published:?}"),
        Err(why) => why.to_string(),
    };
    assert!(why.contains("what :Device implies is still"), "{why}");
    db.execute_cypher(LOSE_LOWER).expect(LOSE_LOWER);
    await_folded_after(&db, LOSE_LOWER);

    let both = SchemaPackage {
        labels: vec![
            declaration(&db, "Device", &["Asset"]),
            declaration(&db, "Asset", &["Owner"]),
        ],
        ..SchemaPackage::default()
    };
    let published = db.publish_schema(both).expect("one change");
    db.await_schema(&published, PARKS_WITHIN).expect("await");
    await_folded_after(&db, "the package");
    let all = ["owner", "asset", "device"];
    assert_carriers(&mut db, "Owner", &all, &all, "the package");
    assert_carriers(&mut db, "Asset", &["asset", "device"], &all, "the package");
}

/// The first declaration of a name a type implied before it was declared is
/// refused, by statement and by package, while a stored node of that type
/// would come to carry a label through it; the refusal names the way that
/// covers the node, and that way does. Bug prevented: the node was counted
/// to `Owner` by its type while neither a scan nor an index of `Owner` had
/// it, and its uniqueness was never checked.
#[test]
fn a_first_declaration_does_not_carry_stored_nodes_into_a_label() {
    let mut db = Database::open_in_memory().expect("open");
    for ddl in [
        "CREATE NODE TYPE Owner WITH (title: STRING)",
        "CREATE NODE TYPE Device IMPLIES (Asset) WITH (title: STRING)",
        "CREATE INDEX owner_title ON :Owner(title)",
        "CREATE (:Owner {title: 'owner'}), (:Device {title: 'device'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let why = refused(
        &mut db,
        "CREATE NODE TYPE Asset IMPLIES (Owner) WITH (title: STRING)",
    );
    assert!(
        why.contains("ALTER NODE TYPE Asset SET IMPLIES (Owner)"),
        "{why}"
    );
    let mut asset = LabelSchema::new_node_id("Asset");
    asset.add_property(PropertyDef::new("title", PropertyType::String));
    asset.set_implies(vec!["Owner".into()]);
    let packaged = db.publish_schema(SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: asset,
            intent: Intent::Ensure,
        }],
        ..SchemaPackage::default()
    });
    assert!(
        matches!(&packaged, Err(why) if why.to_string().contains("ALTER NODE TYPE Asset")),
        "{packaged:?}"
    );
    assert!(
        !db.label_schemas()
            .expect("schemas")
            .iter()
            .any(|s| s.name == "Asset"),
        "nothing of it is in the catalog"
    );

    db.execute_cypher("CREATE NODE TYPE Asset WITH (title: STRING)")
        .expect("a declaration of the name alone");
    db.execute_cypher(GAIN_UPPER).expect(GAIN_UPPER);
    await_folded_after(&db, GAIN_UPPER);
    let all = ["owner", "device"];
    assert_carriers(&mut db, "Owner", &all, &all, "by ALTER");
}

/// The first declaration is accepted where it brings no stored node a label:
/// no node of the implying type is stored, or its nodes carry the label on
/// another way. Nodes written afterwards carry it.
#[test]
fn a_first_declaration_moving_no_stored_node_is_accepted() {
    for (device, stored) in [
        (
            "CREATE NODE TYPE Device IMPLIES (Asset) WITH (title: STRING)",
            false,
        ),
        (
            "CREATE NODE TYPE Device IMPLIES (Asset, Owner) WITH (title: STRING)",
            true,
        ),
    ] {
        let mut db = Database::open_in_memory().expect("open");
        for ddl in [
            "CREATE NODE TYPE Owner WITH (title: STRING)",
            device,
            "CREATE INDEX owner_title ON :Owner(title)",
        ] {
            db.execute_cypher(ddl)
                .unwrap_or_else(|e| panic!("{ddl}: {e}"));
        }
        let mut wanted = vec!["after"];
        if stored {
            db.execute_cypher("CREATE (:Device {title: 'stored'})")
                .expect("node");
            wanted.push("stored");
        }
        db.execute_cypher("CREATE NODE TYPE Asset IMPLIES (Owner) WITH (title: STRING)")
            .unwrap_or_else(|e| panic!("{device}: {e}"));
        db.execute_cypher("CREATE (:Device {title: 'after'})")
            .expect("node");
        assert_carriers(&mut db, "Owner", &wanted, &["after", "stored"], device);
    }
}
