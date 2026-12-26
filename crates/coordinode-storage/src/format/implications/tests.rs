use std::path::{Path, PathBuf};

use coordinode_core::schema::definition::{
    LabelSchema, PlacementPolicy, encode_label_current_revision_key, encode_label_schema_key,
};
use coordinode_core::schema::label_id::{
    BindingState, ImplicationState, LabelBinding, LabelId, implied_by_key,
};

use super::DeclaredImplications;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, SyncMethod, Tier};
use crate::engine::core::{Deployment, StorageEngine};
use crate::engine::partition::Partition;
use crate::error::StorageError;
use crate::format::{MARKER_FILE, MarkerLayout, marker_layout};
use crate::oplog::{OplogEntry, OplogOp, SegmentWriter};

fn config(dir: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// Every file and directory under `dir`, relative path and bytes (none for a
/// directory), sorted.
fn snapshot_tree(dir: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        for entry in std::fs::read_dir(dir).expect("list") {
            let path = entry.expect("entry").path();
            let relative = path.strip_prefix(root).expect("inside").to_path_buf();
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(&path).expect("read"))));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// The marker exactly as a release keeping no records of implications
/// writes it.
fn mark_without_implications(dir: &Path) {
    let text = format!(
        "{}\nrecord-revisions\ntemporal-timeline\n",
        coordinode_core::version::engine_format_version()
    );
    std::fs::write(dir.join(MARKER_FILE), text).expect("marker");
}

const TASK: u32 = 10;
const THING: u32 = 11;

fn id(raw: u32) -> LabelId {
    LabelId::new(raw).expect("an id")
}

fn binding(name: &str, raw: u32, revision: u64, state: BindingState) -> (Vec<u8>, Vec<u8>) {
    let binding = LabelBinding {
        id: id(raw),
        revision,
        state,
    };
    (
        encode_label_current_revision_key(name),
        binding.encode().to_vec(),
    )
}

fn body(name: &str, raw: u32, implies: &[&str]) -> (Vec<u8>, Vec<u8>) {
    let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    (
        encode_label_schema_key(id(raw), schema.schema_revision),
        schema.to_msgpack().expect("encode"),
    )
}

/// `Task IMPLIES Thing` as such a release stores it: both names bound, the definition
/// in force, and nothing under `Thing`.
fn unrecorded() -> Vec<(Vec<u8>, Vec<u8>)> {
    vec![
        binding("Thing", THING, 0, BindingState::Implicit),
        body("Task", TASK, &["Thing"]),
        binding("Task", TASK, 1, BindingState::Declared),
    ]
}

/// The record that belongs to [`unrecorded`].
fn record() -> (Vec<u8>, Vec<u8>) {
    (
        implied_by_key(id(THING), id(TASK)).to_vec(),
        ImplicationState::Active.encode(),
    )
}

fn put_all(engine: &StorageEngine, rows: &[(Vec<u8>, Vec<u8>)]) {
    for (key, value) in rows {
        engine.put(Partition::Schema, key, value).expect("put");
    }
    engine.persist().expect("persist");
}

/// Opening `dir` is refused for `Task IMPLIES Thing` found in a place whose
/// name holds `place`, and leaves every file, directory name and byte as it
/// was.
fn assert_refused_unchanged(dir: &Path, place: &str) {
    let before = snapshot_tree(dir);
    match Deployment::open(&config(dir)) {
        Err(StorageError::ImplicationUnrecorded {
            place: found,
            label,
            implied,
            ..
        }) => {
            assert_eq!((label.as_str(), implied.as_str()), ("Task", "Thing"));
            assert!(found.contains(place), "{found}");
        }
        Err(other) => panic!("refused for another reason: {other}"),
        Ok(_) => panic!("a store without the record opened"),
    }
    assert_eq!(
        before,
        snapshot_tree(dir),
        "the refused open changed the directory"
    );
}

/// A store so written that declares an implication is refused, by the open and by
/// the check that only reads, and nothing of it changes. Bug prevented: this
/// release opened it, found no type implying the label, and accepted a
/// definition of it the type contradicts.
#[test]
fn a_store_declaring_an_implication_without_its_record_is_refused_unchanged() {
    let dir = tempfile::tempdir().expect("tempdir");
    put_all(
        &StorageEngine::open(&config(dir.path())).expect("open"),
        &unrecorded(),
    );
    mark_without_implications(dir.path());
    assert!(matches!(
        crate::format::check_store(&config(dir.path())),
        Err(StorageError::ImplicationUnrecorded { .. })
    ));
    assert_refused_unchanged(dir.path(), "schema tree");
}

/// The same in a namespace the store does not open bound to.
#[test]
fn an_unrecorded_implication_of_another_namespace_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let second = {
        let deployment = Deployment::open(&config(dir.path())).expect("open");
        let second = deployment.create_namespace("second").expect("namespace");
        put_all(&deployment.engine(second).expect("engine"), &unrecorded());
        second
    };
    mark_without_implications(dir.path());
    assert_refused_unchanged(dir.path(), &format!("namespace {second}"));
}

/// A store so marked that declares no implication, and one whose implication is
/// recorded, open, and the marker then says so: the next open reads neither
/// the trees nor the log for it.
#[test]
fn a_store_with_nothing_unrecorded_opens_and_is_certified() {
    let whole: Vec<_> = unrecorded().into_iter().chain([record()]).collect();
    let plain = vec![
        body("Task", TASK, &[]),
        binding("Task", TASK, 1, BindingState::Declared),
    ];
    for rows in [plain, whole] {
        let dir = tempfile::tempdir().expect("tempdir");
        put_all(
            &StorageEngine::open(&config(dir.path())).expect("open"),
            &rows,
        );
        mark_without_implications(dir.path());
        drop(Deployment::open(&config(dir.path())).expect("opens"));
        assert_eq!(
            marker_layout(dir.path()).expect("marker"),
            Some(MarkerLayout::TimelineAndImplications)
        );
    }
}

/// Write `units` as the records of shard 0's log at `dir`, each naming its
/// namespace first.
fn write_log(dir: &Path, namespace: u64, units: Vec<Vec<OplogOp>>) {
    let path = dir
        .join("oplog")
        .join("0")
        .join(format!("oplog-{:020}.bin", 1));
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    let mut writer = SegmentWriter::create(&path, 0, 1, SyncMethod::Full).expect("create");
    for (index, unit) in (1..).zip(units) {
        let mut ops = vec![OplogOp::Namespace { id: namespace }];
        ops.extend(unit);
        writer
            .append(&OplogEntry {
                ts: 1000 + index,
                term: 1,
                index,
                shard: 0,
                ops,
                is_migration: false,
                pre_images: None,
            })
            .expect("append");
    }
    writer.seal().expect("seal");
}

fn inserts(rows: Vec<(Vec<u8>, Vec<u8>)>) -> Vec<OplogOp> {
    rows.into_iter()
        .map(|(key, value)| OplogOp::Insert {
            partition: crate::placement::partition_wire_tag(Partition::Schema),
            key,
            value,
        })
        .collect()
}

/// A definition only the retained log holds is judged where the log puts it:
/// without its record the store is refused, though its trees hold nothing of
/// it; with the record in the same entry it opens. Bug prevented: a log a
/// member catches up from carrying the old catalog past an open that read
/// only the trees.
#[test]
fn a_definition_only_the_retained_log_holds_is_judged() {
    let store = |units: &dyn Fn() -> Vec<Vec<OplogOp>>| {
        let dir = tempfile::tempdir().expect("tempdir");
        let namespace = {
            let engine = StorageEngine::open(&config(dir.path())).expect("open");
            engine.persist().expect("persist");
            engine.namespace().as_raw()
        };
        write_log(dir.path(), namespace, units());
        mark_without_implications(dir.path());
        dir
    };
    let dir = store(&|| vec![inserts(unrecorded())]);
    assert_refused_unchanged(dir.path(), "entry 1 of log shard 0");

    // Taken back by a later entry: the entry is still one of the log's.
    let dir = store(&|| {
        let (key, _) = binding("Task", TASK, 1, BindingState::Declared);
        vec![
            inserts(unrecorded()),
            vec![OplogOp::Delete {
                partition: crate::placement::partition_wire_tag(Partition::Schema),
                key,
            }],
        ]
    });
    assert_refused_unchanged(dir.path(), "entry 1 of log shard 0");

    // The record is taken away by an entry that publishes nothing.
    let whole = || unrecorded().into_iter().chain([record()]).collect();
    let dir = store(&|| {
        vec![
            inserts(whole()),
            vec![OplogOp::Delete {
                partition: crate::placement::partition_wire_tag(Partition::Schema),
                key: record().0,
            }],
        ]
    });
    assert_refused_unchanged(dir.path(), "retained log");

    let dir = store(&|| vec![inserts(whole())]);
    let found = super::find_unrecorded_implication(&config(dir.path())).expect("read");
    assert_eq!(found, None);
}

fn declared(rows: &[(Vec<u8>, Vec<u8>)]) -> DeclaredImplications {
    let mut declared = DeclaredImplications::default();
    for (key, value) in rows {
        declared.put(key, value).expect("a schema record");
    }
    declared
}

/// What counts as a record: the one under the identity the implied name has
/// now. An older revision of a definition, a dropped type and a record of
/// another type or of an identity the name lost are told apart, in whatever
/// order the records are read.
#[test]
fn only_the_definition_in_force_and_the_live_identity_count() {
    let mut whole: Vec<_> = unrecorded().into_iter().chain([record()]).collect();
    assert_eq!(declared(&whole).unrecorded(), None);
    whole.reverse();
    assert_eq!(declared(&whole).unrecorded(), None);

    let found = declared(&unrecorded()).unrecorded().expect("unrecorded");
    assert_eq!(
        (found.label.as_str(), found.implied.as_str()),
        ("Task", "Thing")
    );

    // The name goes over to another identity: the record is of the old one.
    whole.push(binding("Thing", 12, 0, BindingState::Implicit));
    assert!(declared(&whole).unrecorded().is_some());

    // The implied name is bound to nothing.
    let unbound = &unrecorded()[1..];
    assert!(declared(unbound).unrecorded().is_some());

    // The type was dropped, or a later revision implies nothing.
    let mut dropped = unrecorded();
    dropped.push(binding("Task", TASK, 1, BindingState::Retired));
    assert_eq!(declared(&dropped).unrecorded(), None);
    let mut relaxed = unrecorded();
    let (_, plain) = body("Task", TASK, &[]);
    relaxed.push((encode_label_schema_key(id(TASK), 2), plain));
    relaxed.push(binding("Task", TASK, 2, BindingState::Declared));
    assert_eq!(declared(&relaxed).unrecorded(), None);

    // Records of other kinds say nothing.
    assert_eq!(
        DeclaredImplications::bytes_to_put(b"schema:label:User", b"{}").expect("passed over"),
        None
    );
    assert_eq!(
        declared(&[(b"schema:label:User".to_vec(), b"{}".to_vec())]).unrecorded(),
        None
    );
}

/// Of a definition only what it implies is kept, never more than was asked
/// for beforehand; of one that implies nothing, nothing, and it takes away
/// what an earlier body at its key implied.
#[test]
fn only_the_implications_of_a_definition_are_kept() {
    let mut catalog = DeclaredImplications::default();
    let mut put = |(key, value): (Vec<u8>, Vec<u8>)| {
        let most = DeclaredImplications::bytes_to_put(&key, &value)
            .expect("a definition")
            .expect("one that is read");
        let kept = catalog.put(&key, &value).expect("a definition");
        assert!(kept <= most, "kept {kept} of {most}");
        (kept, catalog.facts.len())
    };
    assert_eq!(put(body("Task", TASK, &[])), (0, 0));
    let (kept, facts) = put(body("Task", TASK, &["Thing"]));
    assert!(kept > 0);
    assert_eq!(facts, 1);
    assert_eq!(put(body("Task", TASK, &[])), (0, 0));
}

/// A record that is not what its key says is a failure to read the catalog,
/// never a catalog without implications.
#[test]
fn an_undecodable_record_is_an_error() {
    let mut catalog = DeclaredImplications::default();
    let (definition, _) = body("Task", TASK, &[]);
    let (name, _) = binding("Task", TASK, 1, BindingState::Declared);
    let mut torn = record().0;
    torn.pop();
    for key in [definition, name, torn] {
        assert!(
            matches!(
                catalog.put(&key, b"\xc1"),
                Err(StorageError::Serialization(_))
            ),
            "{key:?}"
        );
    }
}
