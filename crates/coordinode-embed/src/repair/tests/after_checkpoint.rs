//! Blob payloads and exact vectors are written past the journal, so nothing
//! in it tells of the ones a checkpoint is too old to hold. A repair started
//! by damage elsewhere in their tree must keep them: the damaged block has an
//! exact source in the checkpoint, the newer values have theirs in the tables
//! that survived, and neither may be paid for with the other.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use coordinode_core::graph::blob::{SharingScope, encode_blobref_key};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::{Value, VectorMetric};
use coordinode_query::index::VectorIndexConfig;
use coordinode_storage::blob::{BlobStore, OwnerWrite};

use super::*;
use crate::Database;

/// Vectors the checkpoint holds, one per node.
const VECTORS: i64 = 64;
/// Every such node's vector changes after the checkpoint, the last included.
const CHANGED_EVERY: i64 = 4;
/// Blobs the checkpoint holds, and blobs published after it.
const OLD_BLOBS: u64 = 16;
const NEW_BLOBS: u64 = 8;
/// Those, and one more owner per old blob, of the same content.
const OWNERS: u64 = OLD_BLOBS + NEW_BLOBS + OLD_BLOBS;
/// Large enough to be kept in a blob file beside the table.
const BLOB_BYTES: usize = 8 * 1024;

/// Coordinates enough for a vector to be kept in a blob file.
const WIDE: usize = 512;

/// How the damage is found, which decides the rebuild it gets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Found {
    /// A file of values does not open: the open salvages the tree under its
    /// manifest, names the key range of the table that refers to the file,
    /// and the repair is of that range.
    ByTheOpen,
    /// By the open, with the manifest lost as well, so it cannot say what the
    /// tree held: the repair is of the tree.
    WithoutAManifest,
    /// A block of a table is damaged, which only a full check of the tree
    /// finds: the repair is of the tree.
    ByAFullCheck,
    /// As above, the damaged block being of a file of values.
    ByAFullCheckOfValues,
}

impl Found {
    /// Whether only a full check finds the damage: the open does not.
    fn by_a_full_check(self) -> bool {
        matches!(self, Self::ByAFullCheck | Self::ByAFullCheckOfValues)
    }
}

/// The rows of `part` as stored, but for the engine's own.
fn rows(engine: &StorageEngine, part: Partition) -> BTreeMap<Vec<u8>, Vec<u8>> {
    engine
        .prefix_scan(part, b"")
        .expect("scan")
        .map(|guard| {
            let (key, value) = guard.into_owned().expect("row");
            (key, value.to_vec())
        })
        .collect()
}

/// The files a damage found as `found` is done to, of `part`'s tree under
/// `dir`: its tables, or the files its larger values are in. The store may be
/// open, and a file it removes meanwhile is not one of them.
fn files(dir: &Path, part: Partition, found: Found) -> BTreeSet<PathBuf> {
    let folder = match found {
        Found::ByAFullCheck => "tables",
        Found::ByTheOpen | Found::WithoutAManifest | Found::ByAFullCheckOfValues => "blobs",
    };
    std::fs::read_dir(tree_dir(dir, part).join(folder))
        .expect("the tree's files")
        .map(|entry| entry.expect("entry"))
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.bytes().all(|b| b.is_ascii_digit()) && holds_bytes(entry)
        })
        .map(|entry| entry.path())
        .collect()
}

/// Flip a byte in the last data block of the file at `path`, and for damage
/// an open finds, one in its metadata too. The file is written anew: a
/// checkpoint may share it, and its copy stays whole.
pub(super) fn damage(path: &Path, found: Found) {
    let mut bytes = std::fs::read(path).expect("read the file");
    let archive =
        lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes)).expect("layout");
    let data = archive.toc().section(b"data").expect("data section");
    let mut at = vec![data.pos() + data.len() - 16];
    if !found.by_a_full_check() {
        let meta = archive.toc().section(b"meta").expect("metadata section");
        at.push(meta.pos() + meta.len() / 2);
    }
    for at in at {
        bytes[usize::try_from(at).expect("offset")] ^= 0xFF;
    }
    std::fs::remove_file(path).expect("unlink the shared file");
    std::fs::write(path, &bytes).expect("write the damaged file");
}

/// What a store written, damaged and closed is left with.
struct Damaged {
    dir: TempDir,
    part: Partition,
    /// Every row of the tree before the damage.
    before: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The keys written or rewritten after the checkpoint.
    newer: BTreeSet<Vec<u8>>,
}

/// Close `db`, whose `part` is as acknowledged, and damage the first of
/// `victims` it still has. `at_checkpoint` is what the tree held when the
/// checkpoint was taken.
fn close_and_damage(
    dir: TempDir,
    db: Database,
    part: Partition,
    at_checkpoint: &BTreeMap<Vec<u8>, Vec<u8>>,
    victims: &BTreeSet<PathBuf>,
    found: Found,
) -> Damaged {
    db.persist().expect("persist");
    let before = rows(db.engine(), part);
    let newer: BTreeSet<Vec<u8>> = before
        .iter()
        .filter(|(key, value)| at_checkpoint.get(*key) != Some(*value))
        .map(|(key, _)| key.clone())
        .collect();
    assert!(
        !newer.is_empty(),
        "nothing was written after the checkpoint"
    );
    drop(db);

    let live = files(dir.path(), part, found);
    damage(live.intersection(victims).next().expect("a victim"), found);
    if found == Found::WithoutAManifest {
        lose_manifest(&tree_dir(dir.path(), part));
    }
    Damaged {
        dir,
        part,
        before,
        newer,
    }
}

/// How many coordinates the vectors of a store damaged as `found` have.
fn dimensions(found: Found) -> usize {
    if found == Found::ByAFullCheck {
        3
    } else {
        WIDE
    }
}

/// The vector of node `key`: as created, or as changed after the checkpoint.
fn coordinates(key: i64, changed: bool, dimensions: usize) -> Vec<f32> {
    let mut vector = vec![0.5; dimensions];
    vector[0] = key as f32 + if changed { 1000.0 } else { 0.0 };
    vector
}

/// The nodes of the store at `dir` whose property is not the last vector
/// written to them, read by an ordinary statement.
fn stale_properties(dir: &Path, dimensions: usize) -> Vec<(i64, String)> {
    let mut db = Database::open(dir).expect("open the database");
    (1..=VECTORS)
        .filter_map(|key| {
            let read = db
                .execute_cypher_with_params(
                    "MATCH (n:Item {key: $key}) RETURN n.embedding AS embedding",
                    HashMap::from([("key".to_owned(), Value::Int(key))]),
                )
                .expect("read");
            let expected = coordinates(key, key % CHANGED_EVERY == 0, dimensions);
            match read.as_slice() {
                [row] if row.get("embedding") == Some(&Value::Vector(expected)) => None,
                rows => Some((key, format!("{rows:?}"))),
            }
        })
        .collect()
}

/// A store whose nodes had their vectors indexed, a checkpoint taken, and
/// some of the vectors changed since by ordinary statements. The damage is to
/// what the checkpoint holds too.
fn vectors(found: Found) -> Damaged {
    let part = Partition::VectorF32;
    let dimensions = dimensions(found);
    let dir = TempDir::new().expect("tempdir");
    let mut db = Database::open_with_config(durable_cfg(&dir)).expect("open");
    let params = |key: i64, changed: bool| {
        HashMap::from([
            ("key".to_owned(), Value::Int(key)),
            (
                "vector".to_owned(),
                Value::Vector(coordinates(key, changed, dimensions)),
            ),
        ])
    };
    for key in 1..=VECTORS {
        db.execute_cypher_with_params(
            "CREATE (:Item {key: $key, embedding: $vector})",
            params(key, false),
        )
        .expect("create");
    }
    // Returns once every stored vector is in the index and in the tree.
    db.create_vector_index(
        "item_embedding",
        "Item",
        "embedding",
        VectorIndexConfig {
            dimensions: dimensions as u32,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create index");
    db.engine().force_compaction(part).expect("one table");
    let at_checkpoint = rows(db.engine(), part);
    assert_eq!(at_checkpoint.len() as i64, VECTORS, "the retained vectors");
    // Taken first: the checkpoint adds tables of the engine's own rows.
    let checkpointed = files(dir.path(), part, found);
    db.checkpoint(1).expect("checkpoint");

    for key in (CHANGED_EVERY..=VECTORS).step_by(CHANGED_EVERY as usize) {
        db.execute_cypher_with_params(
            "MATCH (n:Item {key: $key}) SET n.embedding = $vector",
            params(key, true),
        )
        .expect("change");
    }
    // The index follows the commits from a thread of its own.
    let changed = (VECTORS / CHANGED_EVERY) as usize;
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        let now = rows(db.engine(), part);
        let landed = now
            .iter()
            .filter(|(key, value)| at_checkpoint.get(*key) != Some(*value))
            .count();
        if landed == changed {
            break;
        }
        assert!(Instant::now() < until, "{landed} of {changed} retained");
        std::thread::sleep(Duration::from_millis(1));
    }
    close_and_damage(dir, db, part, &at_checkpoint, &checkpointed, found)
}

fn owner(n: u64) -> Vec<u8> {
    encode_blobref_key(NodeId::from_raw(n), 1)
}

/// The bytes of blob `n`, different in every block of them. The owners after
/// the new blobs, one per old blob, hold the old ones' contents: published
/// after the checkpoint, they share the payload generation it holds.
fn content(n: u64) -> Vec<u8> {
    let n = n.checked_sub(OLD_BLOBS + NEW_BLOBS).unwrap_or(n);
    (0..BLOB_BYTES as u64 / 8)
        .flat_map(|i| (n * 1_000_003 + i).to_be_bytes())
        .collect()
}

/// What a store of blobs loses.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Lost {
    /// Payloads the checkpoint holds too.
    Checkpointed,
    /// The first payload published after it, which nothing else holds.
    FirstNew,
}

/// A store holding blobs, a checkpoint of it, and blobs published since.
/// Returned with the key of the payload lost for good, if one is.
fn blobs(lost: Lost, found: Found) -> (Damaged, Option<Vec<u8>>) {
    let part = Partition::Blob;
    let dir = TempDir::new().expect("tempdir");
    let db = Database::open_with_config(durable_cfg(&dir)).expect("open");
    let store = db.blob_store();
    let publish = |n: u64| {
        let put = store
            .put(
                &owner(n),
                SharingScope::STORE,
                &content(n),
                OwnerWrite::Create,
                None,
            )
            .expect("publish");
        assert_eq!(put.shared, usize::from(n >= OLD_BLOBS + NEW_BLOBS));
    };
    (0..OLD_BLOBS).for_each(publish);
    // An upload flushes a table of its own; together, as a compaction leaves
    // them, their table's key range spans contents published later.
    db.engine().force_compaction(part).expect("one table");
    let at_checkpoint = rows(db.engine(), part);
    assert_eq!(at_checkpoint.len() as u64, OLD_BLOBS, "the payloads");
    let checkpointed = files(dir.path(), part, found);
    db.checkpoint(1).expect("checkpoint");
    // The checkpoint left the tree's coverage record in memory: on disk before
    // the uploads, it is not in the table of the first one, whose loss is then
    // of a payload alone.
    db.persist().expect("persist");

    let before = files(dir.path(), part, found);
    publish(OLD_BLOBS);
    let first_new: BTreeSet<PathBuf> = files(dir.path(), part, found)
        .difference(&before)
        .cloned()
        .collect();
    let first_new_key: Vec<Vec<u8>> = rows(db.engine(), part)
        .into_keys()
        .filter(|key| !at_checkpoint.contains_key(key))
        .collect();
    assert_eq!(first_new_key.len(), 1, "one payload was published");
    (OLD_BLOBS + 1..OWNERS).for_each(publish);
    drop(store);

    let (victims, lost_key) = match lost {
        Lost::Checkpointed => (checkpointed, None),
        Lost::FirstNew => {
            assert_eq!(first_new.len(), 1, "an upload flushes a file of its own");
            (first_new, first_new_key.into_iter().next())
        }
    };
    let damaged = close_and_damage(dir, db, part, &at_checkpoint, &victims, found);
    (damaged, lost_key)
}

/// Every key whose stored bytes differ from what was acknowledged, and how.
fn differing(engine: &StorageEngine, damaged: &Damaged) -> Vec<(String, &'static str)> {
    let now = rows(engine, damaged.part);
    let named = |key: &[u8]| {
        let when = if damaged.newer.contains(key) {
            "newer than the checkpoint"
        } else {
            "in the checkpoint"
        };
        format!("{} ({when})", key.escape_ascii())
    };
    let mut differing: Vec<_> = damaged
        .before
        .iter()
        .filter_map(|(key, value)| match now.get(key) {
            None => Some((named(key), "gone")),
            Some(read) if read != value => Some((named(key), "another value")),
            Some(_) => None,
        })
        .collect();
    differing.extend(
        now.keys()
            .filter(|key| !damaged.before.contains_key(*key))
            .map(|key| (named(key), "never written")),
    );
    differing
}

/// The blobs of `engine` that are not read back whole through the store's
/// own read path.
fn unread_blobs(engine: &Arc<StorageEngine>) -> Vec<(u64, String)> {
    let store = BlobStore::direct(Arc::clone(engine), Arc::new(TimestampOracle::new()));
    (0..OWNERS)
        .filter_map(|n| {
            let read = store
                .open(&owner(n))
                .and_then(|reader| reader.map(|reader| reader.chunk(0)).transpose());
            match read {
                Ok(Some(bytes)) if bytes == content(n) => None,
                Ok(Some(_)) => Some((n, "other bytes".to_owned())),
                Ok(None) => Some((n, "no such object".to_owned())),
                Err(e) => Some((n, e.to_string())),
            }
        })
        .collect()
}

/// Repair the damaged store as it is found to need it and read every value,
/// then open it once more and read them again.
fn assert_repair_keeps_every_value(damaged: &Damaged, found: Found) {
    let root = checkpoint_root(damaged.dir.path());
    let engine = open(&damaged.dir);
    let id = engine.tree_id(damaged.part);
    // What the repair is about to answer for: every newer value survived.
    for key in &damaged.newer {
        let read = engine.get(damaged.part, key).expect("read a newer value");
        assert!(
            read.as_deref() == damaged.before.get(key).map(Vec::as_slice),
            "{} was lost before the repair",
            key.escape_ascii()
        );
    }
    let report = match found {
        Found::ByTheOpen => {
            let ranges = engine
                .open_repairs()
                .iter()
                .find(|repair| repair.tree == id && repair.is_lossy())
                .expect("the open lost a block")
                .scoped_ranges()
                .expect("a loss of known ranges");
            assert!(
                damaged
                    .newer
                    .iter()
                    .any(|key| ranges.iter().any(|(min, max)| min <= key && key <= max)),
                "no value newer than the checkpoint lies in what was lost"
            );
            repair_owed_on_open(&engine, &root).expect("repair")
        }
        Found::WithoutAManifest => {
            unreachable!("what such a tree held cannot be proved")
        }
        Found::ByAFullCheck | Found::ByAFullCheckOfValues => {
            assert!(engine.open_repairs().is_empty(), "the tree opened whole");
            verify_and_repair(&engine, &root).expect("repair")
        }
    };
    assert_eq!(report.corrupt_trees, vec![id], "{report:?}");
    let by_range = if found == Found::ByTheOpen {
        vec![id]
    } else {
        Vec::new()
    };
    assert_eq!(report.scoped, by_range, "{report:?}");

    let read = |engine: &Arc<StorageEngine>, when: &str| {
        let differing = differing(engine, damaged);
        assert!(differing.is_empty(), "{when}: {differing:#?}\n{report:?}");
        if damaged.part == Partition::Blob {
            let unread = unread_blobs(engine);
            assert!(unread.is_empty(), "{when}: {unread:?}");
        }
    };
    read(&engine, "after the repair");
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.repaired, vec![id], "{report:?}");
    drop(engine);

    let engine = open(&damaged.dir);
    assert!(engine.open_repairs().is_empty(), "the loss was made good");
    read(&engine, "after a second open");
    drop(engine);
    if damaged.part == Partition::VectorF32 {
        // Last: a database opening its index writes the coordinates again.
        let stale = stale_properties(damaged.dir.path(), dimensions(found));
        assert!(stale.is_empty(), "{stale:?}");
    }
}

/// The lost file held checkpointed vectors, some of nodes that have a newer
/// one: the repair of the range must not put the old coordinates over the new.
#[test]
fn a_range_repair_keeps_the_vectors_changed_since_the_checkpoint() {
    let found = Found::ByTheOpen;
    assert_repair_keeps_every_value(&vectors(found), found);
}

/// As above with the whole tree rebuilt.
#[test]
fn a_full_repair_keeps_the_vectors_changed_since_the_checkpoint() {
    let found = Found::ByAFullCheck;
    assert_repair_keeps_every_value(&vectors(found), found);
}

/// Payload keys are ordered by content hash, so payloads published later lie
/// between those of the damaged table; the repair of the range must keep
/// them.
#[test]
fn a_range_repair_keeps_the_blobs_published_since_the_checkpoint() {
    let found = Found::ByTheOpen;
    assert_repair_keeps_every_value(&blobs(Lost::Checkpointed, found).0, found);
}

/// The open names the range a loss of blobs lies in, and while the pass repairs
/// another tree first, a check finds the blobs' tree damaged as well. It is
/// replaced then, by every payload, and the report says so. Bug prevented: it
/// was replaced by the payloads of the range, and reported as repaired in the
/// range alone.
#[test]
fn a_range_repair_of_blobs_found_damaged_meanwhile_is_of_the_whole_tree() {
    let (damaged, _) = blobs(Lost::Checkpointed, Found::ByTheOpen);
    let root = checkpoint_root(damaged.dir.path());
    let engine = open(&damaged.dir);
    let (first, id) = (
        engine.tree_id(Partition::EdgeProp),
        engine.tree_id(damaged.part),
    );
    engine.owe_rebuild(first).expect("a tree repaired first");
    let mut check = Some(Arc::downgrade(&engine));
    engine.set_rebuilt_hook(Some(Box::new(move || {
        if let Some(engine) = check.take() {
            let engine = engine.upgrade().expect("the engine runs the hook");
            engine.owe_rebuild(id).expect("the check found it");
        }
    })));
    let report = repair_owed_on_open(&engine, &root).expect("repair");
    engine.set_rebuilt_hook(None);

    let differing = differing(&engine, &damaged);
    assert!(differing.is_empty(), "{differing:#?}\n{report:?}");
    assert_eq!(report.repaired, [first, id], "{report:?}");
    assert!(report.scoped.is_empty(), "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    drop(engine);
    let unread = unread_blobs(&open(&damaged.dir));
    assert!(unread.is_empty(), "after a reopen: {unread:?}");
}

/// As above with the whole tree rebuilt.
#[test]
fn a_full_repair_keeps_the_blobs_published_since_the_checkpoint() {
    let found = Found::ByAFullCheck;
    assert_repair_keeps_every_value(&blobs(Lost::Checkpointed, found).0, found);
}

/// Payloads are kept in files of values beside the tables: one that rots is
/// found by the full check, and what it held is taken from the checkpoint.
#[test]
fn a_full_repair_restores_the_blobs_of_a_damaged_file_of_values() {
    let found = Found::ByAFullCheckOfValues;
    assert_repair_keeps_every_value(&blobs(Lost::Checkpointed, found).0, found);
}

/// What a repair is cut with, to tell the cut from a failure of its own.
struct Cut;

/// Cut the repair of the whole tree after the new tree took the old one's
/// place and before the rebuild was discharged: the next open runs it again
/// over the new tree, and every value is there. The process goes on, so this
/// is no loss of power.
fn assert_a_cut_replacement_is_run_again(damaged: &Damaged) {
    let root = checkpoint_root(damaged.dir.path());
    {
        let engine = open(&damaged.dir);
        engine.set_rebuilt_hook(Some(Box::new(|| {
            std::panic::resume_unwind(Box::new(Cut));
        })));
        let cut = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_and_repair(&engine, &root)
        }));
        match cut {
            Err(by) if by.is::<Cut>() => {}
            Err(other) => std::panic::resume_unwind(other),
            Ok(report) => unreachable!("the repair was not cut: {report:?}"),
        }
        engine.set_rebuilt_hook(None);
        let owed = engine.pending_rebuilds().expect("intents");
        assert_eq!(owed, [engine.tree_id(damaged.part)], "the rebuild is owed");
    }
    for when in ["after the cut", "after a second open"] {
        let engine = open(&damaged.dir);
        let report = repair_owed_on_open(&engine, &root).expect("repair");
        assert!(report.is_clean(), "{when}: {report:?}");
        let differing = differing(&engine, damaged);
        assert!(differing.is_empty(), "{when}: {differing:#?}");
        assert!(
            engine.pending_rebuilds().expect("intents").is_empty(),
            "{when}"
        );
    }
}

#[test]
fn a_cut_replacement_of_the_blobs_is_run_again() {
    let (damaged, _) = blobs(Lost::Checkpointed, Found::ByAFullCheck);
    assert_a_cut_replacement_is_run_again(&damaged);
}

#[test]
fn a_cut_replacement_of_the_vectors_is_run_again() {
    assert_a_cut_replacement_is_run_again(&vectors(Found::ByAFullCheck));
}

/// A type is being changed to imply the indexed label and the index has been
/// prepared for it, so the tree holds the vectors of that type's nodes as
/// well. Replaced now, it still does; those of a type the change does not name
/// are nobody's. Bug prevented: only the nodes carrying the label by the facts
/// in force were read, and the index, which has the others in its graph, does
/// not store them again when the change comes into force.
#[test]
fn a_full_repair_keeps_the_vectors_of_a_change_being_certified() {
    use coordinode_query::index::{lifecycle::AFTER_PREPARED, vector_repair::repair_vectors};
    use coordinode_storage::engine::vector_keys::{decode_vector_key, encode_f32_value};
    use std::sync::mpsc::channel;
    const SOON: Duration = Duration::from_secs(30);

    let dir = TempDir::new().expect("tempdir");
    let mut db = Database::open_with_config(durable_cfg(&dir)).expect("open");
    // Of each label's node, its identity and its vector as the tree holds it.
    let mut nodes = Vec::new();
    for (label, vector) in [
        ("Item", [0.1_f32, 1.0, -2.5]),
        ("Task", [0.2, 2.0, -3.5]),
        ("Other", [0.3, 3.0, -4.5]),
    ] {
        for ddl in [
            format!("CREATE NODE TYPE {label} WITH (title: STRING)"),
            format!("ALTER LABEL {label} SET SCHEMA FLEXIBLE"),
        ] {
            db.execute_cypher(&ddl).expect("declare");
        }
        let created = db
            .execute_cypher_with_params(
                &format!("CREATE (n:{label} {{embedding: $vector}}) RETURN id(n) AS id"),
                HashMap::from([("vector".to_owned(), Value::Vector(vector.to_vec()))]),
            )
            .expect("create");
        let Some(Value::Int(id)) = created[0].get("id") else {
            unreachable!("no identity: {created:?}")
        };
        nodes.push((*id as u64, encode_f32_value(&vector)));
    }
    db.create_vector_index(
        "item_embedding",
        "Item",
        "embedding",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create index");
    let engine = db.engine_shared();
    let stored = || -> BTreeMap<u64, Vec<u8>> {
        rows(&engine, Partition::VectorF32)
            .into_iter()
            .map(|(key, value)| (decode_vector_key(&key).expect("a vector's key").2, value))
            .collect()
    };
    let of = |count: usize| -> BTreeMap<u64, Vec<u8>> { nodes[..count].iter().cloned().collect() };
    assert_eq!(stored(), of(1), "by the facts in force");

    // The change is held once the index is prepared for it, undecided.
    let (prepared, prepares) = channel();
    let (decide, deciding) = channel::<()>();
    *AFTER_PREPARED.lock() = Some(Box::new(move || {
        prepared.send(()).unwrap_or_default();
        deciding.recv_timeout(SOON).unwrap_or_default();
    }));
    std::thread::scope(|scope| {
        let altering = scope.spawn(|| {
            db.execute_cypher_shared_with(
                "ALTER NODE TYPE Task SET IMPLIES (Item)",
                None,
                None,
                &crate::db::StatementOptions::default(),
            )
        });
        prepares.recv_timeout(SOON).expect("the index is prepared");
        assert_eq!(stored(), of(2), "prepared for the change");
        let repaired =
            repair_vectors(&engine, crate::repair::NODE_SHARD, None, true).expect("repair");
        assert!(matches!(repaired, Rebuild::Rebuilt { .. }), "{repaired:?}");
        assert_eq!(stored(), of(2), "repaired");
        decide.send(()).expect("the change is held");
        altering
            .join()
            .expect("the ALTER thread")
            .expect("the change comes into force");
    });
    let implied = db
        .execute_cypher("MATCH (n:Item) RETURN id(n) AS id")
        .expect("the nodes of the label");
    assert_eq!(implied.len(), 2, "in force: {implied:?}");
    assert_eq!(stored(), of(2), "in force");
}

/// Every payload but the `lost` one reads as before, and that one is an
/// error, never an absence.
fn assert_the_rest_reads(engine: &StorageEngine, damaged: &Damaged, lost: &[u8], when: &str) {
    for (key, value) in &damaged.before {
        let read = engine.get(damaged.part, key);
        if key == lost {
            assert!(read.is_err(), "{when}: the lost payload: {read:?}");
        } else {
            let read = read.expect("a payload that survived");
            assert!(
                read.as_deref() == Some(value.as_slice()),
                "{when}: {}",
                key.escape_ascii()
            );
        }
    }
}

/// A full check finds the only copy of a payload damaged. The tree is not
/// replaced by one without it: nothing is taken for repaired, and what is
/// left stays, however often the repair is tried.
#[test]
fn a_full_repair_refused_for_a_lost_blob_leaves_the_tree() {
    let (damaged, lost) = blobs(Lost::FirstNew, Found::ByAFullCheckOfValues);
    let lost = lost.expect("the lost payload's key");
    let root = checkpoint_root(damaged.dir.path());
    for when in ["first check", "second check"] {
        let engine = open(&damaged.dir);
        let id = engine.tree_id(damaged.part);
        let report = verify_and_repair(&engine, &root).expect("a refusal is no failure");
        assert_eq!(
            report.refused_trees,
            vec![(id, RebuildRefusal::ContentLost)],
            "{when}: {report:?}"
        );
        assert!(!report.is_clean(), "{when}: {report:?}");
        assert_the_rest_reads(&engine, &damaged, &lost, when);
    }
}

/// An open reads no tree in full, so only the check that found the loss can
/// tell the next one of it. Bug prevented: a database was opened over a store
/// known to have lost a published blob.
#[test]
fn an_open_does_not_forget_a_blob_a_full_check_found_lost() {
    let (damaged, lost) = blobs(Lost::FirstNew, Found::ByAFullCheckOfValues);
    let lost = lost.expect("the lost payload's key");
    {
        let db = Database::open(damaged.dir.path()).expect("nothing is known yet");
        let report = db.verify_and_repair().expect("a refusal is no failure");
        assert!(!report.is_clean(), "{report:?}");
    }
    let id = coordinode_storage::engine::scope::store_tree(damaged.part);
    for when in ["first open", "second open"] {
        let (tree, reason) = refused_open(damaged.dir.path());
        assert_eq!(tree, id.to_string(), "{when}");
        assert_eq!(reason, RebuildRefusal::ContentLost, "{when}");
    }
    let engine = open(&damaged.dir);
    assert_eq!(engine.pending_rebuilds().expect("intents"), [id]);
    assert_the_rest_reads(&engine, &damaged, &lost, "after the opens");
}

/// An update of a node goes on while a repair replaces the tree of vectors.
/// Bug prevented: the repair read the node before the update, the update's
/// vector went to the old tree, and the new one, with the vector before it,
/// took that tree's place.
#[test]
fn a_vector_changed_during_a_full_repair_is_kept() {
    let found = Found::ByAFullCheck;
    let damaged = vectors(found);
    let dimensions = dimensions(found);
    let key = 1;
    let changed = coordinates(key, true, dimensions);
    let encoded = coordinode_storage::engine::vector_keys::encode_f32_value;
    let first = encoded(&coordinates(key, false, dimensions));
    let row = damaged.before.iter().find(|(_, value)| **value == first);
    let row = row.expect("the node's vector").0;
    let mut db = Database::open_with_config(durable_cfg(&damaged.dir)).expect("open");
    let engine = db.engine_shared();
    // Whether the vector is in the tree. The old tree may have its damage at
    // this very row.
    let stored = || {
        let read = engine.get(damaged.part, row);
        matches!(read, Ok(Some(read)) if *read == *encoded(&changed))
    };
    let within = |met: &dyn Fn() -> bool| {
        let until = Instant::now() + Duration::from_secs(30);
        while !met() {
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    };
    let (given, nodes_read) = std::sync::mpsc::channel();
    let (go_on, may_install) = std::sync::mpsc::channel::<()>();
    engine.set_content_given_hook(Some(Box::new(move || {
        given.send(()).expect("the test waits for it");
        may_install
            .recv_timeout(Duration::from_secs(30))
            .expect("told to go on");
    })));
    std::thread::scope(|scope| {
        let repair =
            scope.spawn(|| verify_and_repair(&engine, &checkpoint_root(damaged.dir.path())));
        nodes_read
            .recv_timeout(Duration::from_secs(30))
            .expect("the repair has read the nodes");
        db.execute_cypher_with_params(
            "MATCH (n:Item {key: $key}) SET n.embedding = $vector",
            HashMap::from([
                ("key".to_owned(), Value::Int(key)),
                ("vector".to_owned(), Value::Vector(changed.clone())),
            ]),
        )
        .expect("the commit does not wait for the repair");
        // The two have met once the vector is in the old tree or its write is
        // kept waiting by the repair.
        let met = within(&|| stored() || engine.tree_set_holds_kept_waiting() > 0);
        let into_the_old_tree = stored();
        go_on.send(()).expect("the repair waits");
        let report = repair.join().expect("no panic").expect("repair");
        assert!(met, "the update never met the repair");
        assert!(report.is_clean(), "{report:?}");
        assert!(
            within(&stored),
            "lost; written to the old tree: {into_the_old_tree}"
        );
    });
    engine.set_content_given_hook(None);
    let read = db
        .execute_cypher("MATCH (n:Item {key: 1}) RETURN n.embedding AS embedding")
        .expect("read");
    assert_eq!(read[0].get("embedding"), Some(&Value::Vector(changed)));
}

/// A node goes from one vector to another and back while the index's worker is
/// held before it reads any of it, and the tree is replaced in between, from
/// the node as it was at the other vector. The worker then finds the vector
/// the graph has all along; the tree must end with it too. Bug prevented: the
/// graph having it was taken for the tree having it.
#[test]
fn a_vector_changed_and_changed_back_around_a_full_repair_is_kept() {
    use crate::vector_worker::{AFTER_CLAIM, BEFORE_FOLD};
    const WITHIN: Duration = Duration::from_secs(60);

    let found = Found::ByAFullCheck;
    let damaged = vectors(found);
    let key = 1;
    let of = |changed| coordinates(key, changed, dimensions(found));
    let encoded = |changed| coordinode_storage::engine::vector_keys::encode_f32_value(&of(changed));
    let row = damaged
        .before
        .iter()
        .find(|(_, value)| **value == *encoded(false))
        .expect("the node's vector")
        .0;
    let mut db = Database::open_with_config(durable_cfg(&damaged.dir)).expect("open");
    let engine = db.engine_shared();
    let mut set = |changed: bool| {
        db.execute_cypher_with_params(
            "MATCH (n:Item {key: $key}) SET n.embedding = $vector",
            HashMap::from([
                ("key".to_owned(), Value::Int(key)),
                ("vector".to_owned(), Value::Vector(of(changed))),
            ]),
        )
        .expect("set the vector");
    };

    let (says, taken) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_FOLD.lock() = Some(Box::new(move || {
        says.send(()).expect("the test waits for it");
        assert!(released.recv().is_err());
    }));
    set(true);
    taken
        .recv_timeout(WITHIN)
        .expect("the worker took the change");

    let (given, nodes_read) = std::sync::mpsc::channel();
    let (go_on, may_install) = std::sync::mpsc::channel::<()>();
    engine.set_content_given_hook(Some(Box::new(move || {
        given.send(()).expect("the test waits for it");
        may_install.recv_timeout(WITHIN).expect("told to go on");
    })));
    std::thread::scope(|scope| {
        let repair =
            scope.spawn(|| verify_and_repair(&engine, &checkpoint_root(damaged.dir.path())));
        nodes_read
            .recv_timeout(WITHIN)
            .expect("the repair has read the nodes");
        set(false);
        go_on.send(()).expect("the repair waits");
        let report = repair.join().expect("no panic").expect("repair");
        assert!(report.is_clean(), "{report:?}");
        assert_eq!(report.repaired, [engine.tree_id(damaged.part)]);
    });
    engine.set_content_given_hook(None);
    let stored = || {
        let read = engine.get(damaged.part, row).expect("read the row");
        read.expect("the node's vector").to_vec()
    };
    assert!(
        stored() == *encoded(true),
        "the repair took another vector than the one the node had"
    );

    // Every commit so far is at or below this cut.
    let cut = engine.complete_cut().expect("a complete cut");
    let (says, claimed) = std::sync::mpsc::channel();
    *AFTER_CLAIM.lock() = Some(Box::new(move |upto| {
        if upto >= cut {
            // Nobody listens once the test has its answer.
            says.send(()).ok();
        }
    }));
    drop(release);
    claimed
        .recv_timeout(WITHIN)
        .expect("the index caught up with the commits");
    assert!(
        stored() == *encoded(false),
        "the tree is left with the vector the node no longer has"
    );
}

/// The lost payload is newer than the checkpoint and nothing else holds it:
/// a database over the store is refused for its tree at every open, the loss
/// stays owed, and every other payload stays as it was.
fn assert_a_lost_blob_is_refused(found: Found) {
    let (damaged, lost) = blobs(Lost::FirstNew, found);
    let lost = lost.expect("the lost payload's key");
    let mut survived = damaged.before.clone();
    survived.remove(&lost).expect("it was stored");
    let root = checkpoint_root(damaged.dir.path());
    let id = coordinode_storage::engine::scope::store_tree(damaged.part);
    for nth in 0..2 {
        let (tree, reason) = refused_open(damaged.dir.path());
        assert_eq!(tree, id.to_string(), "open {nth}: {reason}");

        let engine = open(&damaged.dir);
        let owed = engine
            .open_repairs()
            .iter()
            .find(|repair| repair.tree == id && repair.is_lossy())
            .expect("the loss is still owed");
        // Which of the two repairs is refused: of the range the payload was
        // lost from, or of a tree nothing more is known of.
        let within = owed
            .scoped_ranges()
            .map(|ranges| ranges.iter().any(|(min, max)| *min <= lost && lost <= *max));
        let expected = (found == Found::ByTheOpen).then_some(true);
        assert_eq!(within, expected, "open {nth}: {:?}", owed.report);
        let report = repair_owed_on_open(&engine, &root).expect("repair");
        assert!(
            rows(&engine, damaged.part) == survived,
            "open {nth}: {:#?}\n{report:?}",
            differing(&engine, &damaged)
        );
        assert_eq!(
            report
                .refused_trees
                .iter()
                .map(|(tree, _)| *tree)
                .collect::<Vec<_>>(),
            vec![id],
            "open {nth}: {report:?}"
        );
        assert!(!report.is_clean(), "open {nth}: {report:?}");
    }
}

/// The open knows which keys the lost payload was among: a rebuild of that
/// range from the checkpoint would pass over it in silence.
#[test]
fn a_blob_lost_after_the_checkpoint_is_refused() {
    assert_a_lost_blob_is_refused(Found::ByTheOpen);
}

/// The open does not know what was lost: a rebuild of the tree from the
/// checkpoint would take the payloads that survived as well.
#[test]
fn a_blob_lost_after_the_checkpoint_is_refused_and_the_others_stay() {
    assert_a_lost_blob_is_refused(Found::WithoutAManifest);
}
