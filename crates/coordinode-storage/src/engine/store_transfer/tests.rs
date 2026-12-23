use std::io::Read;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;

fn open(dir: &Path) -> StorageEngine {
    StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open")
}

/// One partition's rows, key and value.
type Rows = Vec<(Vec<u8>, Vec<u8>)>;

/// Every replicated partition's rows, as the receiver's install reads them.
fn rows(engine: &StorageEngine) -> Vec<(Partition, Rows)> {
    Partition::all()
        .iter()
        .copied()
        .filter(|p| *p != Partition::Raft)
        .map(|p| (p, engine.replicated_rows(p).expect("rows")))
        .collect()
}

fn stream(transfer: &mut StoreTransfer) -> Vec<u8> {
    let mut bytes = Vec::new();
    transfer.read_to_end(&mut bytes).expect("read the transfer");
    bytes
}

/// A store with flushed rows, rows still in the memtable, merge operands, a
/// range delete and a value large enough to live in a blob file.
fn populated(engine: &StorageEngine) {
    for i in 0..200u32 {
        engine
            .put(Partition::Node, format!("node:1:{i:05}").as_bytes(), b"v")
            .expect("put");
    }
    engine
        .merge(
            Partition::Counter,
            b"counter:degree:1",
            &crate::engine::merge::encode_counter_delta(3),
        )
        .expect("merge");
    engine
        .put(Partition::Blob, b"blob:1", &vec![7u8; 64 * 1024])
        .expect("blob");
    engine.persist().expect("persist");
    for i in 200..260u32 {
        engine
            .put(Partition::Node, format!("node:1:{i:05}").as_bytes(), b"w")
            .expect("put");
    }
    engine
        .remove_range(Partition::Node, b"node:1:00010", b"node:1:00020")
        .expect("remove range");
    engine
        .merge(
            Partition::Counter,
            b"counter:degree:1",
            &crate::engine::merge::encode_counter_delta(4),
        )
        .expect("merge");
}

/// The received store reads as the source did at the pin, partition by
/// partition, whether a row came from a pinned file or a pinned memtable, and
/// the stream is exactly as long as it said.
#[test]
fn a_received_store_reads_as_the_source_at_the_pin() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let expected = rows(&source);

    let mut transfer = source.pin_store().expect("pin");
    let bytes = stream(&mut transfer);
    assert_eq!(bytes.len() as u64, transfer.len());

    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let received = receive_store(&mut bytes.as_slice(), &dir).expect("receive");
    assert!(received.positions().is_empty());
    let copy = StorageEngine::open_checkpoint(received.dir()).expect("open the received store");
    assert_eq!(rows(&copy), expected);
    drop(copy);
    drop(received);
    assert!(!dir.exists(), "the received store goes when dropped");
}

/// The bytes counted of a partition are those of the rows an install writes,
/// the closure ledger's among them and the node's own records not; measuring
/// a received store lowers a tree's size to them and never raises it.
#[test]
fn a_received_store_measures_the_rows_an_install_writes() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    // Versions the last one replaces: received, not installed.
    for round in 0..20u32 {
        let value = vec![round as u8; 4096];
        source
            .put(Partition::Node, b"node:1:00000", &value)
            .expect("put");
    }
    for (partition, rows) in rows(&source) {
        let bytes: usize = rows.iter().map(|(k, v)| k.len() + v.len()).sum();
        let counted = source.replicated_bytes(partition).expect("bytes");
        assert_eq!(counted, bytes as u64, "{partition:?}");
    }

    let sent = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let mut received = receive_store(&mut sent.as_slice(), &dir).expect("receive");
    let before = received.sizes().to_vec();
    received.measure_rows().expect("measure");
    let node = source.tree_id(Partition::Node);
    let of = |sizes: &[(TreeId, u64)]| {
        let found = sizes.iter().find(|(tree, _)| *tree == node);
        found.expect("the node tree").1
    };
    assert!(
        received
            .sizes()
            .iter()
            .zip(&before)
            .all(|(now, was)| now.0 == was.0 && now.1 <= was.1),
        "never more than was received"
    );
    assert_eq!(
        of(received.sizes()),
        source.replicated_bytes(Partition::Node).expect("bytes")
    );
    assert!(of(received.sizes()) < of(&before), "the old versions go");
}

/// A `STORAGE COLUMNAR` table travels as it stood at the pin, the rows its
/// memtable still held included, with no flush taken to pin it.
#[cfg(feature = "columnar")]
#[test]
fn a_columnar_table_travels_with_rows_still_in_its_memtable() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    source
        .columnar_insert(
            "Trade",
            b"row:1".to_vec(),
            b"flushed".to_vec(),
            source.next_seqno(),
        )
        .expect("insert");
    source.flush_columnar_table("Trade").expect("flush");
    source
        .columnar_insert(
            "Trade",
            b"row:2".to_vec(),
            b"unflushed".to_vec(),
            source.next_seqno(),
        )
        .expect("insert");
    let expected = vec![
        (b"row:1".to_vec(), b"flushed".to_vec()),
        (b"row:2".to_vec(), b"unflushed".to_vec()),
    ];
    assert_eq!(
        source.columnar_scan("Trade", u64::MAX).expect("scan"),
        expected
    );

    let flushes = source.memtable_flushes();
    let mut transfer = source.pin_store().expect("pin");
    assert_eq!(
        source.memtable_flushes(),
        flushes,
        "the pin flushed a memtable"
    );
    let bytes = stream(&mut transfer);

    let target = tempfile::tempdir().expect("tempdir");
    let received =
        receive_store(&mut bytes.as_slice(), &target.path().join("received")).expect("receive");
    let copy = StorageEngine::open_checkpoint(received.dir()).expect("open the received store");
    assert_eq!(
        copy.columnar_scan("Trade", u64::MAX).expect("scan"),
        expected
    );
}

/// A pin keeps what it pinned: writes and compactions after it change the
/// source, never the stream.
#[test]
fn a_transfer_holds_the_store_as_it_was_pinned() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let expected = rows(&source);
    let mut transfer = source.pin_store().expect("pin");

    for i in 0..100u32 {
        source
            .put(
                Partition::Node,
                format!("node:1:{i:05}").as_bytes(),
                b"later",
            )
            .expect("put");
    }
    source.persist().expect("persist");
    source.major_compact(Partition::Node).expect("compact");
    source.major_compact(Partition::Counter).expect("compact");

    let bytes = stream(&mut transfer);
    let target = tempfile::tempdir().expect("tempdir");
    let received = receive_store(&mut bytes.as_slice(), &target.path().join("r")).expect("receive");
    let copy = StorageEngine::open_checkpoint(received.dir()).expect("open");
    assert_eq!(rows(&copy), expected);
}

/// A stream damaged in transit installs nothing: a flipped byte fails the
/// checksum, a cut one ends early, and trailing bytes are refused. Each
/// leaves no directory behind.
#[test]
fn a_damaged_stream_is_refused_and_leaves_nothing() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let bytes = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");

    let mut flipped = bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0x40;
    let mut cut = bytes.clone();
    cut.truncate(bytes.len() - 3);
    let mut trailing = bytes.clone();
    trailing.push(0);

    for (name, damaged) in [("flipped", flipped), ("cut", cut), ("trailing", trailing)] {
        let dir = target.path().join(name);
        let err = receive_store(&mut damaged.as_slice(), &dir).expect_err(name);
        assert!(
            matches!(err, StorageError::Serialization(_)),
            "{name}: {err}"
        );
        assert!(!dir.exists(), "{name}: the directory is removed");
    }
}

/// A table name in the stream places files under the received directory
/// only: one that names another place is refused.
#[test]
fn a_table_name_cannot_leave_the_received_directory() {
    let ns = "ns/0000000000000001/";
    for id in ["", "..", ".", "a/b", "a\\b"] {
        let name = format!("{ns}tables/{id}");
        assert!(TreeName::decode(&name).is_err(), "{name}");
    }
    // A table named without its namespace, as before tables had one, or
    // under a name that is no namespace's, is refused too.
    for name in ["tables/t1", "ns/1/tables/t1", "ns//tables/t1"] {
        assert!(TreeName::decode(name).is_err(), "{name}");
    }
    assert!(
        TreeName::decode("system/raft").is_err(),
        "the Raft partition never travels"
    );
    let table = TreeName::Table(NamespaceId::from_raw(1), "t1".into());
    assert_eq!(table.encode(), format!("{ns}tables/t1"));
    assert_eq!(TreeName::decode(&table.encode()).expect("table"), table);
    let node = crate::engine::scope::store_tree(Partition::Node);
    assert_eq!(
        TreeName::decode(&node.name()).expect("partition"),
        TreeName::Partition(node)
    );
}

/// A stream naming its partitions without their set, as a copy made before
/// trees had sets did, is refused at its first tree: nothing of it is
/// written and the directory it was received into is removed.
#[test]
fn a_stream_naming_bare_partitions_is_refused_before_anything_lands() {
    for name in ["node", "schema", "registry"] {
        assert!(TreeName::decode(name).is_err(), "{name}");
    }
    let mut stream = Vec::new();
    stream.extend_from_slice(&MAGIC);
    stream.push(VERSION);
    stream.extend_from_slice(&1u32.to_le_bytes());
    stream.extend_from_slice(&4u16.to_le_bytes());
    stream.extend_from_slice(b"node");
    let root = tempfile::tempdir().expect("tempdir");
    let dir = root.path().join("received");
    let err = receive_store(&mut stream.as_slice(), &dir).expect_err("a bare partition name");
    assert!(
        matches!(&err, StorageError::Serialization(m) if m.contains("tree name")),
        "{err}"
    );
    assert!(!dir.exists(), "nothing of the stream is left");
}
