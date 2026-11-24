use super::*;

fn version<'a>(key: &'a [u8], value: &'a [u8], seqno: u64) -> StoredVersion<'a> {
    StoredVersion {
        key,
        value,
        seqno,
        operand: false,
    }
}

fn split(stored: &[u8]) -> (&[u8], u64) {
    let (payload, stamp) = stored.split_at(stored.len() - 8);
    (
        payload,
        u64::from_le_bytes(stamp.try_into().expect("eight bytes")),
    )
}

/// A version the journal holds the write of, at its timestamp with its key
/// and bytes, keeps that commit; any other version, whatever its sequence
/// number or the bytes it ends in, gets the unknown revision, its payload
/// byte for byte.
#[test]
fn a_version_keeps_only_the_commit_the_journal_proves() {
    let mut known = Writes::new();
    known.insert(
        (Partition::Node, b"node:1".to_vec(), 70, Written::Value),
        b"v".to_vec(),
    );

    let proved = stamped(Partition::Node, version(b"node:1", b"v", 70), &known);
    assert_eq!(split(&proved), (&b"v"[..], 70));

    // Another value at that timestamp, the same value at another one.
    for (value, seqno) in [(&b"w"[..], 70), (&b"v"[..], 71)] {
        let stored = stamped(Partition::Node, version(b"node:1", value, seqno), &known);
        assert_eq!(split(&stored), (value, UNKNOWN));
    }

    // An installed row at a sequence number of its own, its last eight
    // bytes anything: its payload kept whole, its revision unknown.
    let long = b"a long payload ending in eight bytes 12345678";
    let stored = stamped(Partition::Schema, version(b"schema:x", long, 9_000), &known);
    assert_eq!(split(&stored), (&long[..], UNKNOWN));

    // A settled row: no commit is ever at zero.
    let mut settled = Writes::new();
    settled.insert(
        (Partition::Node, b"node:2".to_vec(), 0, Written::Value),
        b"v".to_vec(),
    );
    let stored = stamped(Partition::Node, version(b"node:2", b"v", 0), &settled);
    assert_eq!(split(&stored), (&b"v"[..], UNKNOWN));
}

fn config(store: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        store,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn open_tree(store: &Path) -> lsm_tree::AnyTree {
    config(store)
        .tree_config_at(
            Partition::Node,
            Path::new("node"),
            lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::new(
                100,
            )),
            None,
        )
        .open()
        .expect("open")
}

/// A store with a 0.10.1 node tree at its top: one value, unstamped.
fn store_with_a_tree() -> tempfile::TempDir {
    use lsm_tree::AbstractTree as _;
    let dir = tempfile::tempdir().expect("tempdir");
    let tree = open_tree(dir.path());
    tree.insert("node:1", "value", 7);
    let lock = tree.get_flush_lock();
    tree.rotate_memtable();
    tree.flush(&lock, 0).expect("flush");
    dir
}

/// The value of `node:1` the store's node tree holds, as stored.
fn stored_value(store: &Path) -> Vec<u8> {
    use lsm_tree::AbstractTree as _;
    open_tree(store)
        .get("node:1", u64::MAX)
        .expect("read")
        .expect("there")
        .to_vec()
}

/// A run cut short after the written tree is in place, before or after it
/// is recorded, ends on the next run with the tree stamped once, byte for
/// byte what an uncut run leaves, and nothing aside.
#[test]
fn a_run_cut_short_anywhere_stamps_each_value_once() {
    let clean = store_with_a_tree();
    let backup = Backup::new(clean.path(), "run1");
    stamp_tree(
        clean.path(),
        &config(clean.path()),
        Partition::Node,
        &Writes::new(),
        &backup,
    )
    .expect("an uncut run");
    let expected = stored_value(clean.path());
    assert_eq!(split(&expected), (&b"value"[..], UNKNOWN));

    for at in [Cut::AfterRenames, Cut::AfterRecord] {
        let store = store_with_a_tree();
        let backup = Backup::new(store.path(), "run1");
        CUT.with(|cut| cut.set(Some(at)));
        stamp_tree(
            store.path(),
            &config(store.path()),
            Partition::Node,
            &Writes::new(),
            &backup,
        )
        .expect_err("cut short");
        // The next run sees what a restart there sees.
        for part in pending(store.path()).expect("pending") {
            stamp_tree(
                store.path(),
                &config(store.path()),
                part,
                &Writes::new(),
                &backup,
            )
            .expect("the run goes on");
        }
        assert_eq!(stored_value(store.path()), expected, "{at:?}");
        assert!(pending(store.path()).expect("pending").is_empty(), "{at:?}");
        assert!(
            !store.path().join("node.replaced").exists(),
            "{at:?}: the old tree is gone"
        );
    }
}

/// A unit frame putting `value` at `key` of the node partition at `commit`.
fn unit(key: &[u8], value: &[u8], commit: u64) -> Vec<u8> {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    coordinode_core::txn::frame::encode_unit(
        &coordinode_core::txn::proposal::in_namespace(
            crate::test_support::NAMESPACE,
            [Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: value.to_vec(),
            }],
        ),
        coordinode_core::txn::timestamp::Timestamp::from_raw(commit),
    )
    .expect("encode")
}

/// Each write is known at the commit its own unit names, not at the
/// timestamp of the log entry carrying several units; an operation that is
/// not a put or a merge proves nothing; and the journal of a checkpoint
/// inside the store is not this store's history.
#[test]
fn each_write_is_known_at_its_own_units_commit() {
    use coordinode_storage::oplog::{OplogEntry, OplogOp};
    let dir = tempfile::tempdir().expect("tempdir");
    let store = dir.path();
    let deleted = coordinode_core::txn::frame::encode_unit(
        &coordinode_core::txn::proposal::in_namespace(
            crate::test_support::NAMESPACE,
            [coordinode_core::txn::proposal::Mutation::Delete {
                partition: coordinode_core::txn::proposal::PartitionId::Node,
                key: b"node:d".to_vec(),
            }],
        ),
        coordinode_core::txn::timestamp::Timestamp::from_raw(650),
    )
    .expect("encode");
    // Two units in one entry, the entry stamped with the later commit.
    let entry = OplogEntry {
        ts: 600,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![
            OplogOp::Unit {
                frame: unit(b"node:a", b"x", 500),
            },
            OplogOp::Unit {
                frame: unit(b"node:b", b"y", 600),
            },
            OplogOp::Unit { frame: deleted },
        ],
        is_migration: false,
        pre_images: None,
    };
    crate::test_support::write_segment(
        &store.join("oplog/0/oplog-00000000000000000001.bin"),
        &[entry],
        true,
    );
    let checkpoint = store.join("checkpoints/ckpt-1");
    std::fs::create_dir_all(&checkpoint).expect("dir");
    std::fs::write(
        checkpoint.join(coordinode_storage::format::MARKER_FILE),
        b"5",
    )
    .expect("marker");
    crate::test_support::write_segment(
        &checkpoint.join("oplog/0/oplog-00000000000000000001.bin"),
        &[crate::test_support::journal_record(
            1,
            unit(b"node:c", b"z", 700),
        )],
        true,
    );

    let writes = journal_writes(store).expect("read the journal");
    let at = |key: &[u8], commit: u64| {
        writes.get(&(Partition::Node, key.to_vec(), commit, Written::Value))
    };
    assert_eq!(at(b"node:a", 500), Some(&b"x".to_vec()));
    assert_eq!(at(b"node:a", 600), None, "not at the entry's timestamp");
    assert_eq!(at(b"node:b", 600), Some(&b"y".to_vec()));
    assert_eq!(
        writes.len(),
        2,
        "the delete and the checkpoint's journal prove nothing"
    );
}

/// A unit carrying `mutations` and, last, the binding of a client operation,
/// whose outcome the apply decides, at `commit`.
fn bound_unit(mutations: Vec<coordinode_core::txn::proposal::Mutation>, commit: u64) -> Vec<u8> {
    use coordinode_core::txn::operation::{IssuerId, OperationCommand, OperationId};
    use coordinode_core::txn::proposal::Mutation;
    let mut all = mutations;
    all.push(Mutation::Operation(OperationCommand::Exclude(
        OperationId {
            issuer: IssuerId([1; 16]),
            incarnation: 1,
            sequence: 1,
        },
    )));
    coordinode_core::txn::frame::encode_unit(
        &coordinode_core::txn::proposal::in_namespace(crate::test_support::NAMESPACE, all),
        coordinode_core::txn::timestamp::Timestamp::from_raw(commit),
    )
    .expect("encode")
}

fn node_put(key: &[u8], value: &[u8]) -> coordinode_core::txn::proposal::Mutation {
    coordinode_core::txn::proposal::Mutation::Put {
        partition: coordinode_core::txn::proposal::PartitionId::Node,
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

/// The mark 0.10.1 applied for the unit `sub` of log entry `index` whose
/// binding refused it, in the store's Schema tree.
fn mark_refused(store: &Path, index: u64, sub: u32) {
    use lsm_tree::AbstractTree as _;
    let tree = config(store)
        .tree_config_at(
            Partition::Schema,
            Path::new("schema"),
            lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::new(
                100,
            )),
            None,
        )
        .open()
        .expect("open");
    let mut key = b"raft:skip:".to_vec();
    key.extend_from_slice(&index.to_be_bytes());
    key.extend_from_slice(&sub.to_be_bytes());
    tree.insert(key, "", 900);
    let lock = tree.get_flush_lock();
    tree.rotate_memtable();
    tree.flush(&lock, 0).expect("flush");
}

/// A unit whose binding the apply refused wrote nothing, whatever its frame
/// carries: a version with its key and bytes at its commit is not its write,
/// and keeps no commit. A bound unit the apply took proves its writes as any.
#[test]
fn a_unit_its_binding_refused_proves_nothing() {
    use coordinode_storage::oplog::{OplogEntry, OplogOp};
    let dir = tempfile::tempdir().expect("tempdir");
    let store = dir.path();
    let entry = OplogEntry {
        ts: 900,
        term: 1,
        index: 4,
        shard: 0,
        ops: vec![
            OplogOp::Unit {
                frame: bound_unit(vec![node_put(b"node:r", b"x")], 800),
            },
            OplogOp::Unit {
                frame: bound_unit(vec![node_put(b"node:t", b"y")], 900),
            },
        ],
        is_migration: false,
        pre_images: None,
    };
    crate::test_support::write_segment(
        &store.join("oplog/0/oplog-00000000000000000004.bin"),
        &[entry],
        true,
    );
    mark_refused(store, 4, 0);

    let known = journal_writes(store).expect("read the journal");
    let refused = stamped(Partition::Node, version(b"node:r", b"x", 800), &known);
    assert_eq!(split(&refused), (&b"x"[..], UNKNOWN));
    let taken = stamped(Partition::Node, version(b"node:t", b"y", 900), &known);
    assert_eq!(split(&taken), (&b"y"[..], 900));
}

/// A put proves a value and a merge proves an operand, never the other: a
/// unit writing a key both ways proves each of its two versions, and an
/// operand with the bytes of a put is not that put.
#[test]
fn a_write_proves_only_a_version_of_its_own_kind() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_storage::oplog::{OplogEntry, OplogOp};
    let dir = tempfile::tempdir().expect("tempdir");
    let store = dir.path();
    let both = coordinode_core::txn::frame::encode_unit(
        &coordinode_core::txn::proposal::in_namespace(
            crate::test_support::NAMESPACE,
            [
                node_put(b"node:k", b"value"),
                Mutation::Merge {
                    partition: PartitionId::Node,
                    key: b"node:k".to_vec(),
                    operand: b"operand".to_vec(),
                },
            ],
        ),
        coordinode_core::txn::timestamp::Timestamp::from_raw(500),
    )
    .expect("encode");
    let entry = OplogEntry {
        ts: 500,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![
            OplogOp::Unit { frame: both },
            OplogOp::Unit {
                frame: unit(b"node:p", b"bytes", 600),
            },
        ],
        is_migration: false,
        pre_images: None,
    };
    crate::test_support::write_segment(
        &store.join("oplog/0/oplog-00000000000000000001.bin"),
        &[entry],
        true,
    );

    let known = journal_writes(store).expect("read the journal");
    let value = stamped(Partition::Node, version(b"node:k", b"value", 500), &known);
    assert_eq!(split(&value), (&b"value"[..], 500));
    let operand = StoredVersion {
        operand: true,
        ..version(b"node:k", b"operand", 500)
    };
    assert_eq!(
        split(&stamped(Partition::Node, operand, &known)),
        (&b"operand"[..], 500)
    );
    let not_the_put = StoredVersion {
        operand: true,
        ..version(b"node:p", b"bytes", 600)
    };
    assert_eq!(
        split(&stamped(Partition::Node, not_the_put, &known)),
        (&b"bytes"[..], UNKNOWN)
    );
}

/// A key of the engine's reserved namespace carries no revision: it is
/// written as it was.
#[test]
fn a_reserved_key_is_written_as_it_was() {
    let stored = stamped(
        Partition::Node,
        version(&[0x00, b'c'], b"coverage", 5),
        &Writes::new(),
    );
    assert_eq!(stored, b"coverage");
}

/// A whole-property delta 0.10.1 left over a record is written under this
/// build's mark, and keeps the commit the journal proves for it although
/// the journal's copy was carried first; the record under it, whatever
/// 0.10.1 folded into it, is written byte for byte.
#[test]
fn a_whole_property_delta_is_carried_with_its_commit() {
    use coordinode_core::graph::doc_delta::{
        DocDelta, PREFIX_DOC_DELTA, PREFIX_DOC_DELTA_0_10, PathTarget,
    };
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use lsm_tree::AbstractTree as _;
    let delta = DocDelta::SetProperty {
        target: PathTarget::PropField(1),
        key: None,
        value: coordinode_core::graph::types::Value::Int(3),
    };
    let now = delta.encode().expect("encode");
    let mut old = now.clone();
    old[0] = PREFIX_DOC_DELTA_0_10;
    // A record 0.10.1 folded a nested write into: a map where a list stood.
    let folded = b"\x00a record holding a map where a list stood";

    let dir = tempfile::tempdir().expect("tempdir");
    let store = dir.path();
    let tree = open_tree(store);
    tree.insert("node:1", folded, 5);
    tree.merge("node:1", &old, 7);
    {
        let lock = tree.get_flush_lock();
        tree.rotate_memtable();
        tree.flush(&lock, 0).expect("flush");
    }
    drop(tree);
    // The journal as the migration of units left it: the operand carried.
    let unit = coordinode_core::txn::frame::encode_unit(
        &coordinode_core::txn::proposal::in_namespace(
            crate::test_support::NAMESPACE,
            [Mutation::Merge {
                partition: PartitionId::Node,
                key: b"node:1".to_vec(),
                operand: now.clone(),
            }],
        ),
        coordinode_core::txn::timestamp::Timestamp::from_raw(7),
    )
    .expect("encode");
    crate::test_support::write_segment(
        &store.join("oplog/0/oplog-00000000000000000001.bin"),
        &[crate::test_support::journal_record(1, unit)],
        true,
    );

    let known = journal_writes(store).expect("read the journal");
    stamp_tree(
        store,
        &config(store),
        Partition::Node,
        &known,
        &Backup::new(store, "run1"),
    )
    .expect("stamp");

    let mut held = Vec::new();
    coordinode_storage::engine::rebuild::scan_tree_versions(
        &config(store),
        Partition::Node,
        Path::new("node"),
        &mut |version| {
            held.push((version.value.to_vec(), version.seqno, version.operand));
            Ok(())
        },
    )
    .expect("scan");
    held.sort_by_key(|(_, seqno, _)| *seqno);
    assert_eq!(held.len(), 2, "{held:?}");
    let (record, record_seqno, record_is_operand) = &held[0];
    assert_eq!((*record_seqno, *record_is_operand), (5, false));
    assert_eq!(split(record), (&folded[..], UNKNOWN));
    let (operand, operand_seqno, is_operand) = &held[1];
    assert_eq!((*operand_seqno, *is_operand), (7, true));
    assert_eq!(operand[0], PREFIX_DOC_DELTA);
    assert_eq!(split(operand), (&now[..], 7), "carried, its commit proved");
}

/// A nested write 0.10.1 left over a record stops the rewrite of its tree:
/// the store was to be refused before, and is not written half-way here.
#[test]
fn a_nested_delta_stops_the_rewrite_of_its_tree() {
    use coordinode_core::graph::doc_delta::{DocDelta, PREFIX_DOC_DELTA_0_10, PathTarget};
    use lsm_tree::AbstractTree as _;
    let mut old = DocDelta::SetPath {
        target: PathTarget::PropField(1),
        path: vec!["ops".into(), "2".into()],
        value: rmpv::Value::from(1),
    }
    .encode()
    .expect("encode");
    old[0] = PREFIX_DOC_DELTA_0_10;
    let dir = tempfile::tempdir().expect("tempdir");
    let store = dir.path();
    let tree = open_tree(store);
    tree.insert("node:1", "record", 5);
    tree.merge("node:1", &old, 7);
    {
        let lock = tree.get_flush_lock();
        tree.rotate_memtable();
        tree.flush(&lock, 0).expect("flush");
    }
    drop(tree);
    let refused = stamp_tree(
        store,
        &config(store),
        Partition::Node,
        &Writes::new(),
        &Backup::new(store, "run1"),
    );
    assert!(refused.is_err(), "{refused:?}");
    assert!(
        store.join("node").is_dir(),
        "the old tree is still in place"
    );
}
