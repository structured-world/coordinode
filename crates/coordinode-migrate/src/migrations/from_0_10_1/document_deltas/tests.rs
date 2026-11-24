use coordinode_core::graph::doc_delta::PathTarget;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::frame::encode_unit;
use coordinode_core::txn::timestamp::Timestamp;
use lsm_tree::AbstractTree as _;

use super::*;
use crate::test_support::{NAMESPACE, journal_record, unnamed, write_segment};

/// `delta` as 0.10.1 stored it: the same bytes under its own mark.
fn old(delta: &DocDelta) -> Vec<u8> {
    let mut operand = delta.encode().expect("encode");
    operand[0] = PREFIX_DOC_DELTA_0_10;
    operand
}

/// A nested write: it walks a path, through what is a list here.
fn nested() -> DocDelta {
    DocDelta::SetPath {
        target: PathTarget::PropField(1),
        path: vec!["ops".into(), "2".into(), "node".into()],
        value: rmpv::Value::from(3),
    }
}

/// A write of a whole property: it walks nothing.
fn whole() -> DocDelta {
    DocDelta::SetProperty {
        target: PathTarget::PropField(1),
        key: None,
        value: Value::Int(3),
    }
}

/// A delta of 0.10.1 that walks a path is refused, one that sets or removes
/// a whole property is carried under this build's mark with its bytes, and
/// an operand of this build or one that does not read is told apart.
#[test]
fn only_a_whole_property_delta_is_carried() {
    assert_eq!(classify(&old(&nested())), Operand::Refused);
    for delta in [
        DocDelta::DeletePath {
            target: PathTarget::Extra,
            path: vec!["a".into(), "b".into()],
        },
        DocDelta::ArrayPush {
            target: PathTarget::Extra,
            path: vec!["a".into()],
            value: rmpv::Value::from(1),
        },
        DocDelta::Increment {
            target: PathTarget::Extra,
            path: vec!["a".into()],
            amount: 1.0,
        },
    ] {
        assert_eq!(classify(&old(&delta)), Operand::Refused, "{delta:?}");
    }
    let remove = DocDelta::RemoveProperty {
        target: PathTarget::PropField(2),
        key: None,
    };
    for delta in [whole(), remove] {
        let now = delta.encode().expect("encode");
        assert_eq!(now[0], PREFIX_DOC_DELTA);
        assert_eq!(classify(&old(&delta)), Operand::Carried(now.clone()));
        assert_eq!(classify(&now), Operand::Current, "already this build's");
    }
    assert_eq!(
        classify(&[PREFIX_DOC_DELTA_0_10, 0xc1]),
        Operand::Refused,
        "an operand that does not read is not carried"
    );
    assert_eq!(classify(b""), Operand::Current);
    assert!(carried(&old(&nested())).is_err());
    assert_eq!(
        carried(&whole().encode().expect("encode")).expect("read"),
        None
    );
}

fn config(store: &Path) -> StorageConfig {
    store_config(store)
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

/// A 0.10.1 store whose node tree holds a record and, over it, `operand`
/// not folded into it.
fn store_with_a_pending(operand: &[u8]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join(coordinode_storage::format::MARKER_FILE),
        b"5",
    )
    .expect("marker");
    let tree = open_tree(dir.path());
    tree.insert("node:1", "a record 0.10.1 folded", 5);
    tree.merge("node:1", operand, 7);
    let lock = tree.get_flush_lock();
    tree.rotate_memtable();
    tree.flush(&lock, 0).expect("flush");
    dir
}

/// Every version and operand the store's node tree holds, as stored.
fn node_history(store: &Path) -> Vec<(Vec<u8>, Vec<u8>, u64, bool)> {
    let mut held = Vec::new();
    coordinode_storage::engine::rebuild::scan_tree_versions(
        &config(store),
        Partition::Node,
        Path::new("node"),
        &mut |version| {
            held.push((
                version.key.to_vec(),
                version.value.to_vec(),
                version.seqno,
                version.operand,
            ));
            Ok(())
        },
    )
    .expect("scan");
    held
}

/// Every file under `dir` with its bytes: what a run that changes nothing
/// leaves as it was.
fn files(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("list") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                out.push((path.clone(), std::fs::read(&path).expect("read")));
            }
        }
    }
    out.sort();
    out
}

/// A store holding a nested write 0.10.1 has not folded into its record is
/// refused by the first migration of a run, by name, and nothing of it is
/// changed: its tree holds the record and the operand as they were, in the
/// tables it had, and nothing is staged or kept aside.
#[test]
fn a_store_with_a_pending_nested_write_is_refused_untouched() {
    let dir = store_with_a_pending(&old(&nested()));
    let before = node_history(dir.path());
    assert_eq!(before.len(), 2, "{before:?}");
    let held = files(dir.path());

    let found = survey(dir.path()).expect("survey");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].detail.contains("1 nested writes"), "{found:?}");

    let refused = crate::apply(dir.path(), "run")
        .map(|applied| applied.len())
        .expect_err("refused");
    let why = format!("{refused:#}");
    assert!(why.contains("is not brought forward"), "{why}");
    assert!(why.contains("Nothing was changed"), "{why}");
    assert_eq!(node_history(dir.path()), before);
    assert!(
        !dir.path().join(crate::BACKUP_DIR).exists(),
        "a refused run replaced nothing"
    );
    // Reading the tree lets it roll its own manifest over; every table
    // the store held is still there, byte for byte, and nothing was staged
    // beside the trees.
    let after = files(dir.path());
    let tables: Vec<_> = held
        .iter()
        .filter(|(path, _)| path.components().any(|part| part.as_os_str() == "tables"))
        .collect();
    assert!(!tables.is_empty(), "{held:?}");
    for (path, bytes) in tables {
        assert_eq!(
            after.iter().find(|(p, _)| p == path).map(|(_, b)| b),
            Some(bytes),
            "{}",
            path.display()
        );
    }
    assert!(!dir.path().join("node.stamping").exists());
}

/// A store whose pending deltas all set or remove whole properties, and
/// one holding only records 0.10.1 already folded, are not refused.
#[test]
fn a_store_without_a_pending_nested_write_is_not_refused() {
    let dir = store_with_a_pending(&old(&whole()));
    assert_eq!(survey(dir.path()).expect("survey"), Vec::new());
}

/// A journal unit carrying a nested write of 0.10.1 refuses the store as a
/// pending operand does; one carrying a whole-property delta is carried:
/// the same unit, the operand under this build's mark.
#[test]
fn a_journal_unit_is_refused_or_carried_by_its_delta() {
    let unit = |operand: Vec<u8>| {
        encode_unit(
            &coordinode_core::txn::proposal::in_namespace(
                NAMESPACE,
                [Mutation::Merge {
                    partition: PartitionId::Node,
                    key: b"node:1".to_vec(),
                    operand,
                }],
            ),
            Timestamp::from_raw(7),
        )
        .expect("encode")
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let segment = dir.path().join("oplog/0/oplog-00000000000000000001.bin");
    // As 0.10.1 wrote it: no namespace named, the operand under its mark.
    write_segment(
        &segment,
        &[journal_record(1, unnamed(&unit(old(&nested()))))],
        true,
    );
    let found = survey(dir.path()).expect("survey");
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].path, segment);
    assert!(carry_unit(&unit(old(&nested()))).is_err());

    let carried = carry_unit(&unit(old(&whole())))
        .expect("read")
        .expect("carried");
    assert_eq!(carried, unit(whole().encode().expect("encode")));
    assert_eq!(carry_unit(&carried).expect("read"), None, "carried once");
}
