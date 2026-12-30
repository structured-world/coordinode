use std::path::Path;

#[cfg(not(feature = "columnar"))]
use lsm_tree::AbstractTree as _;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;

fn open(config: &StorageConfig, dir: &str, next: u64) -> AnyTree {
    config
        .tree_config_at(
            Partition::Schema,
            Path::new(dir),
            lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::new(
                next,
            )),
            None,
        )
        .open()
        .expect("open")
}

/// The answer of `tree` for `key` at `snapshot`: the value, absence, or
/// whether the snapshot is refused.
fn answer(tree: &AnyTree, key: &str, snapshot: u64) -> Result<Option<Vec<u8>>, ()> {
    tree.get(key, snapshot)
        .map(|value| value.map(|v| v.to_vec()))
        .map_err(|_| ())
}

/// A tree written anew from a source whose compaction already collected
/// history below its floor serves exactly what the source served: the same
/// floor, every snapshot below it refused, every one above it answered with
/// the source's value, and after a reopen too.
#[test]
fn a_rewritten_tree_serves_exactly_the_history_its_source_did() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let source = open(&config, "src", 100);
    source.insert("k", "v1", 10);
    source.insert("k", "v2", 20);
    source.insert("j", "w", 30);
    source.remove("j", 40);
    let lock = source.get_flush_lock();
    source.rotate_memtable();
    source.flush(&lock, 0).expect("flush");
    drop(lock);
    source.major_compact(u64::MAX, 25).expect("compact");
    let floor = source.retention_floor();
    assert!(floor > 0, "the source collected history below its floor");
    let snapshots = [0, 5, 11, floor, floor + 1, 21, 31, 41, 100];
    let served: Vec<_> = snapshots
        .iter()
        .flat_map(|&at| ["k", "j"].map(|key| answer(&source, key, at)))
        .collect();
    drop(source);

    rewrite_tree_values(
        &config,
        Partition::Schema,
        (Path::new("src"), Path::new("dst")),
        None,
        &mut |version| Ok(version.value.to_vec()),
    )
    .expect("rewrite");

    let target = open(&config, "dst", 100);
    assert_eq!(target.retention_floor(), floor);
    let rewritten: Vec<_> = snapshots
        .iter()
        .flat_map(|&at| ["k", "j"].map(|key| answer(&target, key, at)))
        .collect();
    assert_eq!(rewritten, served);
    assert!(answer(&target, "k", floor).is_err(), "below the floor");
}

/// Which tree and which entries the journal gives a declared table.
#[cfg(feature = "columnar")]
mod table_in_force {
    use coordinode_core::schema::definition::StorageLayout;
    use coordinode_core::schema::label_id::BindingState;

    use super::*;

    const OWN: u64 = 1;
    const OTHER: u64 = 2;

    fn entry(index: u64, ops: Vec<OplogOp>) -> OplogEntry {
        OplogEntry {
            ts: index + 1,
            term: 0,
            index,
            shard: 0,
            ops,
            is_migration: false,
            pre_images: None,
        }
    }

    fn put(key: Vec<u8>, value: Vec<u8>) -> OplogOp {
        OplogOp::Insert {
            partition: crate::placement::partition_wire_tag(Partition::Schema),
            key,
            value,
        }
    }

    fn bind(label: u32, state: BindingState) -> OplogOp {
        let binding = LabelBinding {
            id: LabelId::new(label).expect("a label id"),
            revision: 1,
            state,
        };
        put(
            encode_label_current_revision_key("T"),
            binding.encode().to_vec(),
        )
    }

    fn define(label: u32, layout: StorageLayout) -> OplogOp {
        let mut schema = LabelSchema::new_node_id("T");
        schema.set_storage_layout(layout);
        put(
            encode_label_schema_key(LabelId::new(label).expect("a label id"), 1),
            schema.to_msgpack().expect("encode"),
        )
    }

    /// `T` declared columnar as `label` in namespace [`OWN`].
    fn declare(label: u32) -> Vec<OplogOp> {
        vec![
            OplogOp::Namespace { id: OWN },
            define(label, StorageLayout::Columnar),
            bind(label, BindingState::Declared),
        ]
    }

    /// A row that names no table identity, journalled as it was written.
    fn row(namespace: u64, tree: &str) -> Vec<OplogOp> {
        row_of(namespace, tree, None)
    }

    /// A row of tree `tree` as a transaction writes it, of the table declared
    /// as `label`.
    fn row_of(namespace: u64, tree: &str, label: Option<u32>) -> Vec<OplogOp> {
        vec![
            OplogOp::Namespace { id: namespace },
            OplogOp::ColumnarInsert {
                table_id: tree.to_owned(),
                key: b"k".to_vec(),
                value: b"v".to_vec(),
                label,
            },
        ]
    }

    fn retire(label: u32) -> Vec<OplogOp> {
        vec![
            OplogOp::Namespace { id: OWN },
            bind(label, BindingState::Retired),
        ]
    }

    /// The indices of the entries the history of tree `id` consists of.
    fn history(entries: &[Vec<OplogOp>], id: &str) -> Result<Vec<u64>, RebuildRefusal> {
        let entries: Vec<OplogEntry> = (0..)
            .zip(entries.iter().cloned())
            .map(|(i, ops)| entry(i, ops))
            .collect();
        table_history(&entries, NamespaceId::from_raw(OWN), id)
            .expect("the entries decode")
            .map(|of| of.iter().map(|entry| entry.index).collect())
    }

    /// Bug prevented: with the tree of a replacement gone, the tree of the
    /// name was taken for the table's, and with it the rows of the table it
    /// replaced.
    #[test]
    fn a_replacement_has_a_tree_of_its_own_and_not_the_replaced_ones() {
        let entries = [declare(5), row_of(OWN, "T@5", Some(5)), declare(6)];
        assert_eq!(history(&entries, "T@6"), Ok(vec![2]));
        assert_eq!(history(&entries, "T"), Err(RebuildRefusal::TableUndeclared));
        assert_eq!(
            history(&entries, "T@5"),
            Err(RebuildRefusal::TableUndeclared)
        );
    }

    /// A row of the replaced table in the very entry that replaces it says
    /// nothing of the new one's tree.
    #[test]
    fn the_replaced_tables_last_row_does_not_speak_of_the_replacement() {
        let mut replacing = row_of(OWN, "T@5", Some(5));
        replacing.extend(declare(6));
        let entries = [declare(5), replacing, row_of(OWN, "T@6", Some(6))];
        assert_eq!(history(&entries, "T@6"), Ok(vec![1, 2]));
    }

    /// A table made after its predecessor's drop committed has none of the
    /// dropped table's rows, and the dropped one has no tree to rebuild.
    #[test]
    fn a_table_made_anew_after_a_drop_has_no_entry_of_the_dropped_one() {
        let entries = [
            declare(5),
            row_of(OWN, "T@5", Some(5)),
            retire(5),
            declare(6),
            row_of(OWN, "T@6", Some(6)),
        ];
        assert_eq!(history(&entries, "T@6"), Ok(vec![3, 4]));
        assert_eq!(
            history(&entries, "T@5"),
            Err(RebuildRefusal::TableUndeclared)
        );
    }

    /// Bug prevented: a row that names no table identity was journalled as it
    /// was written, ahead of the declaration its transaction commits. A
    /// rebuild from the declaration on left such rows out and called the table
    /// whole. An attempt rolled back before leaves the same entries, so they
    /// are not the table's for sure either: nothing is rebuilt from them.
    #[test]
    fn rows_from_before_the_declaration_leave_the_table_untold() {
        let own = |label| row_of(OWN, &format!("T@{label}"), Some(label));
        let anew = [row(OWN, "T"), declare(5), own(5)];
        assert_eq!(history(&anew, "T@5"), Err(RebuildRefusal::TableUndeclared));
        let after_a_drop = [declare(5), retire(5), row(OWN, "T"), declare(6)];
        assert_eq!(
            history(&after_a_drop, "T@6"),
            Err(RebuildRefusal::TableUndeclared)
        );
        let replacing = [declare(5), own(5), row(OWN, "T@6"), declare(6)];
        assert_eq!(
            history(&replacing, "T@6"),
            Err(RebuildRefusal::TableUndeclared)
        );
        // Another tree's, or another namespace's, are none of its own.
        let others = [row(OTHER, "T"), row(OWN, "U"), declare(5), own(5)];
        assert_eq!(history(&others, "T@5"), Ok(vec![2, 3]));
    }

    /// Neither a dropped table nor one stored by rows has a tree to rebuild.
    #[test]
    fn a_dropped_or_row_stored_table_has_no_tree() {
        assert_eq!(
            history(&[declare(5), retire(5)], "T@5"),
            Err(RebuildRefusal::TableUndeclared)
        );
        let by_rows = vec![
            OplogOp::Namespace { id: OWN },
            define(5, StorageLayout::Row),
            bind(5, BindingState::Declared),
        ];
        assert_eq!(
            history(&[by_rows], "T@5"),
            Err(RebuildRefusal::TableUndeclared)
        );
    }

    /// Rows of the name under a second id that name no table identity: the
    /// journal does not say whose they are.
    #[test]
    fn rows_under_another_id_leave_the_tree_untold() {
        let entries = [declare(5), row_of(OWN, "T@5", Some(5)), row(OWN, "T")];
        assert_eq!(
            history(&entries, "T@5"),
            Err(RebuildRefusal::CatalogChanged { index: 2 })
        );
    }

    /// Another namespace's rows and definitions, under the same name and
    /// label id, are not this one's.
    #[test]
    fn another_namespace_says_nothing_of_this_ones_table() {
        let mut both = vec![
            OplogOp::Namespace { id: OTHER },
            define(5, StorageLayout::Row),
        ];
        both.extend(declare(5));
        let entries = [both, row(OTHER, "T"), row_of(OWN, "T@5", Some(5))];
        assert_eq!(history(&entries, "T@5"), Ok(vec![0, 1, 2]));
    }

    /// Bug prevented: a change of another namespace's table of the same name
    /// was taken for one of this table's, and its checkpoint was refused. A
    /// change of its own refuses it, whichever way the entry was written.
    #[test]
    fn only_a_change_in_its_own_namespace_refuses_a_checkpoint() {
        let pointer = encode_label_current_revision_key("T");
        let partition = crate::placement::partition_wire_tag(Partition::Schema);
        let writes = [
            bind(5, BindingState::Declared),
            OplogOp::Delete {
                partition,
                key: pointer.clone(),
            },
            OplogOp::RemoveRange {
                partition,
                start: LABEL_CURRENT_REVISION_KEY_PREFIX.to_vec(),
                end: [LABEL_CURRENT_REVISION_KEY_PREFIX, b"\xff"].concat(),
            },
        ];
        let changed = |ops: Vec<OplogOp>| {
            catalog_change(
                NamespaceId::from_raw(OWN),
                &TreeCoverage::default(),
                &[entry(7, ops)],
                std::slice::from_ref(&pointer),
            )
            .expect("the entry decodes")
        };
        for write in writes {
            let others = vec![
                OplogOp::Namespace { id: OWN },
                put(b"schema:unrelated".to_vec(), Vec::new()),
                OplogOp::Namespace { id: OTHER },
                write.clone(),
            ];
            assert_eq!(changed(others), None, "{write:?}");
            let own = vec![
                OplogOp::Namespace { id: OTHER },
                put(b"schema:unrelated".to_vec(), Vec::new()),
                OplogOp::Namespace { id: OWN },
                write.clone(),
            ];
            assert_eq!(
                changed(own),
                Some(RebuildRefusal::CatalogChanged { index: 7 }),
                "{write:?}"
            );
        }
    }

    /// A definition that does not decode tells no tree, and fails nothing.
    #[test]
    fn a_definition_that_does_not_decode_tells_nothing() {
        let mut entries = [declare(5)];
        entries[0][1] = put(
            encode_label_schema_key(LabelId::new(5).expect("a label id"), 1),
            b"\xc1".to_vec(),
        );
        assert_eq!(
            history(&entries, "T@5"),
            Err(RebuildRefusal::TableUndeclared)
        );
    }

    /// A checkpoint's catalog of [`OWN`], taken where the entries below `next`
    /// had been applied, holding `records`.
    fn catalog(dir: &Path, next: u64, records: &[(Vec<u8>, Vec<u8>)]) -> AnyTree {
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let tree = open(&config, "catalog", 100);
        for (key, payload) in records {
            tree.insert(
                key.as_slice(),
                crate::engine::revision::stamp(payload, 1),
                1,
            );
        }
        tree.insert(
            Domain::Journal.base_key(),
            crate::engine::coverage::encode_base(next, b""),
            2,
        );
        tree
    }

    /// The identity record of `label`, and the name bound to it in `state`.
    fn known(label: u32, revision: u64, state: BindingState) -> Vec<(Vec<u8>, Vec<u8>)> {
        use coordinode_core::schema::label_id::label_id_key;

        let id = LabelId::new(label).expect("a label id");
        let binding = LabelBinding {
            id,
            revision,
            state,
        };
        vec![
            (label_id_key(id).to_vec(), b"T".to_vec()),
            (
                encode_label_current_revision_key("T"),
                binding.encode().to_vec(),
            ),
        ]
    }

    /// What [`rows_before_the_journal`] says of tree `id`, with the entries
    /// `journal` of the seven applied.
    fn before(
        next: u64,
        records: &[(Vec<u8>, Vec<u8>)],
        journal: &[u64],
        id: &str,
    ) -> Option<RebuildRefusal> {
        let dir = tempfile::tempdir().expect("tempdir");
        let catalog = catalog(dir.path(), next, records);
        let entries: Vec<_> = journal.iter().map(|&i| entry(i, declare(6))).collect();
        rows_before_the_journal(&catalog, &entries, (7, &[]), id).expect("read the catalog")
    }

    /// A table made since the checkpoint, whether or not the name had another
    /// before, or was only used, has every row in the entries since.
    #[test]
    fn a_table_the_checkpoint_does_not_know_has_all_its_rows_since() {
        let replaced = known(5, 1, BindingState::Declared);
        let dropped = known(5, 1, BindingState::Retired);
        let only_used = known(6, 0, BindingState::Implicit);
        for records in [vec![], replaced, dropped, only_used] {
            assert_eq!(before(4, &records, &[4, 5, 6], "T@6"), None, "{records:?}");
        }
    }

    /// The other direction: a declaration among the entries of a table the
    /// checkpoint knows is a change of it, and says nothing of the rows from
    /// before. Neither does a tree id that names no declaration.
    #[test]
    fn a_table_the_checkpoint_knows_may_have_rows_from_before() {
        for state in [BindingState::Declared, BindingState::Retired] {
            let records = known(6, 1, state);
            assert_eq!(
                before(4, &records, &[4, 5, 6], "T@6"),
                Some(RebuildRefusal::MissingFromCheckpoint),
                "{state:?}"
            );
        }
        // The identity alone, its name bound to a later table.
        let mut renamed = known(6, 1, BindingState::Retired);
        renamed[1] = known(7, 1, BindingState::Declared).remove(1);
        assert_eq!(
            before(4, &renamed, &[4, 5, 6], "T@6"),
            Some(RebuildRefusal::MissingFromCheckpoint)
        );
        assert_eq!(
            before(4, &[], &[4, 5, 6], "T"),
            Some(RebuildRefusal::TableUndeclared)
        );
    }

    /// An entry neither the checkpoint nor the journal holds may be the one
    /// with the table's rows, wherever it is missing.
    #[test]
    fn an_entry_missing_since_the_checkpoint_leaves_the_rows_untold() {
        for (journal, index) in [
            (&[5, 6][..], 4),
            (&[4, 6][..], 5),
            (&[4, 5][..], 6),
            (&[][..], 4),
        ] {
            assert_eq!(
                before(4, &[], journal, "T@6"),
                Some(RebuildRefusal::UncoveredEntry { index }),
                "{journal:?}"
            );
        }
    }
}
