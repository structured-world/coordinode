//! What a closed namespace's record says for a tree, and what it does not:
//! only the very entries it names count, never how many there are or which is
//! the last.

use std::path::Path;

use coordinode_core::namespace::{NamespaceStorage, namespace_record_key};

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::coverage::{Domain, encode_base};

const NAMESPACE: NamespaceId = NamespaceId::from_raw(7);

struct Trees {
    dir: tempfile::TempDir,
    opened: std::cell::Cell<u32>,
}

impl Trees {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().expect("dir"),
            opened: std::cell::Cell::new(0),
        }
    }

    /// A tree that holds nothing.
    fn open(&self) -> AnyTree {
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            self.dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let at = self.opened.replace(self.opened.get() + 1).to_string();
        let seqno = lsm_tree::SharedSequenceNumberGenerator::from(
            lsm_tree::SequenceNumberCounter::new(100),
        );
        config
            .tree_config_at(Partition::Schema, Path::new(&at), seqno, None)
            .open()
            .expect("open")
    }

    /// What a tree with this base and these markers says it holds.
    fn holding(&self, base: Option<u64>, marks: &[u64]) -> TreeCoverage {
        let tree = self.open();
        if let Some(base) = base {
            tree.insert(Domain::Journal.base_key(), encode_base(base, &[]), 1);
        }
        for &index in marks {
            tree.insert(Domain::Journal.marker_key(index, 0), [], 1);
        }
        TreeCoverage::read(&tree, Domain::Journal).expect("coverage")
    }
}

fn record_of(tree: &TreeCoverage) -> HeldSet {
    let mut held = HeldSet::of_closed();
    held.add_tree(Partition::Node, tree);
    held
}

/// Entry 12 reached the tree before entry 11 did. A copy of the tree from
/// between the two ends at the same entry as the tree the namespace closed
/// with, and lacks 11.
#[test]
fn an_earlier_copy_that_ends_at_the_same_entry_is_told_apart() {
    let trees = Trees::new();
    let closed = trees.holding(Some(5), &[11, 12]);
    let earlier = trees.holding(Some(5), &[12]);
    assert_eq!(closed.next_uncovered(), earlier.next_uncovered());

    let record = record_of(&closed);
    assert!(record.kept_by(Partition::Node, &closed, 13));
    assert!(!record.kept_by(Partition::Node, &earlier, 13));
    // The missing entry is not among those asked for.
    assert!(record.kept_by(Partition::Node, &earlier, 11));
}

/// A tree folded since holds the same entries under a newer base; one with an
/// older base, or none, holds them only where its markers say so.
#[test]
fn a_base_and_markers_stand_for_each_other() {
    let trees = Trees::new();
    let record = record_of(&trees.holding(Some(3), &[4]));
    let kept =
        |base, marks: &[u64]| record.kept_by(Partition::Node, &trees.holding(base, marks), 10);
    assert!(kept(Some(5), &[]));
    assert!(kept(None, &[0, 1, 2, 4]));
    assert!(!kept(Some(2), &[4]), "entry 2 is missing");
    assert!(!kept(Some(4), &[]), "entry 4 is missing");
    assert!(!kept(None, &[]), "a lost tree");
}

/// A record speaks for the trees it names and for no other: one it does not
/// name held nothing, so there is nothing for it to lack.
#[test]
fn a_tree_the_record_does_not_name_held_nothing() {
    let trees = Trees::new();
    let (whole, lost) = (trees.holding(Some(9), &[]), trees.holding(None, &[]));
    let mut record = record_of(&whole);
    record.add_tree(Partition::Adj, &lost);
    assert!(record.kept_by(Partition::Adj, &lost, 9));
    assert!(!record.kept_by(Partition::Node, &lost, 9));
    assert!(HeldSet::of_closed().kept_by(Partition::Node, &lost, 9));
}

#[cfg(feature = "columnar")]
#[test]
fn a_table_is_judged_by_its_own_entries() {
    let trees = Trees::new();
    let (whole, lost) = (trees.holding(None, &[3]), trees.holding(Some(3), &[]));
    let mut record = record_of(&whole);
    record.add_table("t".to_owned(), &whole, u64::MAX);
    assert!(record.kept_by_table("t", &whole, 4));
    assert!(!record.kept_by_table("t", &lost, 4));
    assert!(record.kept_by_table("other", &lost, 4));
}

/// The record a purge leaves of an open namespace's tables ends at the
/// purge's bound: what a table took since may not be on disk yet. It never
/// stands in for a tree, whole or not: those carry the bound themselves.
#[cfg(feature = "columnar")]
#[test]
fn a_record_of_open_tables_ends_at_the_bound_and_speaks_for_no_tree() {
    let trees = Trees::new();
    let running = trees.holding(Some(5), &[7, 11]);
    let mut record = HeldSet::of_open_tables();
    record.add_tree(Partition::Node, &running);
    record.add_table("t".to_owned(), &running, 9);
    let record = HeldSet::decode(&record.encode().expect("encode")).expect("decode");

    assert!(!record.speaks_for_trees());
    assert!(!record.kept_by(Partition::Node, &running, 9));
    // Entry 11 went with a power cut; entry 7 was in a file.
    assert!(record.kept_by_table("t", &trees.holding(Some(5), &[7]), 20));
    assert!(!record.kept_by_table("t", &trees.holding(Some(5), &[]), 20));
    assert!(!record.kept_by_table("t", &trees.holding(Some(4), &[7]), 20));
}

/// A build that opens no columnar table keeps what is recorded of one, bytes
/// for bytes, over a purge and over a close, and records nothing where there
/// was no table.
#[cfg(not(feature = "columnar"))]
#[test]
fn what_is_recorded_of_a_table_outlives_a_build_that_opens_none() {
    let trees = Trees::new();
    let mut recorded = record_of(&trees.holding(Some(5), &[7]));
    let table = Held {
        base: 3,
        marks: vec![4, 9],
    };
    recorded.tables.push(("t@1".to_owned(), table));
    let reread = |held: &HeldSet| HeldSet::decode(&held.encode().expect("encode")).expect("decode");

    let purged = reread(&recorded).tables_alone().expect("encode");
    let purged = HeldSet::decode(&purged.expect("a table is recorded")).expect("decode");
    assert!(!purged.speaks_for_trees());
    assert_eq!(purged.tables, recorded.tables);

    let later = trees.holding(Some(12), &[]);
    let mut closed = record_of(&later);
    closed.keep_tables_of(purged);
    let closed = reread(&closed);
    assert_eq!(closed.tables, recorded.tables);
    assert_eq!(closed.trees, record_of(&later).trees);

    let without = record_of(&later).tables_alone().expect("encode");
    assert_eq!(without, None);
}

#[test]
fn a_key_names_its_namespace_and_no_other_key_does() {
    assert_eq!(namespace_of(&key(NAMESPACE)), Some(NAMESPACE));
    assert_eq!(namespace_of(&key(NAMESPACE)[..11]), None);
    assert_eq!(namespace_of(&namespace_record_key(NAMESPACE)), None);
    assert_eq!(namespace_of(&Domain::Journal.base_key()), None);
    assert_eq!(namespace_of(b""), None);
}

/// Records and bound are read back as written, and the coverage the records
/// tree keeps of itself is not taken for a record.
#[test]
fn the_records_tree_gives_back_the_bound_and_every_record() {
    let trees = Trees::new();
    let records = trees.open();
    let used = record_of(&trees.holding(Some(3), &[11, 12]));
    let unused = NamespaceId::from_raw(8);
    for (id, held) in [(NAMESPACE, &used), (unused, &HeldSet::of_closed())] {
        records.insert(key(id), held.encode().expect("encode"), 1);
    }
    let bound = 13u64.to_be_bytes();
    records.insert(Domain::Journal.base_key(), encode_base(20, &bound), 1);
    records.insert(Domain::Journal.marker_key(21, 0), [], 1);

    let own = TreeCoverage::read(&records, Domain::Journal).expect("coverage");
    let proof = PurgeProof::read(&records, &own).expect("read");
    assert_eq!(proof.below, 13);
    assert_eq!(
        proof.sets,
        BTreeMap::from([(NAMESPACE, used), (unused, HeldSet::of_closed())])
    );
    assert!(recorded(&records, unused).expect("read"));
    assert!(!recorded(&records, NamespaceId::from_raw(9)).expect("read"));
}

/// A base written before any bound was recorded proves nothing of a purge.
#[test]
fn a_base_without_a_bound_proves_nothing() {
    let trees = Trees::new();
    let own = trees.holding(Some(20), &[]);
    let proof = PurgeProof::read(&trees.open(), &own).expect("read");
    assert_eq!(proof.below, 0);
    assert!(proof.sets.is_empty());
}

/// A record, a record's key and a bound that do not decode fail the read,
/// each with its own reason: none of them is passed over as absent.
#[test]
fn a_malformed_record_or_bound_fails_the_read() {
    let trees = Trees::new();
    let base = Domain::Journal.base_key();
    let long_key = [&key(NAMESPACE)[..], b"x"].concat();
    for (key, value, reason) in [
        (key(NAMESPACE).to_vec(), vec![0xC1], "decode what a closed"),
        (long_key, Vec::new(), "holds 13 bytes, expected 12"),
        (base.to_vec(), encode_base(9, &[1, 2, 3]), "is 3 bytes"),
        (
            base.to_vec(),
            encode_base(9, &10u64.to_be_bytes()),
            "past the base",
        ),
    ] {
        let records = trees.open();
        records.insert(key, value, 1);
        let own = TreeCoverage::read(&records, Domain::Journal).expect("coverage");
        let failed = PurgeProof::read(&records, &own).expect_err(reason);
        assert!(
            matches!(&failed, StorageError::Serialization(why) if why.contains(reason)),
            "{reason}: {failed}"
        );
    }
}

fn catalog_put(id: NamespaceId, state: NamespaceState) -> OplogOp {
    let record = NamespaceRecord {
        name: "n".into(),
        state,
        token: Default::default(),
        storage: NamespaceStorage::default(),
    };
    OplogOp::Insert {
        partition: partition_wire_tag(Partition::Deployment),
        key: namespace_record_key(id).to_vec(),
        value: record.encode(),
    }
}

/// The entry that hands an id out creates the namespace. One that writes the
/// same record alone changed its settings, and one that hands an id out for
/// something else, or in another partition, says nothing of it.
#[test]
fn only_a_creation_begins_a_namespace_and_only_a_drop_ends_it() {
    let allocated = |partition| OplogOp::Insert {
        partition: partition_wire_tag(partition),
        key: NAMESPACE_ALLOCATOR_KEY.to_vec(),
        value: vec![0; 8],
    };
    let [created, altered, dropped, misplaced] = [1, 2, 3, 4].map(NamespaceId::from_raw);
    let units = [
        vec![
            catalog_put(created, NamespaceState::Live),
            allocated(Partition::Deployment),
        ],
        vec![catalog_put(altered, NamespaceState::Live)],
        vec![catalog_put(dropped, NamespaceState::Dropping)],
        vec![
            catalog_put(misplaced, NamespaceState::Live),
            allocated(Partition::Schema),
        ],
        vec![allocated(Partition::Deployment)],
    ];
    let entries: Vec<OplogEntry> = (40..)
        .zip(units)
        .map(|(index, ops)| OplogEntry {
            ts: index,
            term: 0,
            index,
            shard: 0,
            ops,
            is_migration: false,
            pre_images: None,
        })
        .collect();

    let mut lifetimes = Lifetimes::default();
    lifetimes.note(&entries).expect("read");
    assert_eq!(lifetimes.created, BTreeMap::from([(created, 40)]));
    assert_eq!(lifetimes.dropped, BTreeSet::from([dropped]));
}
