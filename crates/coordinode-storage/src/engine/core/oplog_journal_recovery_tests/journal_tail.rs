//! A journal that lost its end: refused when a tree still shows an entry past
//! it that another tree lacks, opened when nothing in the store shows one.

use std::sync::Arc;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::Journal;

use super::{PowerRig, commit_at, local_journal_dir, member_put, recovery_files, schema_put};
use crate::engine::config::StorageConfig;
use crate::engine::core::{LocalSync, StorageEngine};
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

/// The journal a store keeps for itself, or for its own records as a member.
fn journal_dir(config: &StorageConfig, member: bool) -> std::path::PathBuf {
    if member {
        local_journal_dir(config)
    } else {
        config.endpoints[0].path.join("oplog").join("0")
    }
}

/// The trees one entry of [`Store::write`] reaches, the first the one a test
/// writes to a table.
fn trees(member: bool) -> [Partition; 2] {
    if member {
        [Partition::Raft, Partition::Schema]
    } else {
        [Partition::Node, Partition::EdgeProp]
    }
}

fn key(entry: u64) -> Vec<u8> {
    format!("k{entry}").into_bytes()
}

/// An open store writing entries of two trees each.
struct Store {
    engine: StorageEngine,
    oracle: Arc<TimestampOracle>,
    member: bool,
}

impl Store {
    fn open(config: &StorageConfig, member: bool) -> StorageResult<Self> {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = if member {
            StorageEngine::open_with_oracle(config, Arc::clone(&oracle))
        } else {
            StorageEngine::open_embedded(config, Arc::clone(&oracle))
        }?;
        Ok(Self {
            engine,
            oracle,
            member,
        })
    }

    /// The index the journal gives its next entry.
    fn next_index(&self) -> u64 {
        self.engine
            .journal_in_use()
            .expect("a journal")
            .lock()
            .expect("journal lock")
            .next_index()
    }

    /// Commit an entry, durable in the journal, that puts one key, named for
    /// the entry's index, into both trees.
    fn write(&self) {
        if !self.member {
            self.commit(Journal::Journal);
            return;
        }
        let key = key(self.next_index());
        self.engine
            .commit_local(
                vec![member_put(&key, b"x"), schema_put(&key, b"x")],
                LocalSync::BeforeUse,
            )
            .expect("commit");
    }

    /// [`Self::write`] to the store's own journal, as durable as `level`.
    fn commit(&self, level: Journal) {
        let key = key(self.next_index());
        let unit = crate::engine::scope::store_unit(
            [PartitionId::Node, PartitionId::EdgeProp].map(|partition| Mutation::Put {
                partition,
                key: key.clone(),
                value: b"x".to_vec(),
            }),
        );
        commit_at(&self.engine, &self.oracle, &unit, level);
    }

    /// Insert a row named `row` into the columnar table `table`, created if
    /// it does not exist.
    #[cfg(feature = "columnar")]
    fn insert(&self, table: &str, row: &str) {
        let ts = self.oracle.next().as_raw();
        self.engine
            .columnar_insert(table, row.into(), b"x".to_vec(), ts)
            .expect("insert");
    }

    /// The names of the rows of `table`, in order.
    #[cfg(feature = "columnar")]
    fn rows(&self, table: &str) -> Vec<String> {
        let rows = self.engine.columnar_scan(table, u64::MAX).expect("scan");
        rows.into_iter()
            .map(|(key, _)| String::from_utf8(key).expect("a name"))
            .collect()
    }

    /// Whether each of the two trees holds `entry`.
    fn holds(&self, entry: u64) -> [bool; 2] {
        trees(self.member).map(|part| {
            self.engine
                .get(part, &key(entry))
                .expect("get")
                .is_some_and(|value| *value == *b"x")
        })
    }
}

/// The journal's segments with the index each begins at, oldest first.
fn segments(dir: &std::path::Path) -> Vec<(u64, std::path::PathBuf)> {
    crate::oplog::tailer::list_segments(&[dir.to_path_buf()]).expect("segments")
}

/// Assert that both of two opens refuse the store for the entries from
/// `lost` on and leave its journals and its marker as they are.
fn assert_refused_unchanged(config: &StorageConfig, member: bool, lost: u64, case: &str) {
    let before = recovery_files(config);
    for open in 0..2 {
        let refused = Store::open(config, member).err();
        assert!(
            matches!(
                refused,
                Some(StorageError::CoverageUnprovable { from, .. }) if from == lost
            ),
            "{case}, open {open}: entries from {lost} are lost, got {refused:?}"
        );
        assert!(
            recovery_files(config) == before,
            "{case}, open {open}: the refused store changed"
        );
    }
}

/// The end of the journal is gone, its newest segments or all of it, while a
/// table holds what a lost entry wrote to one tree and nothing holds what it
/// wrote to the other. The first open refuses the store. Before, that open
/// took the shorter journal for whole and went on past the indices it could
/// not read, leaving the entry half applied.
#[test]
fn a_journal_that_lost_its_end_below_a_table_is_refused() {
    for member in [true, false] {
        for all in [true, false] {
            let case = format!("member {member}, all lost {all}");
            let rig = PowerRig::new();
            let mut config = rig.config();
            config.oplog_segment_max_entries = 2;
            let store = Store::open(&config, member).expect("open");
            for _ in 0..5 {
                store.write();
            }
            let [flushed, _] = trees(member);
            store.engine.persist_partition(flushed).expect("flush");
            rig.cut(store.engine);

            let segments = segments(&journal_dir(&config, member));
            assert!(segments.len() >= 3, "{case}: {segments:?}");
            // Two: the newest may be begun and hold no entry yet.
            let kept = if all { 0 } else { segments.len() - 2 };
            for (_, path) in &segments[kept..] {
                std::fs::remove_file(path).expect("lose a segment");
            }
            assert_refused_unchanged(&config, member, segments[kept].0, &case);
        }
    }
}

/// The journal lost its last entry, a row of a columnar table, and only that
/// table shows there was one: the first open refuses the store. Before, that
/// open gave the lost index to the next row; the table still held the marker
/// of the lost one, so after a crash the replay took the new row for held and
/// left out a row the store had acknowledged.
#[cfg(feature = "columnar")]
#[test]
fn a_journal_that_lost_a_row_its_table_still_holds_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    // Every entry in a segment of its own.
    config.oplog_segment_max_entries = 1;
    let store = Store::open(&config, false).expect("open");
    store.write();
    let lost = store.next_index();
    store.insert("Trade", "held");
    store
        .engine
        .flush_columnar_table("Trade")
        .expect("flush the table");
    rig.cut(store.engine);
    let segments = segments(&journal_dir(&config, false));
    assert!(
        segments.iter().any(|(begins, _)| *begins == lost),
        "{segments:?}"
    );
    for (_, path) in segments.iter().filter(|(begins, _)| *begins >= lost) {
        std::fs::remove_file(path).expect("lose the segment");
    }

    let before = recovery_files(&config);
    for open in 0..2 {
        match Store::open(&config, false) {
            Err(StorageError::CoverageUnprovable { from, .. }) => {
                assert_eq!(from, lost, "open {open}");
            }
            Err(e) => panic!("open {open}: refused for another reason: {e}"),
            // What admitting the store costs its next acknowledged row.
            Ok(store) => {
                assert_eq!(store.next_index(), lost, "open {open}");
                store.insert("Trade", "acknowledged");
                rig.cut(store.engine);
                let store = Store::open(&config, false).expect("open after the row");
                panic!(
                    "open {open}: admitted; with the row acknowledged after it the table has {:?}",
                    store.rows("Trade")
                );
            }
        }
        assert!(
            recovery_files(&config) == before,
            "open {open}: the refused store changed"
        );
    }
}

/// A purge drops entries columnar tables say nothing of: one that took no row
/// since an earlier purge, one that never took any, one dropped and created
/// again. None of them has to account for the entries, so the store opens,
/// each table with its own rows, those only the journal holds included.
#[cfg(feature = "columnar")]
#[test]
fn a_purged_journal_opens_beside_tables_that_took_nothing_of_it() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    let store = Store::open(&config, false).expect("open");
    let purge = |store: &Store| {
        let purged = store.engine.oplog_purge_expired(4_000_000_000, u64::MAX);
        assert!(purged.expect("purge") > 0, "nothing was purged");
    };
    store
        .engine
        .create_columnar_table("Empty")
        .map(drop)
        .expect("create");
    store.insert("Idle", "early");
    store.insert("Again", "old");
    for _ in 0..4 {
        store.write();
    }
    purge(&store);
    store.engine.drop_columnar_table("Again").expect("drop");
    let last = store.next_index();
    for _ in 0..4 {
        store.write();
    }
    store.insert("Again", "new");
    purge(&store);
    store.insert("Idle", "late");
    rig.cut(store.engine);
    let left = segments(&journal_dir(&config, false));
    assert!(
        left.first().is_some_and(|(begins, _)| *begins > last),
        "the second purge left {left:?}"
    );

    for open in 0..2 {
        let store = Store::open(&config, false).unwrap_or_else(|e| panic!("open {open}: {e}"));
        assert_eq!(store.rows("Empty"), Vec::<String>::new(), "open {open}");
        assert_eq!(store.rows("Idle"), ["early", "late"], "open {open}");
        assert_eq!(store.rows("Again"), ["new"], "open {open}");
        assert_eq!(store.holds(last), [true, true], "open {open}");
        rig.cut(store.engine);
    }
}

/// A new table records that it holds nothing of the entries before it, so
/// those are made durable first, a volatile one included. Before, a power cut
/// right after the creation lost that entry below the table's record, and a
/// row given its index was never replayed.
#[cfg(feature = "columnar")]
#[test]
fn a_table_created_after_a_volatile_entry_keeps_its_rows() {
    let rig = PowerRig::new();
    let config = rig.config();
    let store = Store::open(&config, false).expect("open");
    let volatile = store.next_index();
    store.commit(Journal::Memory);
    store
        .engine
        .create_columnar_table("Trade")
        .map(drop)
        .expect("create");
    rig.cut(store.engine);

    let store = Store::open(&config, false).expect("open after the creation");
    store.insert("Trade", "acknowledged");
    rig.cut(store.engine);

    let store = Store::open(&config, false).expect("open after the row");
    assert_eq!(store.rows("Trade"), ["acknowledged"]);
    assert_eq!(store.holds(volatile), [true, true]);
    rig.cut(store.engine);
}

/// The last segment on disk was sealed, and entries inside it read as zeros
/// under its whole footer: a disk that kept a later write and lost an earlier
/// one. No later segment tells of the loss. With the lost entry's effect in a
/// table of one tree and missing from the other, the store is refused before
/// the segment is rewritten. With no trace of it anywhere, it may never have
/// been acknowledged: the store opens with every entry before it, in both
/// trees, and takes new ones.
#[test]
fn zeros_inside_the_last_sealed_segment_are_a_loss_only_where_a_tree_shows_it() {
    for member in [true, false] {
        for traced in [true, false] {
            let case = format!("member {member}, traced {traced}");
            let rig = PowerRig::new();
            let mut config = rig.config();
            config.oplog_segment_max_entries = 2;
            let store = Store::open(&config, member).expect("open");
            let first = store.next_index();
            let [flushed, _] = trees(member);
            let dir = journal_dir(&config, member);
            // Until a third segment holds an entry, so the second is sealed.
            while segments(&dir)
                .get(2)
                .is_none_or(|(third, _)| store.next_index() <= *third)
            {
                store.write();
                if traced {
                    store.engine.persist_partition(flushed).expect("flush");
                }
            }
            rig.cut(store.engine);

            let segments = segments(&dir);
            std::fs::remove_file(&segments[2].1).expect("lose the third segment");
            let (begins, sealed) = &segments[1];
            let mut bytes = std::fs::read(sealed).expect("read");
            let header = usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small");
            let ends: Vec<usize> = crate::oplog::segment::frame_ends(&bytes[header..])
                .into_iter()
                .map(|end| header + usize::try_from(end).expect("small"))
                .collect();
            bytes[ends[0]..ends[1]].fill(0);
            std::fs::write(sealed, bytes).expect("zero its second entry");
            let lost = begins + 1;
            assert!(first < lost, "{case}: no entry of the test's is before it");

            if traced {
                assert_refused_unchanged(&config, member, lost, &case);
                continue;
            }
            for open in 0..2 {
                let store = Store::open(&config, member)
                    .unwrap_or_else(|e| panic!("{case}, open {open}: {e}"));
                for entry in first..lost {
                    assert_eq!(
                        store.holds(entry),
                        [true, true],
                        "{case}, open {open}: {entry}"
                    );
                }
                if open == 0 {
                    assert_eq!(store.holds(lost), [false, false], "{case}: {lost}");
                    store.write();
                } else {
                    assert_eq!(
                        store.holds(lost),
                        [true, true],
                        "{case}: the entry written anew"
                    );
                }
                rig.cut(store.engine);
            }
        }
    }
}
