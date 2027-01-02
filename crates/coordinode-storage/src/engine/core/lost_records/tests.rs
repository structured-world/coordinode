use lsm_tree::{SequenceNumberCounter, SharedSequenceNumberGenerator};

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, Tier};

/// Two trees of the deployment's records: the checkpoint's and the damaged one.
struct Trees {
    source: AnyTree,
    records: AnyTree,
    _root: tempfile::TempDir,
}

fn trees() -> Trees {
    let root = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        root.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let open = |dir: &str| {
        let seqno = SharedSequenceNumberGenerator::from(SequenceNumberCounter::new(100));
        config
            .tree_config_at(RECORDS, Path::new(dir), seqno, None)
            .open()
            .expect("open")
    };
    Trees {
        source: open("source"),
        records: open("records"),
        _root: root,
    }
}

/// Write `value` at `ts` as a commit stores it.
fn put(tree: &AnyTree, key: &str, value: &str, ts: SeqNo) {
    let stored = revision::stored(RECORDS, key.as_bytes(), value.as_bytes(), ts).expect("stored");
    tree.insert(key, stored, ts);
}

fn flush(tree: &AnyTree) {
    let lock = tree.get_flush_lock();
    tree.rotate_memtable();
    tree.flush(&lock, 0).expect("flush");
}

/// What a read of `key` at `snapshot` answers.
fn answer(tree: &AnyTree, key: &str, snapshot: SeqNo) -> Option<String> {
    let stored = tree.get(key, snapshot).expect("read")?;
    let payload = revision::payload_of(&stored).expect("a stamped record");
    Some(String::from_utf8(payload.to_vec()).expect("text"))
}

/// The lost records of the keys from `min` to `max`, as the source and
/// `entries` tell them.
fn lost(trees: &Trees, entries: &[OplogEntry], min: &str, max: &str) -> Option<LostRecords> {
    let ranges = vec![(min.as_bytes().to_vec(), max.as_bytes().to_vec())];
    let held = TreeCoverage::read(&trees.source, Domain::Journal).expect("coverage");
    LostRecords::read(&trees.source, &held, entries, ranges).expect("read")
}

/// Restore the records from `min` to `max`; how many were written again.
fn restore(trees: &Trees, min: &str, max: &str) -> usize {
    let mut lost = lost(trees, &[], min, max).expect("records restored one by one");
    let (written, replayed) = lost.restore(&trees.records, &[]).expect("restore");
    assert_eq!(replayed, 0);
    written
}

fn text(spans: &[Span]) -> Vec<(String, String)> {
    let text = |key: &[u8]| key.escape_ascii().to_string();
    spans.iter().map(|(s, e)| (text(s), text(e))).collect()
}

/// A version between two that survived is served to the snapshots that saw it,
/// and the newest one, which lies in a deeper table than what is written now,
/// is still the newest. Bug prevented: the lost version written alone answers
/// for the key, for the read stops at the first table that holds it.
#[test]
fn an_older_version_restored_does_not_hide_a_newer_one() {
    let trees = trees();
    for (value, ts) in [("one", 10), ("two", 20), ("three", 30)] {
        put(&trees.source, "k", value, ts);
        if ts != 20 {
            put(&trees.records, "k", value, ts);
        }
    }
    flush(&trees.records);

    assert_eq!(restore(&trees, "k", "k"), 1);
    for (snapshot, value) in [(11, "one"), (21, "two"), (31, "three"), (100, "three")] {
        assert_eq!(
            answer(&trees.records, "k", snapshot).as_deref(),
            Some(value),
            "at {snapshot}"
        );
    }
}

/// A record written after all both sources tell of it stays the newest.
#[test]
fn a_version_no_source_tells_stays_the_newest() {
    let trees = trees();
    put(&trees.source, "k", "one", 10);
    put(&trees.source, "k", "two", 20);
    put(&trees.records, "k", "later", 40);
    flush(&trees.records);

    assert_eq!(restore(&trees, "k", "k"), 1);
    assert_eq!(answer(&trees.records, "k", 21).as_deref(), Some("two"));
    assert_eq!(answer(&trees.records, "k", 100).as_deref(), Some("later"));
}

/// A record the damaged table said was removed is removed again, not left as
/// the older version that survived shows it.
#[test]
fn a_lost_removal_is_restored() {
    let trees = trees();
    put(&trees.source, "k", "one", 10);
    trees.source.remove("k", 20);
    put(&trees.records, "k", "one", 10);
    flush(&trees.records);

    assert_eq!(restore(&trees, "k", "k"), 1);
    assert_eq!(answer(&trees.records, "k", 11).as_deref(), Some("one"));
    assert_eq!(answer(&trees.records, "k", 100), None);
}

/// A record that stands is not written again, whether as committed or moved to
/// seqno 0 by a compaction, which the source has not run. Its neighbour is.
#[test]
fn a_record_that_stands_is_not_written_again() {
    let trees = trees();
    put(&trees.source, "p:settled", "whole", 10);
    put(&trees.source, "p:plain", "whole", 50);
    put(&trees.source, "p:lost", "gone", 12);
    put(&trees.records, "p:settled", "whole", 10);
    flush(&trees.records);
    trees.records.major_compact(u64::MAX, 25).expect("compact");
    assert_settled(&trees.records, "p:settled");
    put(&trees.records, "p:plain", "whole", 50);

    assert_eq!(
        restore(&trees, "p:lost", "p:settled"),
        1,
        "the lost record alone"
    );
    for (key, value) in [
        ("p:settled", "whole"),
        ("p:plain", "whole"),
        ("p:lost", "gone"),
    ] {
        assert_eq!(answer(&trees.records, key, 100).as_deref(), Some(value));
    }
}

/// The only version of `key` in `tree` is at seqno 0.
fn assert_settled(tree: &AnyTree, key: &str) {
    let history = history_of(tree, &[(b"a".to_vec(), b"z".to_vec())])
        .expect("read")
        .expect("one by one");
    assert_eq!(
        history.records[key.as_bytes()].keys().collect::<Vec<_>>(),
        [&0],
        "the compaction settled the record"
    );
}

/// A removal of a range that meets no lost one widens nothing.
#[test]
fn a_removed_range_apart_from_the_lost_one_widens_nothing() {
    let trees = trees();
    put(&trees.source, "c", "one", 10);
    // The first ends where the lost keys begin, the second begins right after
    // the last of them.
    trees.source.remove_range("a", "c", 20);
    trees.source.remove_range("f\0", "k", 21);
    let lost = lost(&trees, &[], "c", "f").expect("restored one by one");
    assert_eq!(text(&lost.spans), text(&[(b"c".to_vec(), b"f\0".to_vec())]));
    assert!(lost.history.removals.is_empty());
}

/// Each removal that meets the lost keys brings in all it took, and those
/// that meets in turn; one apart from all of them stays out.
#[test]
fn removed_ranges_that_meet_widen_the_lost_one_to_all_they_took() {
    let trees = trees();
    trees.source.remove_range("e", "h", 20);
    trees.source.remove_range("g", "m", 21);
    trees.source.remove_range("p", "r", 22);
    // On disk, a table of nothing but these holds a placeholder beside them.
    flush(&trees.source);
    let lost = lost(&trees, &[], "c", "f").expect("restored one by one");
    assert_eq!(text(&lost.spans), text(&[(b"c".to_vec(), b"m".to_vec())]));
    assert_eq!(lost.history.removals.len(), 2);
}

/// A source whose removal of `c` up to `m` took `d` and `k`; `e` was written
/// since.
fn with_a_removed_range() -> Trees {
    let trees = trees();
    put(&trees.source, "d", "in the lost range", 10);
    put(&trees.source, "k", "outside of it", 11);
    trees.source.remove_range("c", "m", 20);
    put(&trees.source, "e", "written since", 30);
    trees
}

/// A removal the lost table held is in force again for every key it took, one
/// outside the lost range included, and a snapshot from before it still sees
/// what it took.
#[test]
fn a_lost_removal_of_a_range_is_restored_for_every_key_it_took() {
    let trees = with_a_removed_range();
    put(&trees.records, "k", "outside of it", 11);
    put(&trees.records, "e", "written since", 30);
    flush(&trees.records);

    restore(&trees, "c", "f");
    for (key, before, now) in [
        ("d", Some("in the lost range"), None),
        ("k", Some("outside of it"), None),
        ("e", None, Some("written since")),
    ] {
        assert_eq!(answer(&trees.records, key, 15).as_deref(), before, "{key}");
        assert_eq!(answer(&trees.records, key, 100).as_deref(), now, "{key}");
    }
}

/// A record written after the removal that a compaction moved to seqno 0
/// stays when the removal is restored. Bug prevented: the removal written
/// again as one hides that record.
#[test]
fn a_restored_removal_of_a_range_spares_a_record_settled_since() {
    let trees = with_a_removed_range();
    put(&trees.records, "e", "written since", 30);
    flush(&trees.records);
    trees.records.major_compact(u64::MAX, 40).expect("compact");
    assert_settled(&trees.records, "e");
    put(&trees.records, "k", "outside of it", 11);
    flush(&trees.records);

    restore(&trees, "c", "f");
    for (key, now) in [("d", None), ("k", None), ("e", Some("written since"))] {
        assert_eq!(answer(&trees.records, key, 100).as_deref(), now, "{key}");
    }
}

/// A removal that reaches the member's own records from the lost range is not
/// restored record by record: no source tells those.
#[test]
fn a_removed_range_that_reaches_the_members_records_is_not_followed() {
    let trees = trees();
    trees.source.remove_range("c", "n", 20);
    assert!(lost(&trees, &[], "c", "f").is_none());
}

#[test]
fn spans_that_meet_are_read_once() {
    let span = |start: &str, end: &str| (start.as_bytes().to_vec(), end.as_bytes().to_vec());
    assert_eq!(
        joined(vec![
            span("m", "p"),
            span("a", "f"),
            span("b", "c"),
            span("f", "h"),
        ]),
        [span("a", "h"), span("m", "p")]
    );
    assert!(joined(Vec::new()).is_empty());
}
