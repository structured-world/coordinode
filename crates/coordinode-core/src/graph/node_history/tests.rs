#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::graph::node::{NodeId, NodeRecord, PropertyValue, VersionBounds};
use crate::schema::label_id::LabelId;

fn label(raw: u32) -> LabelId {
    LabelId::new(raw).unwrap()
}

fn record(rate: i64, office: &str) -> NodeRecord {
    let mut r = NodeRecord::new(label(7));
    r.set(1, PropertyValue::Int(rate));
    r.set(2, PropertyValue::String(office.into()));
    r
}

const OPEN: VersionBounds = VersionBounds {
    valid_to: None,
    deleted: false,
};

fn ends(at: i64) -> VersionBounds {
    VersionBounds {
        valid_to: Some(at),
        deleted: false,
    }
}

/// The states of a block come back exactly as they went in, whether stored
/// whole or as a change from an earlier entry of the same block: equal
/// records, equal bounds, and the record's canonical bytes unchanged.
#[test]
fn a_block_reconstructs_every_state_it_holds() {
    let states = [
        (0, record(100, "A"), ends(10)),
        (10, record(150, "A"), ends(20)),
        (20, record(150, "B"), OPEN),
    ];
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    for (valid_from, rec, bounds) in &states {
        builder
            .push_state(*valid_from, None, rec, *bounds)
            .expect("fits");
    }
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    assert_eq!(block.len(), 3);
    for (i, (valid_from, rec, bounds)) in states.iter().enumerate() {
        let entry = u16::try_from(i).unwrap();
        let state = block.state(entry, BlockLimits::DEFAULT).unwrap();
        assert_eq!(block.valid_from(entry).unwrap(), *valid_from);
        match state {
            EntryState::State {
                bounds: got,
                record: got_record,
            } => {
                assert_eq!(got, *bounds);
                assert_eq!(&got_record, rec);
                assert_eq!(got_record.to_msgpack().unwrap(), rec.to_msgpack().unwrap());
            }
            EntryState::Removed => panic!("entry {i} came back removed"),
        }
    }
}

/// A later state that differs from an earlier one in one property is stored
/// as a change, not a second whole record: the block is smaller than one
/// holding every state whole.
#[test]
fn a_small_change_is_stored_as_a_delta() {
    let mut big = NodeRecord::new(label(7));
    big.set(1, PropertyValue::String("x".repeat(4096)));
    let mut next = big.clone();
    next.set(2, PropertyValue::Int(1));

    let mut deltas = BlockBuilder::new(BlockLimits::DEFAULT);
    deltas.push_state(0, None, &big, ends(10)).unwrap();
    deltas.push_state(10, None, &next, OPEN).unwrap();
    let with_delta = deltas.encode().unwrap();

    let mut whole = BlockBuilder::new(BlockLimits::DEFAULT);
    whole.push_anchor(0, None, &big, ends(10)).unwrap();
    whole.push_anchor(10, None, &next, OPEN).unwrap();
    let all_whole = whole.encode().unwrap();

    assert!(
        with_delta.len() < all_whole.len() / 2 + 512,
        "{} bytes with a delta against {} whole",
        with_delta.len(),
        all_whole.len()
    );
    let block = HistoryBlock::decode(&with_delta).unwrap();
    assert!(matches!(
        block.kind(1).unwrap(),
        EntryKind::Delta { base: 0 }
    ));
}

/// A removal and a deletion state are distinct entries: a removal has no
/// state at all, a deletion is a state flagged as such.
#[test]
fn a_removal_and_a_deletion_stay_distinct() {
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    let deleted = VersionBounds {
        valid_to: None,
        deleted: true,
    };
    let state = record(1, "A");
    builder.push_state(5, None, &state, deleted).unwrap();
    builder.push_removed(9, None).unwrap();
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    assert!(matches!(
        block.state(0, BlockLimits::DEFAULT).unwrap(),
        EntryState::State { bounds, .. } if bounds.deleted
    ));
    assert!(matches!(
        block.state(1, BlockLimits::DEFAULT).unwrap(),
        EntryState::Removed
    ));
}

/// An entry carries the commit that asserted it, or none when the block's
/// own commit asserted it.
#[test]
fn an_entry_names_its_commit_or_the_blocks_own() {
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    let states = [record(1, "A"), record(2, "A")];
    builder.push_state(0, Some(42), &states[0], OPEN).unwrap();
    builder.push_state(1, None, &states[1], OPEN).unwrap();
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    assert_eq!(block.commit(0).unwrap(), Some(42));
    assert_eq!(block.commit(1).unwrap(), None);
}

/// A chain of changes never grows past the limit: the builder starts a new
/// whole entry before it would.
#[test]
fn the_builder_bounds_the_chain_of_changes() {
    let limits = BlockLimits {
        max_chain: 2,
        ..BlockLimits::DEFAULT
    };
    let mut builder = BlockBuilder::new(limits);
    let states: Vec<_> = (0..7).map(|i| record(i, "A")).collect();
    for (i, state) in (0..).zip(&states) {
        builder.push_state(i, None, state, OPEN).unwrap();
    }
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    for i in 0..7 {
        assert!(block.chain_len(i).unwrap() <= 2, "entry {i}");
        block.state(i, limits).unwrap();
    }
}

/// A block full by entry count or by bytes refuses the next entry instead of
/// growing past its bound; the caller starts another block.
#[test]
fn a_full_block_refuses_the_next_entry() {
    let limits = BlockLimits {
        max_entries: 2,
        ..BlockLimits::DEFAULT
    };
    let states = [record(1, "A"), record(2, "A"), record(3, "A")];
    let mut builder = BlockBuilder::new(limits);
    builder.push_state(0, None, &states[0], OPEN).unwrap();
    builder.push_state(1, None, &states[1], OPEN).unwrap();
    assert_eq!(
        builder.push_state(2, None, &states[2], OPEN),
        Err(BlockError::Full)
    );

    let limits = BlockLimits {
        max_bytes: 64,
        ..BlockLimits::DEFAULT
    };
    let mut builder = BlockBuilder::new(limits);
    let mut big = NodeRecord::new(label(7));
    big.set(1, PropertyValue::String("y".repeat(200)));
    // A state larger than a block still gets a block of its own, but
    // nothing more fits beside it.
    builder.push_anchor(0, None, &big, OPEN).unwrap();
    assert_eq!(
        builder.push_anchor(1, None, &states[0], OPEN),
        Err(BlockError::Full)
    );
}

/// Bytes that are no block, a delta whose base is not earlier in the block,
/// and a chain deeper than the reader allows are refused, never decoded into
/// some other state.
#[test]
fn a_malformed_block_is_refused() {
    assert!(HistoryBlock::decode(&[]).is_err());
    assert!(HistoryBlock::decode(&[0xff, 0, 0]).is_err());

    let states = [record(1, "A"), record(2, "A")];
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    builder.push_state(0, None, &states[0], OPEN).unwrap();
    builder.push_state(1, None, &states[1], OPEN).unwrap();
    let mut bytes = builder.encode().unwrap();
    // Cut the block short: the last entry no longer decodes.
    bytes.truncate(bytes.len() - 3);
    assert!(HistoryBlock::decode(&bytes).is_err());

    let limits = BlockLimits {
        max_chain: 3,
        ..BlockLimits::DEFAULT
    };
    let mut builder = BlockBuilder::new(limits);
    let states: Vec<_> = (0..4).map(|i| record(i, "A")).collect();
    for (i, state) in (0..).zip(&states) {
        builder.push_state(i, None, state, OPEN).unwrap();
    }
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    let strict = BlockLimits {
        max_chain: 1,
        ..BlockLimits::DEFAULT
    };
    assert_eq!(block.state(3, strict), Err(BlockError::ChainTooLong));
}

/// The delta between two records applied to the first gives the second, for
/// changed, added and removed properties, undeclared ones and labels.
#[test]
fn a_record_delta_round_trips() {
    let mut a = NodeRecord::with_labels(vec![label(1), label(4)]);
    a.set(1, PropertyValue::Int(1));
    a.set(2, PropertyValue::String("keep".into()));
    a.set(3, PropertyValue::Bool(true));
    a.set_extra("loose", PropertyValue::Int(5));

    let mut b = NodeRecord::with_labels(vec![label(1), label(9)]);
    b.set(1, PropertyValue::Int(2));
    b.set(2, PropertyValue::String("keep".into()));
    b.set(4, PropertyValue::Float(0.5));
    b.set_extra("other", PropertyValue::Int(6));

    let stored = |from: &NodeRecord, to: &NodeRecord| {
        let change = RecordChange::between(from, to);
        let bytes = rmp_serde::to_vec(&change).unwrap();
        assert_eq!(change.encoded_len().unwrap(), bytes.len());
        RecordDelta::decode(&bytes).unwrap()
    };
    assert_eq!(stored(&a, &b).apply(a.clone()), b);
    // Identical records give an empty delta.
    assert_eq!(stored(&a, &a), RecordDelta::default());
    // Removing the last undeclared property leaves none, as the record
    // encodes when it never had one.
    let mut c = a.clone();
    c.extra = None;
    let back = stored(&a, &c).apply(a.clone());
    assert_eq!(back.extra, None);
}

/// A block takes no more than it says it will, and a state read back from it
/// no more than its bound, whole or through a chain of changes: many new
/// properties, declared or not, and long ones. Bytes cut short have no bound.
#[test]
fn a_block_and_its_states_stay_within_their_bounds() {
    let mut states = vec![record(1, "A")];
    // What no change repeats, so that each of them is smaller than its state.
    states[0].set(3, PropertyValue::String("y".repeat(1000)));
    for step in 1..6u32 {
        let mut next = states[states.len() - 1].clone();
        for field in 0..step * 40 {
            next.set(100 * step + field, PropertyValue::Int(i64::from(field)));
            next.set_extra(format!("p{step}_{field}"), PropertyValue::Bool(true));
        }
        next.set(1, PropertyValue::String("x".repeat(1000 * step as usize)));
        next.remove(100 * step);
        states.push(next);
    }
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    for (at, state) in (0..).zip(&states) {
        builder.push_state(at, None, state, OPEN).unwrap();
    }
    let bytes = builder.encode().unwrap();
    assert!(bytes.capacity() <= builder.bytes());
    let block = HistoryBlock::decode(&bytes).unwrap();
    assert_eq!(block.chain_len(5).unwrap(), 5);
    for (entry, state) in (0..).zip(&states) {
        let bound = block.state_bound(entry, BlockLimits::DEFAULT).unwrap() as u64;
        let EntryState::State { record, .. } = block.state(entry, BlockLimits::DEFAULT).unwrap()
        else {
            panic!("entry {entry} came back removed");
        };
        assert_eq!(&record, state);
        let held = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
        assert!(held <= bound, "entry {entry}: {held} held of {bound}");
    }
    let change = rmp_serde::to_vec(&RecordChange::between(&states[0], &states[1])).unwrap();
    for cut in 0..change.len() {
        assert!(
            matches!(
                RecordDelta::decode_bound(&change[..cut]),
                Err(BlockError::Record(_))
            ),
            "cut at {cut}"
        );
    }
}

/// The directory value names a block entry of its own commit's block or of
/// an explicit generation, or the time record; each round-trips, and the
/// tags of the released inline assertions are not directory values.
#[test]
fn a_directory_value_round_trips() {
    for value in [
        DirectoryValue::Block {
            generation: Generation::Own,
            part: 0,
            entry: 3,
        },
        DirectoryValue::Block {
            generation: Generation::Own,
            part: 2,
            entry: 65535,
        },
        DirectoryValue::Block {
            generation: Generation::Of(77),
            part: 1,
            entry: 0,
        },
        DirectoryValue::Time,
    ] {
        assert_eq!(DirectoryValue::decode(&value.encode()).unwrap(), value);
    }
    assert!(DirectoryValue::decode(&[0]).is_err());
    assert!(DirectoryValue::decode(&[1, 0]).is_err());
    assert!(DirectoryValue::decode(&[]).is_err());
}

/// Block keys sort by node and then generation; the time record and the time
/// index sort by valid start, then node, then commit, signed starts included.
#[test]
fn history_keys_round_trip_and_sort() {
    let node = NodeId::from_raw(9);
    let mut key = block_part_prefix(3, node, 1);
    assert!(key.starts_with(&block_key_prefix(3, node)));
    key.extend_from_slice(&5u64.to_be_bytes());
    assert_eq!(decode_block_key(&key), Some((3, node, 1, 5)));
    assert_eq!(block_key(3, node, 1, 5), key);
    // Parts of one generation sort before the next part, whatever the
    // generation; the node's blocks sort together.
    assert!(block_key(3, node, 0, u64::MAX) < block_key(3, node, 1, 0));
    assert!(block_key(3, node, 9, u64::MAX) < block_key(3, NodeId::from_raw(10), 0, 0));

    let early = time_record_key(3, -10, node, 1);
    let late = time_record_key(3, 10, NodeId::from_raw(1), 1);
    assert!(early < late);
    assert_eq!(decode_time_record_key(&early), Some((3, -10, node, 1)));
    assert_eq!(
        time_record_prefix(3, -10, node),
        early[..early.len() - 8].to_vec()
    );

    let index = time_index_key(3, 4, node, 2);
    assert_eq!(decode_time_index_key(&index), Some((3, 4, node, 2)));
    assert_ne!(index, time_record_key(3, 4, node, 2));
}

/// Each layout parses from its name and gives it back; another name is
/// refused.
#[test]
fn a_layout_parses_from_its_name() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        assert_eq!(HistoryLayout::parse(layout.name()), Some(layout));
    }
    assert_eq!(HistoryLayout::parse("Entity"), None);
    assert_eq!(HistoryLayout::default(), HistoryLayout::Entity);
}

/// A copy comes back as it went in with every combination of bounds,
/// pre-epoch ones included; no node record is taken for a copy, and bytes
/// of no copy are refused.
#[test]
fn a_node_copy_round_trips_and_is_told_from_a_record() {
    let state = record(5, "A").to_msgpack().unwrap();
    for (from, until) in [
        (None, None),
        (Some(-5), None),
        (None, Some(9)),
        (Some(1), Some(2)),
    ] {
        let copy = NodeCopy {
            from,
            until,
            base: from.unwrap_or(-1),
            revision: u64::MAX,
            record: state.clone(),
        };
        let bytes = copy.encode();
        assert!(is_node_copy(&bytes));
        assert_eq!(NodeCopy::decode(&bytes), Ok(copy));
    }
    assert!(!is_node_copy(&state), "a record is no copy");
    assert_eq!(NodeCopy::decode(&state), Err(UnknownNodeCopy));
    assert_eq!(
        NodeCopy::decode(&[NODE_COPY_TAG, 1, 4]),
        Err(UnknownNodeCopy)
    );
    assert_eq!(
        NodeCopy::decode(&[NODE_COPY_TAG, 1, 1, 0]),
        Err(UnknownNodeCopy)
    );
}

/// A copy covers exactly its half-open interval.
#[test]
fn a_node_copy_covers_its_interval() {
    let copy = NodeCopy {
        from: Some(10),
        until: Some(20),
        base: 10,
        revision: 1,
        record: Vec::new(),
    };
    let copy = copy.header();
    assert!(!copy.covers(9));
    assert!(copy.covers(10));
    assert!(copy.covers(19));
    assert!(!copy.covers(20));
}

/// Revision keys order by commit under one node and decode to it.
#[test]
fn revision_keys_order_by_commit() {
    let node = NodeId::from_raw(4);
    let key = |commit: u64| {
        let mut key = revision_prefix(2, node);
        key.extend_from_slice(&commit.to_be_bytes());
        key
    };
    assert!(key(1) < key(2));
    assert_eq!(decode_revision_key(&key(7)), Some((2, node, 7)));
    assert_eq!(decode_revision_key(&revision_prefix(2, node)), None);
}

/// A copy encoded straight into one bounded buffer is byte for byte the
/// copy encoded the plain way; one past its limit, or whose growth the
/// reservation refuses, is not encoded; the reservations together cover the
/// buffer's capacity; and the header reads back in place.
#[test]
fn a_value_is_a_copy_only_when_its_header_reads() {
    let copy = NodeCopy {
        from: Some(10),
        until: None,
        base: 10,
        revision: 3,
        record: record(5, "x").to_msgpack().unwrap(),
    }
    .encode();
    assert!(is_node_copy(&copy));
    // The copy tag alone, as damage may leave it: no copy, so a reader
    // refuses it as an undecodable record instead of passing it over.
    for damaged in [
        &[NODE_COPY_TAG][..],
        &[NODE_COPY_TAG, 0xFF],
        b"\xc1 not msgpack",
        &copy[..copy.len().min(10)],
    ] {
        assert!(!is_node_copy(damaged), "{damaged:?}");
    }
    assert!(!is_node_copy(&record(5, "x").to_msgpack().unwrap()));
}

#[test]
fn a_bounded_copy_encoding_matches_and_stops_at_its_bounds() {
    let header = NodeCopyHeader {
        from: Some(10),
        until: None,
        base: 10,
        revision: 3,
    };
    let state = record(5, &"x".repeat(1000));
    let plain = NodeCopy {
        from: header.from,
        until: header.until,
        base: header.base,
        revision: header.revision,
        record: state.to_msgpack().unwrap(),
    }
    .encode();
    let mut reserved = 0u64;
    let bounded = header
        .encode_bounded(&state, plain.len(), &mut |bytes| {
            reserved += bytes;
            true
        })
        .unwrap()
        .expect("fits its exact size");
    assert_eq!(bounded, plain);
    assert!(
        reserved >= bounded.capacity() as u64,
        "the buffer was reserved"
    );
    assert_eq!(
        header
            .encode_bounded(&state, plain.len() - 1, &mut |_| true)
            .unwrap(),
        None,
        "one byte short"
    );
    assert_eq!(
        header
            .encode_bounded(&state, plain.len(), &mut |bytes| bytes < 64)
            .unwrap(),
        None,
        "a refused growth"
    );
    let (read, rest) = NodeCopyHeader::read(&plain).unwrap();
    assert_eq!(read, header);
    assert_eq!(rest, state.to_msgpack().unwrap().as_slice());
}

/// What decoding a block takes is told from its bytes alone, for the list of
/// its entries as it is made; bytes too short for the entries they claim
/// claim no more room than they could fill.
#[test]
fn a_block_tells_what_decoding_it_takes() {
    let states: Vec<_> = (0..40).map(|rate| record(rate, "Oslo")).collect();
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    for (at, state) in (0..).zip(&states) {
        builder.push_state(at, None, state, ends(at + 1)).unwrap();
    }
    let bytes = builder.encode().unwrap();
    let block = HistoryBlock::decode(&bytes).unwrap();
    assert_eq!(
        HistoryBlock::decode_takes(&bytes),
        block.entries.capacity() * core::mem::size_of::<RawEntry<'_>>()
    );
    // The header alone claims forty entries and holds none.
    assert_eq!(HistoryBlock::decode_takes(&bytes[..BLOCK_HEADER]), 0);
    assert!(HistoryBlock::decode(&bytes[..BLOCK_HEADER]).is_err());
    assert_eq!(HistoryBlock::decode_takes(&[]), 0);
}
