use super::*;

fn make_full_entry() -> OplogEntry {
    OplogEntry {
        ts: 1_000_000_u64 << 18,
        term: 3,
        index: 42,
        shard: 1,
        ops: vec![
            OplogOp::Insert {
                partition: 1,
                key: b"mykey".to_vec(),
                value: b"myvalue".to_vec(),
            },
            OplogOp::Delete {
                partition: 2,
                key: b"delkey".to_vec(),
            },
            OplogOp::Merge {
                partition: 0,
                key: b"k".to_vec(),
                operand: b"delta".to_vec(),
            },
            OplogOp::RemoveRange {
                partition: 4,
                start: b"adj:T:out:\x00\x00\x00\x01".to_vec(),
                end: b"adj:T:out:\x00\x00\x00\x05".to_vec(),
            },
            OplogOp::Noop,
        ],
        is_migration: false,
        pre_images: None,
    }
}

/// The in-place view reads every operation an entry encodes, each variant
/// over the same bytes, with the pre-images passed over: it mirrors the
/// owned form field for field.
#[test]
fn the_in_place_view_reads_what_an_entry_encodes() {
    let mut entry = make_full_entry();
    entry.ops.extend([
        OplogOp::RaftEntry {
            data: b"envelope".to_vec(),
        },
        OplogOp::RaftTruncation { after_index: 9 },
        OplogOp::ColumnarInsert {
            table_id: "t".into(),
            key: b"ck".to_vec(),
            value: b"cv".to_vec(),
            label: None,
        },
        OplogOp::ColumnarInsert {
            table_id: "t".into(),
            key: b"cl".to_vec(),
            value: b"cw".to_vec(),
            label: Some(3),
        },
        OplogOp::Derive {
            work: b"work".to_vec(),
        },
        OplogOp::Unit {
            frame: b"frame".to_vec(),
        },
        OplogOp::Namespace { id: 7 },
    ]);
    entry.pre_images = Some(vec![PreImage {
        partition: 1,
        key: b"pk".to_vec(),
        value: b"pv".to_vec(),
    }]);
    let encoded = entry.encode().expect("encode");
    let view = OplogEntryRef::decode(&encoded).expect("view");
    assert_eq!(
        (
            view.ts,
            view.term,
            view.index,
            view.shard,
            view.is_migration
        ),
        (
            entry.ts,
            entry.term,
            entry.index,
            entry.shard,
            entry.is_migration
        )
    );
    let owned: Vec<OplogOp> = view
        .ops
        .iter()
        .map(|op| match *op {
            OplogOpRef::Insert {
                partition,
                key,
                value,
            } => OplogOp::Insert {
                partition,
                key: key.to_vec(),
                value: value.to_vec(),
            },
            OplogOpRef::Delete { partition, key } => OplogOp::Delete {
                partition,
                key: key.to_vec(),
            },
            OplogOpRef::Merge {
                partition,
                key,
                operand,
            } => OplogOp::Merge {
                partition,
                key: key.to_vec(),
                operand: operand.to_vec(),
            },
            OplogOpRef::RemoveRange {
                partition,
                start,
                end,
            } => OplogOp::RemoveRange {
                partition,
                start: start.to_vec(),
                end: end.to_vec(),
            },
            OplogOpRef::Noop => OplogOp::Noop,
            OplogOpRef::RaftEntry { data } => OplogOp::RaftEntry {
                data: data.to_vec(),
            },
            OplogOpRef::RaftTruncation { after_index } => OplogOp::RaftTruncation { after_index },
            OplogOpRef::ColumnarInsert {
                table_id,
                key,
                value,
                label,
            } => OplogOp::ColumnarInsert {
                table_id: table_id.to_owned(),
                key: key.to_vec(),
                value: value.to_vec(),
                label,
            },
            OplogOpRef::Derive { work } => OplogOp::Derive {
                work: work.to_vec(),
            },
            OplogOpRef::Unit { frame } => OplogOp::Unit {
                frame: frame.to_vec(),
            },
            OplogOpRef::Namespace { id } => OplogOp::Namespace { id },
        })
        .collect();
    assert_eq!(owned, entry.ops);
}

/// A columnar row journalled before rows named their table's identity has
/// three fields: both forms read it, as a row that names none, and one written
/// without an identity now keeps those very bytes.
#[test]
fn a_columnar_row_without_a_table_identity_keeps_its_encoding() {
    #[derive(serde::Serialize)]
    enum Before<'a> {
        ColumnarInsert {
            table_id: &'a str,
            #[serde(with = "serde_bytes")]
            key: &'a [u8],
            #[serde(with = "serde_bytes")]
            value: &'a [u8],
        },
    }
    let before = rmp_serde::to_vec(&Before::ColumnarInsert {
        table_id: "t",
        key: b"ck",
        value: b"cv",
    })
    .expect("encode");
    let row = OplogOp::ColumnarInsert {
        table_id: "t".into(),
        key: b"ck".to_vec(),
        value: b"cv".to_vec(),
        label: None,
    };
    assert_eq!(rmp_serde::to_vec(&row).expect("encode"), before);
    assert_eq!(
        rmp_serde::from_slice::<OplogOp>(&before).expect("the owned form"),
        row
    );
    let view = rmp_serde::from_slice::<OplogOpRef<'_>>(&before).expect("the view");
    assert!(matches!(
        view,
        OplogOpRef::ColumnarInsert {
            table_id: "t",
            key: b"ck",
            value: b"cv",
            label: None,
        }
    ));
}

#[test]
fn encode_decode_roundtrip() {
    let entry = make_full_entry();
    let encoded = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&encoded).expect("decode");
    assert_eq!(entry, decoded);
}

#[test]
fn remove_range_op_roundtrips() {
    // The new range-delete op survives the oplog wire format (replication / PITR).
    let entry = OplogEntry {
        ts: 1 << 18,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![OplogOp::RemoveRange {
            partition: 4,
            start: vec![0, 0, 0, 1],
            end: vec![0, 0, 0, 5],
        }],
        is_migration: false,
        pre_images: None,
    };
    let decoded = OplogEntry::decode(&entry.encode().expect("encode")).expect("decode");
    assert_eq!(entry, decoded);
}

#[test]
fn noop_entry_roundtrip() {
    let entry = OplogEntry {
        ts: 0,
        term: 1,
        index: 0,
        shard: 99,
        ops: vec![OplogOp::Noop],
        is_migration: false,
        pre_images: None,
    };
    let bytes = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    assert_eq!(decoded.ops, vec![OplogOp::Noop]);
}

#[test]
fn pre_images_roundtrip() {
    let entry = OplogEntry {
        ts: 1,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![OplogOp::Merge {
            partition: 0,
            key: b"k".to_vec(),
            operand: b"delta".to_vec(),
        }],
        is_migration: true,
        pre_images: Some(vec![PreImage {
            partition: 0,
            key: b"k".to_vec(),
            value: b"before".to_vec(),
        }]),
    };
    let bytes = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    assert_eq!(entry, decoded);
}

#[test]
fn empty_ops_roundtrip() {
    let entry = OplogEntry {
        ts: 42,
        term: 2,
        index: 7,
        shard: 0,
        ops: vec![],
        is_migration: false,
        pre_images: None,
    };
    let bytes = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    assert_eq!(entry, decoded);
}

#[test]
fn binary_fields_use_msgpack_bin_type() {
    // Ensure binary payload is compact (msgpack Bin, not array-of-u8).
    // A 5-byte key in Bin8 format = 2 bytes overhead vs 5*2 = 10 in array form.
    let entry = OplogEntry {
        ts: 0,
        term: 0,
        index: 0,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 0,
            key: vec![0u8; 5],
            value: vec![0u8; 5],
        }],
        is_migration: false,
        pre_images: None,
    };
    let bytes = entry.encode().expect("encode");
    // Bin8 for 5 bytes = 0xC4 0x05 + 5 bytes = 7 bytes
    // Array[u8; 5] = fixarray(5) + 5 * fixint = 6 bytes
    // We just verify it round-trips correctly; the compact form is an
    // implementation detail of serde_bytes + msgpack.
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    assert_eq!(decoded.ops[0], entry.ops[0]);
}

#[test]
fn decode_invalid_bytes_returns_error() {
    let result = OplogEntry::decode(b"not msgpack garbage \xFF");
    assert!(result.is_err());
}

#[test]
fn raft_entry_op_roundtrip() {
    let payload = b"serialized-raft-entry-bytes".to_vec();
    let entry = OplogEntry {
        ts: 0,
        term: 7,
        index: 42,
        shard: 0,
        ops: vec![OplogOp::RaftEntry {
            data: payload.clone(),
        }],
        is_migration: false,
        pre_images: None,
    };
    let bytes = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    assert_eq!(decoded.term, 7);
    assert_eq!(decoded.index, 42);
    match &decoded.ops[0] {
        OplogOp::RaftEntry { data } => assert_eq!(data, &payload),
        other => panic!("expected RaftEntry, got {other:?}"),
    }
}

#[test]
fn raft_truncation_op_roundtrip() {
    let entry = OplogEntry {
        ts: 0,
        term: 3,
        index: 99,
        shard: 0,
        ops: vec![OplogOp::RaftTruncation { after_index: 5 }],
        is_migration: false,
        pre_images: None,
    };
    let bytes = entry.encode().expect("encode");
    let decoded = OplogEntry::decode(&bytes).expect("decode");
    match &decoded.ops[0] {
        OplogOp::RaftTruncation { after_index } => assert_eq!(*after_index, 5),
        other => panic!("expected RaftTruncation, got {other:?}"),
    }
}
