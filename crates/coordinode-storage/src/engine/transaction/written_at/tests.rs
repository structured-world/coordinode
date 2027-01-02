use super::*;

/// A lent key finds what the owned one does, in every partition and next to
/// keys it is a prefix of, and a range starts where the owned one does.
/// Prevents an order of lent keys that differs from that of the map, which
/// would lose a transaction its own writes.
#[test]
fn a_lent_key_finds_what_the_owned_one_does() {
    let parts = [Partition::Node, Partition::Adj, Partition::EdgeProp];
    let keys: [&[u8]; 6] = [b"", b"a", b"a\0", b"ab", b"b", b"\xff"];
    let mut writes = WriteBuffer::new();
    for part in parts {
        // Every other one is written, one of them a removal.
        for (at, key) in keys.iter().enumerate().step_by(2) {
            writes.insert((part, key.to_vec()), (at != 2).then(|| key.to_vec()));
        }
    }
    for part in parts {
        for key in keys {
            let owned = (part, key.to_vec());
            assert_eq!(written_at(&writes, part, key), writes.get(&owned));
            let lent: Vec<_> = written_from(&writes, part, key).collect();
            let whole: Vec<_> = writes.range(owned..).collect();
            assert_eq!(lent, whole, "{part:?} {key:?}");
        }
    }
    assert_eq!(written_at(&writes, Partition::Schema, b"a"), None);
}
