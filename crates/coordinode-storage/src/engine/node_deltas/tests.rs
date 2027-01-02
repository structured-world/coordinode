use super::NodeDeltas;

fn staged(entries: &[(&[u8], &[u8])]) -> NodeDeltas {
    let mut deltas = NodeDeltas::default();
    for (key, operand) in entries {
        deltas.push(key.to_vec(), operand.to_vec());
    }
    deltas
}

fn of<'d>(deltas: &'d NodeDeltas, key: &'d [u8]) -> Vec<&'d [u8]> {
    deltas.of(key).collect()
}

/// A record's deltas come in the order they were staged, past the count one
/// byte of a place holds, whatever is staged for others between. Bug
/// prevented: places compared as text or little-endian put the 256th first.
#[test]
fn a_records_deltas_keep_their_order() {
    let mut deltas = NodeDeltas::default();
    for at in 0..600u32 {
        deltas.push(b"b".to_vec(), at.to_be_bytes().to_vec());
        deltas.push(b"a".to_vec(), vec![0]);
    }
    let read: Vec<u32> = deltas
        .of(b"b")
        .filter_map(|operand| operand.first_chunk().copied())
        .map(u32::from_be_bytes)
        .collect();
    assert_eq!(read, (0..600).collect::<Vec<_>>());
    assert_eq!((deltas.len(), deltas.of(b"c").count()), (1200, 0));
}

/// Keys that begin with one another are different records, wherever their
/// places sort: neither reads or removes the other's.
#[test]
fn a_key_does_not_take_the_deltas_of_a_longer_one() {
    let long = [b"k".as_slice(), &[0; 8]].concat();
    let mut deltas = staged(&[(b"k", b"1"), (&long, b"2"), (b"k", b"3"), (b"", b"4")]);
    assert_eq!(of(&deltas, b"k"), [b"1", b"3"]);
    assert_eq!(of(&deltas, &long), [b"2"]);
    assert_eq!(of(&deltas, b""), [b"4"]);

    deltas.remove(b"k", |_, _, _| ());
    assert_eq!(of(&deltas, b"k"), [b""; 0]);
    let left: Vec<_> = deltas.iter().collect();
    assert_eq!(left, [(b"".as_slice(), b"4".as_slice()), (&long, b"2")]);
}

/// What is removed is told with the place it was staged at, the bytes it held
/// and those of its operand alone, and one staged later still comes after all
/// of them. Bug prevented: a place given out twice made a new delta an earlier
/// statement's.
#[test]
fn a_removed_place_is_not_given_out_again() {
    let mut deltas = staged(&[(b"a", b"1"), (b"b", b"22"), (b"a", b"333")]);
    let mut gone = Vec::new();
    deltas.remove(b"a", |place, bytes, operand| {
        gone.push((place, bytes, operand));
    });
    assert_eq!(gone, [(0, 1 + 8 + 1, 1), (2, 1 + 8 + 3, 3)]);
    assert_eq!(deltas.next_place(), 3);
    let mut again = 0;
    deltas.remove(b"a", |_, _, _| again += 1);
    assert_eq!(again, 0, "removed twice");

    deltas.push(b"a".to_vec(), b"4".to_vec());
    gone.clear();
    deltas.remove(b"a", |place, bytes, operand| {
        gone.push((place, bytes, operand));
    });
    assert_eq!(gone, [(3, 10, 1)]);
}

/// Taken out, each delta has its record's key alone, a record's own in
/// order, and nothing is left.
#[test]
fn taken_deltas_carry_the_keys_they_were_staged_under() {
    let mut deltas = staged(&[(b"b", b"1"), (b"a", b"2"), (b"b", b"3")]);
    let taken: Vec<_> = deltas.take().collect();
    let expected = [(b"a", b"2"), (b"b", b"1"), (b"b", b"3")];
    assert_eq!(taken, expected.map(|(k, o)| (k.to_vec(), o.to_vec())));
    assert!(deltas.is_empty());
    assert_eq!(deltas.iter().count(), 0);
}

/// A key is paid for with its place, or with the room it came with when that
/// is more.
#[test]
fn a_staged_key_takes_what_it_is_told_to() {
    for room in [3, 11, 64] {
        let mut key = Vec::with_capacity(room);
        key.extend_from_slice(b"key");
        let told = NodeDeltas::key_bytes(&key);
        assert_eq!(told, room.max(11));
        let mut deltas = NodeDeltas::default();
        deltas.push(key, Vec::new());
        deltas.remove(b"key", |_, bytes, _| assert_eq!(bytes, told));
    }
}
