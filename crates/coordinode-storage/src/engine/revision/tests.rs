use super::*;

/// A stamp round-trips: the payload comes back byte for byte, including an
/// empty one, and the revision with it.
#[test]
fn a_stamp_round_trips() {
    for payload in [&b""[..], b"x", b"a longer payload of a record"] {
        let value = stamp(payload, 0x0102_0304_0506_0708);
        assert_eq!(value.len(), payload.len() + STAMP_LEN);
        assert_eq!(split(&value), Some((payload, 0x0102_0304_0506_0708)));
        assert_eq!(payload_of(&value).expect("stamped"), payload);
    }
}

/// A value shorter than a stamp is not a stamped record: it is refused
/// rather than read as a short payload with an invented revision.
#[test]
fn a_value_shorter_than_a_stamp_is_refused() {
    assert_eq!(split(b"1234567"), None);
    assert!(payload_of(b"").is_err());
}

/// Only keys outside the reserved namespace of partitions that replace
/// their records carry a stamp.
#[test]
fn which_values_carry_a_stamp() {
    assert!(stamped(Partition::Node, b"node:1"));
    assert!(stamped(Partition::Idx, b"idx:1"));
    assert!(!stamped(Partition::Node, &[0x00, 1]), "reserved keys");
    assert!(!stamped(Partition::Adj, b"adj:1"), "folded records");
    assert!(!stamped(Partition::Counter, b"counter:1"), "folded records");
}

/// What a write stores is the payload with the stamp of its commit where the
/// key carries one, and the payload alone elsewhere, for values a slice holds
/// in itself and in a buffer, up to the length one becomes the other.
#[test]
fn a_write_stores_its_payload_with_its_stamp() {
    const REVISION: u64 = 0x0102_0304_0506_0708;
    for len in [0, 1, 11, 12, 13, 20, 21, 4096] {
        let payload: Vec<u8> = (0..len).map(|at| at as u8).collect();
        let written = |part, key: &[u8]| stored(part, key, &payload, REVISION).expect("in memory");
        assert_eq!(
            written(Partition::Node, b"node:1"),
            stamp(&payload, REVISION)
        );
        assert_eq!(written(Partition::Node, &[0x00, 1]), payload, "reserved");
        assert_eq!(written(Partition::Adj, b"adj:1"), payload, "folded");
    }
}
