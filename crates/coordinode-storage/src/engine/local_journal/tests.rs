use super::*;

/// Only a bound a compaction recorded proves anything: no base, or one that
/// carries none, proves nothing, whatever index the base itself reaches.
#[test]
fn a_base_proves_for_other_trees_only_the_bound_it_carries() {
    let five = 5u64.to_be_bytes();
    for (base, bound) in [
        (None, 0),
        (Some((9, [].as_slice())), 0),
        (Some((9, five.as_slice())), 5),
        (Some((5, five.as_slice())), 5),
    ] {
        let read = recorded_bound(base);
        assert!(
            matches!(read, Ok(read) if read == bound),
            "{base:?}: {read:?}"
        );
    }
}

/// A payload that is no bound, or one past the base it lies in, is damage:
/// the open fails on it instead of reading it as nothing recorded.
#[test]
fn a_damaged_bound_is_an_error() {
    let six = 6u64.to_be_bytes();
    for payload in [&six[..7], &[0; 9], six.as_slice()] {
        let read = recorded_bound(Some((5, payload)));
        assert!(
            matches!(read, Err(StorageError::Serialization(_))),
            "{payload:?}: {read:?}"
        );
    }
}
