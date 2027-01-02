use super::*;
use coordinode_core::schema::label_id::LabelId;

fn id(raw: u32) -> LabelId {
    LabelId::new(raw).expect("a label id is never zero")
}

fn carriers(implying: &[u32]) -> Option<LabelCarriers> {
    Some(LabelCarriers {
        label: id(1),
        implying: implying.iter().copied().map(id).collect(),
    })
}

/// The first look after a failure is asked for at once, the next ones ever
/// further apart and never further than the longest pause.
#[test]
fn looks_that_keep_failing_are_spaced_out_to_a_bound() {
    use core::time::Duration;
    let paused: Vec<u128> = (1..=8).map(|n| pause_after(n).as_millis()).collect();
    assert_eq!(paused, [0, 50, 100, 200, 400, 800, 1000, 1000]);
    assert_eq!(pause_after(u32::MAX), LONGEST_PAUSE);

    let changes = HeldChanges::default();
    assert_eq!(changes.ask_again(), None, "nothing failed");
    for _ in 0..8 {
        changes.looked(true);
    }
    let left = changes.ask_again().expect("not due yet");
    assert!(left > Duration::ZERO && left <= LONGEST_PAUSE, "{left:?}");
    assert!(
        changes.ask_again().is_some(),
        "asking early takes nothing from who asks in time"
    );
    changes.looked(false);
    assert_eq!(changes.ask_again(), None, "the look succeeded");
    // Counted afresh: the next failure is asked for at once again.
    changes.looked(true);
    assert_eq!(changes.ask_again(), None);
}

/// A failed look wakes who waits for the index; one that succeeded, or that
/// the index refused, changed nothing they wait for.
#[test]
fn a_failed_look_wakes_the_waiting() {
    let changes = HeldChanges::default();
    let seen = changes.seen();
    changes.looked(false);
    assert_eq!(changes.seen(), seen);
    changes.looked(true);
    assert!(changes.seen() > seen);
    let parked = coordinode_core::wait::parks();
    changes.wait_past(seen, None, None, None);
    assert_eq!(coordinode_core::wait::parks(), parked, "it does not park");
}

/// A read is repeated once, and only when the store could not be read: what
/// an index or the stored bindings refused ends the same the second time.
#[test]
fn only_an_unread_store_is_read_again_at_once() {
    use coordinode_core::graph::intern::DictionaryError;
    let reads = core::cell::Cell::new(0);
    let failing_with = |e: FollowError| {
        reads.set(0);
        read_again_if_unread(|| {
            reads.set(reads.get() + 1);
            Err::<(), _>(e.clone())
        })
    };
    let unread = FollowError::of_dictionary(&DictionaryError::Registration("gone".into()));
    assert_eq!(failing_with(unread.clone()), Err(unread));
    assert_eq!(reads.get(), 2);
    let refused = FollowError::of_dictionary(&DictionaryError::Malformed("bad".into()));
    assert!(!refused.is_unread(), "{refused:?}");
    assert_eq!(failing_with(refused.clone()), Err(refused));
    assert_eq!(reads.get(), 1);
}

/// Only a store that could not be read is worth another look: what it holds
/// damaged, and what an index does not take, stays so.
#[test]
fn only_an_unread_store_is_worth_another_look() {
    use coordinode_modality::StoreError;
    use coordinode_storage::error::StorageError;
    let of = |e| FollowError::of_store("read", &e);
    let unread = of(StoreError::Storage(StorageError::Io("gone".into())));
    assert!(matches!(unread, FollowError::Unread(_)), "{unread:?}");
    for refused in [
        StoreError::Storage(StorageError::Serialization("bad".into())),
        StoreError::Storage(StorageError::ChecksumMismatch {
            expected: 1,
            actual: 2,
            context: "a block".into(),
        }),
        StoreError::Invariant("dimension".into()),
    ] {
        let refused = of(refused);
        assert!(matches!(refused, FollowError::Refused(_)), "{refused:?}");
    }
}

/// An index built under one interpretation answers its readers whole and
/// cannot answer a reader of another, whichever of the two came first:
/// the index's interpretation is compared, never how recent it is.
#[test]
fn a_built_index_answers_only_its_interpretation() {
    let old = carriers(&[]);
    let new = carriers(&[2]);
    let held = Held::built(new.clone());
    assert_eq!(answer(new.as_ref(), &held), Answer::Whole);
    assert_eq!(
        answer(old.as_ref(), &held),
        Answer::Unable,
        "a reader before the change"
    );
    let held = Held::built(old.clone());
    assert_eq!(
        answer(new.as_ref(), &held),
        Answer::Unable,
        "a reader after it"
    );
}

/// While a change is followed, a reader of the base leaves the gained
/// documents out, and a reader of the candidate the retired ones, but only
/// once every stored node was written in its scope.
#[test]
fn a_followed_change_answers_both_interpretations() {
    let old = carriers(&[]);
    let new = carriers(&[2]);
    let preparing = Held {
        base: Some(old.clone()),
        candidate: Some((new.clone(), false)),
    };
    assert_eq!(
        answer(old.as_ref(), &preparing),
        Answer::Without(Scope::Gained)
    );
    assert_eq!(answer(new.as_ref(), &preparing), Answer::Preparing);
    let prepared = Held {
        candidate: Some((new.clone(), true)),
        ..preparing
    };
    assert_eq!(
        answer(old.as_ref(), &prepared),
        Answer::Without(Scope::Gained)
    );
    assert_eq!(
        answer(new.as_ref(), &prepared),
        Answer::Without(Scope::Retired)
    );
    assert_eq!(
        answer(carriers(&[3]).as_ref(), &prepared),
        Answer::Unable,
        "a third interpretation"
    );
}

/// While the retired documents of a change put in force are removed, the
/// base is answered by nobody and the candidate still is.
#[test]
fn a_change_being_settled_answers_only_the_candidate() {
    let old = carriers(&[]);
    let new = carriers(&[2]);
    let settling = Held {
        base: None,
        candidate: Some((new.clone(), true)),
    };
    assert_eq!(answer(old.as_ref(), &settling), Answer::Unable);
    assert_eq!(
        answer(new.as_ref(), &settling),
        Answer::Without(Scope::Retired)
    );
}

/// An index not built yet answers nobody, and a label without an identity
/// is an interpretation of its own.
#[test]
fn an_unbuilt_index_answers_nobody() {
    assert_eq!(
        answer(carriers(&[]).as_ref(), &Held::default()),
        Answer::Unable
    );
    assert_eq!(answer(None, &Held::built(None)), Answer::Whole);
    assert_eq!(
        answer(carriers(&[]).as_ref(), &Held::built(None)),
        Answer::Unable
    );
}
