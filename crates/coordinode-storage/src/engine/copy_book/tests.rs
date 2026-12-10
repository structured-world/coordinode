use super::CopyBook;

/// The book names copies oldest fill first, by key and with the tag it
/// recorded; a key filled again moves to the newest place, a forgotten key
/// leaves, and the byte count equals the copies still recorded.
#[test]
fn the_oldest_fill_comes_first_and_the_count_follows() {
    let mut book = CopyBook::default();
    book.record(b"a", 10, 1);
    book.record(b"b", 20, 2);
    book.record(b"c", 30, 3);
    assert_eq!(book.bytes(), 60);
    book.record(b"a", 15, 4);
    assert_eq!(book.bytes(), 65);
    book.forget(b"c");
    assert_eq!(book.bytes(), 35);
    assert_eq!(book.oldest(), Some((&b"b"[..], 2)));
    book.forget(b"b");
    assert_eq!(book.oldest(), Some((&b"a"[..], 4)));
    book.forget(b"a");
    assert_eq!(book.oldest(), None);
    assert_eq!(book.bytes(), 0);
    book.forget(b"never");
    assert_eq!(book.bytes(), 0);
}

/// One key filled again and again holds one place: the book stays the size
/// of the set of live copies, not of the fills.
#[test]
fn a_key_filled_again_holds_one_place() {
    let mut book = CopyBook::default();
    book.record(b"other", 5, 0);
    for fill in 0..10_000u64 {
        book.record(b"key", 7, fill);
    }
    assert_eq!(book.len(), 2);
    assert_eq!(
        book.order.len(),
        2,
        "the fill order holds one place per key"
    );
    assert_eq!(book.bytes(), 12);
    assert_eq!(book.oldest(), Some((&b"other"[..], 0)));
}
