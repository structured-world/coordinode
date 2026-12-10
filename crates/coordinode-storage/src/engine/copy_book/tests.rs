use super::CopyBook;

/// The book takes copies out oldest fill first, by key and with the tag it
/// recorded, passes over a key filled again or forgotten, and keeps its
/// byte count equal to the copies it still records.
#[test]
fn the_oldest_fill_goes_first_and_the_count_follows() {
    let mut book = CopyBook::default();
    book.record(b"a", 10, 1);
    book.record(b"b", 20, 2);
    book.record(b"c", 30, 3);
    assert_eq!(book.bytes(), 60);
    // `a` filled again: its earlier place in the order no longer counts.
    book.record(b"a", 15, 4);
    assert_eq!(book.bytes(), 65);
    book.forget(b"c");
    assert_eq!(book.bytes(), 35);
    assert_eq!(book.take_oldest(), Some((b"b".to_vec(), 2)));
    assert_eq!(book.take_oldest(), Some((b"a".to_vec(), 4)));
    assert_eq!(book.take_oldest(), None);
    assert_eq!(book.bytes(), 0);
    book.forget(b"never");
    assert_eq!(book.bytes(), 0);
}
