use super::*;

fn token(place: Range<usize>, text: &str) -> Token {
    Token {
        offset_from: place.start,
        offset_to: place.end,
        text: text.to_string(),
        ..Token::default()
    }
}

/// Words come back as they were stored, with their places: empty, long,
/// far apart, overlapping and one before another.
#[test]
fn words_are_read_as_they_were_stored() {
    let long = "x".repeat(300);
    let tokens = [
        token(0..5, "книг"),
        token(3..4, ""),
        token(1 << 40..(1 << 40) + 300, &long),
        token(2..130, "b"),
    ];
    let stored = encode(&tokens);
    assert_eq!(stored.len(), encoded_len(&tokens));
    let read: Vec<_> = StoredWords::of(&stored).map(Result::unwrap).collect();
    let expected: Vec<_> = tokens
        .iter()
        .map(|token| (token.text.as_str(), token.offset_from..token.offset_to))
        .collect();
    assert_eq!(read, expected);
    assert_eq!(encode(&[]), Vec::<u8>::new());
    assert_eq!(StoredWords::of(&[]).count(), 0);
}

/// Bytes that are no words are told as such, once, and never read past.
#[test]
fn malformed_words_are_an_error() {
    let stored = encode(&[token(0..5, "word")]);
    let cut = |len| stored[..len].to_vec();
    let unending = vec![0xff; 11];
    // A place before the text, one past what an address holds, and bytes
    // that are no UTF-8.
    let before = vec![1, 1, 1, b'a'];
    let past = [&[1u8][..], &[0xfe; 9], &[1, 0xff], &[0xff; 8], &[1, b'a']].concat();
    let letters = vec![1, 0, 1, 0xff];
    let cuts = (1..stored.len()).map(cut);
    for bytes in cuts.chain([unending, before, past, letters]) {
        let read: Vec<_> = StoredWords::of(&bytes).collect();
        assert!(
            matches!(&read[..], [Err(TextSearchError::IndexCorrupted(_))]),
            "{bytes:?}: {read:?}"
        );
    }
}
