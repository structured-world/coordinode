use tantivy::Term;
use tantivy::query::FuzzyTermQuery;
use tantivy::schema::Field;

use super::*;

/// Every text of at most `longest` of `letters`.
fn texts(letters: &[char], longest: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut from = 0;
    for _ in 0..longest {
        let to = all.len();
        for at in from..to {
            for letter in letters {
                let longer = format!("{}{letter}", all[at]);
                all.push(longer);
            }
        }
        from = to;
    }
    all
}

/// Walk every text of at most `more` of `letters` after the one `read` and
/// `table` have read, [`Near`] agreeing with the library's table at each.
/// `dead` is set once [`Near`] said no longer text matches. Returns how many
/// of the texts matched.
fn agree<T: Automaton>(
    (near, read, dead): (&Near, Read, bool),
    (library, table): (&T, &T::State),
    letters: &[char],
    more: usize,
    text: &str,
) -> usize {
    let matches = near.is_match(&read);
    assert_eq!(matches, library.is_match(table), "{near:?} of {text:?}");
    assert_eq!(matches, near.accepts(text), "{near:?} of {text:?} at once");
    assert!(!(dead && matches), "{near:?} gave up before {text:?}");
    let dead = dead || !near.can_match(&read);
    let mut found = usize::from(matches);
    if more == 0 {
        return found;
    }
    for letter in letters {
        let mut bytes = [0; 4];
        let bytes = letter.encode_utf8(&mut bytes).as_bytes();
        let (mut read, mut table) = (read, library.accept(table, bytes[0]));
        read = near.accept(&read, bytes[0]);
        for byte in &bytes[1..] {
            assert!(!near.is_match(&read), "{near:?} matched half a letter");
            read = near.accept(&read, *byte);
            table = library.accept(&table, *byte);
        }
        let longer = format!("{text}{letter}");
        let next = (near, read, dead);
        found += agree(next, (library, &table), letters, more - 1, &longer);
    }
    found
}

/// Which texts a word is near, and from where no longer one is, is what the
/// table the library makes tells: for every word and text of few letters,
/// repeated and swapped ones among them, of one to four bytes.
#[test]
fn a_word_is_near_what_the_library_finds_near() {
    for (letters, word, text) in [
        (['a', 'b', 'c'], 4, 6),
        (['a', 'ґ', '€'], 3, 5),
        (['ґ', '€', '𝄞'], 3, 4),
    ] {
        for word in texts(&letters, word) {
            for edits in 0..=MAX_EDITS {
                let term = Term::from_field_text(Field::from_field_id(0), &word);
                let library = FuzzyTermQuery::new(term, edits, true).automaton().unwrap();
                let near = Near::new(&word, edits);
                let ours = (&near, near.start(), false);
                let found = agree(ours, (&library, &library.start()), &letters, text, "");
                assert!(found > 0, "{near:?} matches nothing, not even itself");
            }
        }
    }
}

/// A swap is one edit, and neither of its letters is edited again: `ca` is
/// three edits from `abc`, not a swap and a letter between.
#[test]
fn a_swap_is_one_edit() {
    let near = |word: &str, edits: u8, text: &str| -> bool {
        let near = Near::new(word, edits);
        let read = text
            .bytes()
            .fold(near.start(), |read, byte| near.accept(&read, byte));
        near.is_match(&read)
    };
    assert!(near("graph", 1, "garph"));
    assert!(!near("graph", 0, "garph"));
    assert!(near("graph", 2, "garhp"));
    assert!(!near("graph", 1, "garhp"));
    assert!(!near("ca", 2, "abc"));
}

/// A word far longer than its band is walked to its end, and given up at the
/// letter that is one edit too many.
#[test]
fn a_long_word_is_given_up_at_the_edit_too_many() {
    let word = "abcdefghij".repeat(100);
    let near = Near::new(&word, 2);
    let mut read = near.start();
    for byte in word.bytes() {
        read = near.accept(&read, byte);
        assert!(near.can_match(&read));
    }
    assert!(near.is_match(&read));
    for letters in 1..=3 {
        read = near.accept(&read, b'x');
        assert_eq!(near.is_match(&read), letters <= 2, "{letters} letters more");
        assert_eq!(
            near.can_match(&read),
            letters <= 2,
            "{letters} letters more"
        );
    }
}
