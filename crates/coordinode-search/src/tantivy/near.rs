//! The words within a few edits of a word, told apart one byte at a time.
//!
//! The library makes a table of a kilobyte per state for every such word
//! before the first step through a dictionary, in one call that neither a
//! memory limit nor a cancellation reaches. [`Near`] holds the word alone:
//! what it knows of the bytes read so far is a [`Read`] of a fixed size, and
//! every step from one to the next is the caller's to count.

use tantivy_fst::Automaton;

/// The most edits a word may be away.
pub(super) const MAX_EDITS: u8 = 2;

/// How many places of the word can be within [`MAX_EDITS`] of one place of
/// another.
const BAND: usize = 2 * MAX_EDITS as usize + 1;

/// More edits than any word may be away.
const FAR: u8 = MAX_EDITS + 1;

/// Accepts the words at most `edits` edits from `word`: a letter added, left
/// out or replaced, or two adjacent ones swapped, no letter edited twice.
#[derive(Debug, Clone)]
pub(super) struct Near {
    /// Its letters, as code points.
    word: Vec<u32>,
    edits: u8,
}

/// What is known of the bytes read so far.
#[derive(Debug, Clone, Copy)]
pub(super) struct Read {
    /// Edits between the letters read and the first `letters - edits + at`
    /// letters of the word, for every `at` of the band; [`FAR`] where the
    /// word has no such beginning or it is farther than counts.
    row: [u8; BAND],
    /// The same before the last letter.
    before: [u8; BAND],
    letters: usize,
    last: u32,
    /// The bits of a letter begun, and how many of its bytes are missing.
    begun: u32,
    missing: u8,
}

impl Near {
    /// `edits` is [`MAX_EDITS`] at most.
    pub(super) fn new(word: &str, edits: u8) -> Self {
        debug_assert!(edits <= MAX_EDITS, "{edits} edits");
        Self {
            word: word.chars().map(u32::from).collect(),
            edits,
        }
    }

    /// Whether `word` is one of them.
    pub(super) fn accepts(&self, word: &str) -> bool {
        let mut read = self.start();
        for letter in word.chars() {
            read = self.step(&read, u32::from(letter));
            if !self.can_match(&read) {
                return false;
            }
        }
        self.is_match(&read)
    }

    fn band(&self) -> usize {
        2 * usize::from(self.edits) + 1
    }

    /// `read` with the letter `letter` after it.
    fn step(&self, read: &Read, letter: u32) -> Read {
        let edits = usize::from(self.edits);
        let band = self.band();
        let letters = read.letters + 1;
        let mut row = [FAR; BAND];
        for at in 0..band {
            // How many letters of the word this place compares.
            let Some(end) = (letters + at).checked_sub(edits) else {
                continue;
            };
            if end > self.word.len() {
                break;
            }
            // `letter` is one the word does not have.
            let mut least = if at + 1 < band {
                read.row[at + 1] + 1
            } else {
                FAR
            };
            if end > 0 {
                let own = self.word[end - 1];
                least = least.min(read.row[at] + u8::from(own != letter));
                if at > 0 {
                    // The word has one that was not read.
                    least = least.min(row[at - 1] + 1);
                }
                if end > 1 && own == read.last && self.word[end - 2] == letter {
                    least = least.min(read.before[at] + 1);
                }
            }
            row[at] = least.min(FAR);
        }
        Read {
            row,
            before: read.row,
            letters,
            last: letter,
            begun: 0,
            missing: 0,
        }
    }
}

impl Automaton for Near {
    type State = Read;

    fn start(&self) -> Read {
        let edits = usize::from(self.edits);
        let mut row = [FAR; BAND];
        // Nothing read is as many edits away as letters of the word are left
        // out.
        for left_out in 0..=self.edits {
            if usize::from(left_out) <= self.word.len() {
                row[edits + usize::from(left_out)] = left_out;
            }
        }
        Read {
            row,
            before: [FAR; BAND],
            letters: 0,
            last: 0,
            begun: 0,
            missing: 0,
        }
    }

    fn is_match(&self, read: &Read) -> bool {
        let whole = (self.word.len() + usize::from(self.edits)).checked_sub(read.letters);
        read.missing == 0 && whole.is_some_and(|at| at < self.band() && read.row[at] <= self.edits)
    }

    /// Edits never grow fewer as letters are read, and a swap ends no nearer
    /// than the replacement of its first letter.
    fn can_match(&self, read: &Read) -> bool {
        read.row.iter().any(|&away| away <= self.edits)
    }

    fn accept(&self, read: &Read, byte: u8) -> Read {
        // The words of a dictionary are UTF-8 (RFC 3629, section 3).
        let (begun, missing) = match (read.missing, byte) {
            (0, 0x00..=0x7f) => return self.step(read, u32::from(byte)),
            (0, 0x80..=0xdf) => (u32::from(byte & 0x1f), 1),
            (0, 0xe0..=0xef) => (u32::from(byte & 0x0f), 2),
            (0, 0xf0..) => (u32::from(byte & 0x07), 3),
            (missing, _) => (read.begun << 6 | u32::from(byte & 0x3f), missing - 1),
        };
        if missing == 0 {
            return self.step(read, begun);
        }
        Read {
            begun,
            missing,
            ..*read
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
