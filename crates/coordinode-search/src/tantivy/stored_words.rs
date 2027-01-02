//! The words a document was indexed with, stored beside its text: each with
//! the place in the text it was made of.
//!
//! The index holds a word as its language's pipeline left it, stemmed and
//! lowercased, and which pipeline that was is not known from the text. What is
//! stored tells both what to take out of the corpus with the document and
//! which letters of the text a word that was found stands on.
//!
//! A word is its length, how far its place starts from where the one before
//! did, the length of its place, each a variable-length integer (LEB128, the
//! start zigzagged), and its bytes.

use std::ops::Range;

use tantivy::tokenizer::Token;

use super::TextSearchError;

/// `tokens` as they are stored.
pub(super) fn encode(tokens: &[Token]) -> Vec<u8> {
    let mut stored = Vec::with_capacity(encoded_len(tokens));
    write(tokens, &mut |bytes| stored.extend_from_slice(bytes));
    stored
}

/// How many bytes [`encode`] makes of `tokens`.
pub(super) fn encoded_len(tokens: &[Token]) -> usize {
    let mut len = 0;
    write(tokens, &mut |bytes| len += bytes.len());
    len
}

fn write(tokens: &[Token], put: &mut impl FnMut(&[u8])) {
    let mut from = 0;
    for token in tokens {
        // Offsets into a text in memory fit in i64.
        let ahead = token.offset_from as i64 - from;
        from = token.offset_from as i64;
        integer(token.text.len() as u64, put);
        integer(((ahead << 1) ^ (ahead >> 63)) as u64, put);
        integer((token.offset_to - token.offset_from) as u64, put);
        put(token.text.as_bytes());
    }
}

fn integer(mut n: u64, put: &mut impl FnMut(&[u8])) {
    while n >= 0x80 {
        put(&[n as u8 | 0x80]);
        n >>= 7;
    }
    put(&[n as u8]);
}

/// The words [`encode`] wrote, each with its place in the text, in the order
/// of their positions; an error for bytes it did not write, and nothing after.
#[derive(Clone)]
pub(super) struct StoredWords<'a> {
    rest: &'a [u8],
    from: i64,
}

impl<'a> StoredWords<'a> {
    pub(super) fn of(stored: &'a [u8]) -> Self {
        Self {
            rest: stored,
            from: 0,
        }
    }

    fn integer(&mut self) -> Option<u64> {
        let mut n = 0;
        for at in 0..10 {
            let (byte, rest) = self.rest.split_first()?;
            self.rest = rest;
            n |= u64::from(byte & 0x7f) << (7 * at);
            if byte & 0x80 == 0 {
                return Some(n);
            }
        }
        None
    }

    fn word(&mut self) -> Option<(&'a str, Range<usize>)> {
        let len = usize::try_from(self.integer()?).ok()?;
        let ahead = self.integer()?;
        let ahead = (ahead >> 1) as i64 ^ -((ahead & 1) as i64);
        self.from = self.from.checked_add(ahead)?;
        let from = usize::try_from(self.from).ok()?;
        let to = from.checked_add(usize::try_from(self.integer()?).ok()?)?;
        let (word, rest) = self.rest.split_at_checked(len)?;
        self.rest = rest;
        Some((core::str::from_utf8(word).ok()?, from..to))
    }
}

impl<'a> Iterator for StoredWords<'a> {
    type Item = Result<(&'a str, Range<usize>), TextSearchError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let word = self.word();
        if word.is_none() {
            self.rest = &[];
        }
        Some(word.ok_or_else(|| {
            TextSearchError::IndexCorrupted("a document's stored words do not read".to_string())
        }))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
