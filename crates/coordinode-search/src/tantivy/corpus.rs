//! Exact corpus statistics of a text index.
//!
//! BM25 reads the number of documents, the total number of tokens and each
//! term's document frequency. Tantivy's own counts include deleted documents
//! until their segment merges, so an index that replaces documents in place
//! would score against documents it no longer holds. [`Corpus`] counts the
//! live documents only, kept in step with every commit of the index.

use std::collections::HashMap;
use std::sync::Arc;

/// Live-document statistics of one indexed field. A clone is a snapshot: it
/// shares the counts, whatever the vocabulary's size, and later changes of
/// the original do not show in it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Corpus {
    pub(crate) docs: u64,
    pub(crate) tokens: u64,
    /// Documents holding each term.
    pub(crate) df: TermCounts,
}

impl Corpus {
    /// Count a document whose field tokenized to `tokens` (one entry per
    /// position). Returns the bytes of the terms it was the first to hold.
    pub(crate) fn add(&mut self, tokens: &[String]) -> u64 {
        self.docs += 1;
        self.tokens += tokens.len() as u64;
        distinct(tokens)
            .filter(|term| self.df.add(term))
            .map(|term| term.len() as u64)
            .sum()
    }

    /// Stop counting a document [`Self::add`] counted with `tokens`.
    pub(crate) fn remove(&mut self, tokens: &[String]) {
        // A document is only removed after it was added, so no count can go
        // below zero; a violation is a bookkeeping bug.
        debug_assert!(self.docs > 0, "removing a document never counted");
        self.docs -= 1;
        self.tokens -= tokens.len() as u64;
        for term in distinct(tokens) {
            self.df.take(term, 1);
        }
    }

    /// Stop counting every document `part` counts, each of them counted
    /// here too: a whole scope's documents removed at once.
    pub(crate) fn subtract(&mut self, part: &Corpus) {
        // `part` counts a subset of the documents counted here, so no count
        // goes below zero; a violation is a bookkeeping bug.
        debug_assert!(self.docs >= part.docs, "removing documents never counted");
        self.docs -= part.docs;
        self.tokens -= part.tokens;
        for (term, n) in part.df.iter() {
            self.df.take(term, n);
        }
    }
}

/// How many documents hold each term, by the term's text.
///
/// The index changes these counts under its write lock while searches may
/// still hold a snapshot of them. Copying the vocabulary for every such write
/// would hold the lock for as long as the vocabulary is large, so the counts
/// changed since a snapshot was taken are kept apart from the ones it shares.
#[derive(Debug, Clone, Default)]
pub(crate) struct TermCounts {
    base: Arc<HashMap<String, u64>>,
    /// The counts that differ from `base`; zero for a term no document holds
    /// any more. Empty while no snapshot shares `base`.
    changed: Arc<HashMap<String, u64>>,
}

impl TermCounts {
    /// Documents holding `term`.
    pub(crate) fn count(&self, term: &str) -> u64 {
        let changed = if self.changed.is_empty() {
            None
        } else {
            self.changed.get(term)
        };
        changed
            .or_else(|| self.base.get(term))
            .copied()
            .unwrap_or(0)
    }

    /// How many terms are counted, for counts no snapshot shares and none
    /// was taken from.
    pub(crate) fn terms(&self) -> usize {
        debug_assert!(self.changed.is_empty(), "counts shared with a snapshot");
        self.base.len()
    }

    /// Every term some document holds, with its count.
    fn iter(&self) -> impl Iterator<Item = (&str, u64)> {
        self.base
            .iter()
            .filter(|(term, _)| !self.changed.contains_key(*term))
            .chain(self.changed.iter())
            .filter(|(_, n)| **n > 0)
            .map(|(term, n)| (term.as_str(), *n))
    }

    /// Count one more document holding `term`; whether it is the first.
    fn add(&mut self, term: &str) -> bool {
        if let Some(base) = self.owned_base() {
            return match base.get_mut(term) {
                Some(n) => {
                    *n += 1;
                    false
                }
                None => {
                    base.insert(term.to_owned(), 1);
                    true
                }
            };
        }
        let n = self.count(term) + 1;
        self.change(term, n);
        n == 1
    }

    /// What the table of `terms` terms takes besides their text, grown to
    /// them one at a time.
    pub(crate) fn table_bytes(terms: usize) -> u64 {
        map_bytes::<(String, u64)>(terms)
    }

    /// Count `n` fewer documents holding `term`, all of them counted before.
    fn take(&mut self, term: &str, n: u64) {
        let have = self.count(term);
        debug_assert!(have >= n, "term {term} counted {have} times, {n} removed");
        let Some(left) = have.checked_sub(n) else {
            return;
        };
        if let Some(base) = self.owned_base() {
            if left == 0 {
                base.remove(term);
            } else if let Some(count) = base.get_mut(term) {
                *count = left;
            }
            return;
        }
        self.change(term, left);
    }

    /// The counts to change in place, those kept apart folded into them;
    /// `None` while a snapshot shares them.
    fn owned_base(&mut self) -> Option<&mut HashMap<String, u64>> {
        let base = Arc::get_mut(&mut self.base)?;
        if !self.changed.is_empty() {
            fold(base, core::mem::take(&mut self.changed));
        }
        Some(base)
    }

    /// Record `n` for `term` beside the counts a snapshot shares.
    fn change(&mut self, term: &str, n: u64) {
        let changed = Arc::make_mut(&mut self.changed);
        match changed.get_mut(term) {
            Some(count) => *count = n,
            None => {
                changed.insert(term.to_owned(), n);
            }
        }
        // Under a steady stream of snapshots every write copies the counts
        // kept apart, and folding them copies the whole vocabulary once. Past
        // the square root of the vocabulary's size (times eight, for the
        // copy being shared by the writes of that many terms) folding is the
        // cheaper of the two.
        if changed.len() > 8 * self.base.len().isqrt() {
            let changed = core::mem::take(&mut self.changed);
            fold(Arc::make_mut(&mut self.base), changed);
        }
    }
}

/// What the table of a map of `entries` entries of `E` takes, grown to them
/// one at a time.
pub(super) fn map_bytes<E>(entries: usize) -> u64 {
    if entries == 0 {
        return 0;
    }
    // The map keeps an eighth of its slots, a power of two and at least
    // these few, free; a slot is an entry and a byte of its hash, and a
    // group of those bytes follows the last.
    const FEWEST_SLOTS: usize = 16;
    const GROUP: usize = 16;
    let slots = (entries * 8 / 7 + 1).next_power_of_two().max(FEWEST_SLOTS);
    (slots * (core::mem::size_of::<E>() + 1) + GROUP) as u64
}

/// Bring `base` to the counts of `changed`.
fn fold(base: &mut HashMap<String, u64>, changed: Arc<HashMap<String, u64>>) {
    for (term, n) in Arc::unwrap_or_clone(changed) {
        if n == 0 {
            base.remove(&term);
        } else {
            base.insert(term, n);
        }
    }
}

// Equal by what is counted, not by how much of it is kept apart.
impl PartialEq for TermCounts {
    fn eq(&self, other: &Self) -> bool {
        self.iter().count() == other.iter().count()
            && self.iter().all(|(term, n)| other.count(term) == n)
    }
}

impl Eq for TermCounts {}

/// The distinct texts among `tokens`.
fn distinct(tokens: &[String]) -> impl Iterator<Item = &str> {
    let mut seen: Vec<&str> = tokens.iter().map(String::as_str).collect();
    seen.sort_unstable();
    seen.dedup();
    seen.into_iter()
}

/// Statistics added to and taken from a base corpus: the documents a search
/// reads in place of the index's own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CorpusChange {
    pub(crate) added: Corpus,
    pub(crate) removed: Corpus,
}

impl CorpusChange {
    /// `base` with this change applied, for one statistic.
    pub(crate) fn apply(base: u64, added: u64, removed: u64) -> Option<u64> {
        base.checked_add(added)?.checked_sub(removed)
    }
}

#[cfg(test)]
mod tests;
