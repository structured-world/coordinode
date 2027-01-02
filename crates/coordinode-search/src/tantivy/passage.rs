//! The passage of a document a search shows: the best run of its words, with
//! those the query asked for marked.
//!
//! The library walks a whole document for its snippet in one call, keeping
//! every run that holds a word asked for, where no meter reaches. Here the
//! runs are the same and the best of them is the same, but each word is a
//! unit of work and only the best run so far is kept.

use std::collections::BTreeMap;
use std::ops::Range;

use coordinode_core::budget::Meter;
use tantivy::query::Query;
use tantivy::schema::Field;
use tantivy::snippet::collapse_overlapped_ranges;
use tantivy::tokenizer::TextAnalyzer;
use tantivy::{Score, Searcher, Term};

use super::TextSearchError;
use super::expansion::{Asked, Expansion, asked};
use super::stored_words::StoredWords;

/// The most bytes of a passage, unless one word alone is longer.
const LONGEST: usize = 150;

/// What a passage takes while it is chosen and written, beside the document:
/// the marks of two runs, no more than their letters, and the text with every
/// letter escaped.
pub(super) const PASSAGE: u64 = 12 << 10;

/// The words a search marks and what each adds to the score of a run: the
/// more, the fewer documents hold it.
pub(super) struct Marked<'s> {
    searcher: &'s Searcher,
    body: Field,
    scores: BTreeMap<String, Score>,
    /// What `scores` was charged.
    paid: u64,
    /// The words of the query that stand for many: a word of a document that
    /// one of them stands for joins `scores` when it is met.
    expansions: Vec<&'s Expansion>,
}

impl<'s> Marked<'s> {
    /// An entry of a map whose nodes are half full, besides its text.
    const ENTRY: u64 = 96;

    /// The words `query` asks for: its prefixes and fuzzy words by what they
    /// stand for, any other as it is. Those it excludes are not marked.
    pub(super) fn of_query<M: Meter>(
        searcher: &'s Searcher,
        body: Field,
        query: &'s dyn Query,
        meter: &mut M,
    ) -> Result<Self, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let of_body = |term: &Term| term.field() == body;
        let (mut paid, mut count) = (0, 0);
        asked(query, &mut |word| match word {
            Asked::Term(term) if of_body(term) => {
                paid += Self::ENTRY + term.value().as_str().map_or(0, str::len) as u64;
            }
            Asked::Term(_) => {}
            Asked::Expansion(_) => count += 1,
        });
        meter.scratch(paid + (count * core::mem::size_of::<&Expansion>()) as u64)?;
        let mut scores = BTreeMap::new();
        let mut expansions = Vec::with_capacity(count);
        asked(query, &mut |word| match word {
            Asked::Term(term) if of_body(term) => {
                if let Some(word) = term.value().as_str() {
                    scores.insert(word.to_owned(), 0.0);
                }
            }
            Asked::Term(_) => {}
            Asked::Expansion(expansion) => expansions.push(expansion),
        });
        for (word, score) in &mut scores {
            meter.work(1)?;
            let held = searcher.doc_freq(&Term::from_field_text(body, word))?;
            if held > 0 {
                *score = Self::score(held);
            }
        }
        Ok(Self {
            searcher,
            body,
            scores,
            paid,
            expansions,
        })
    }

    fn score(held: u64) -> Score {
        1.0 / (1.0 + held as Score)
    }

    /// What the words met so far hold of the meter's scratch.
    pub(super) fn paid(&self) -> u64 {
        self.paid
    }

    /// What `word` of a document adds to its run; `None` for one not marked.
    fn score_of<M: Meter>(
        &mut self,
        word: &str,
        meter: &mut M,
    ) -> Result<Option<Score>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        if let Some(score) = self.scores.get(word) {
            return Ok((*score > 0.0).then_some(*score));
        }
        for expansion in &self.expansions {
            meter.work(1)?;
            if !expansion.stands_for(word) {
                continue;
            }
            let entry = Self::ENTRY + word.len() as u64;
            meter.scratch(entry)?;
            self.paid += entry;
            let term = Term::from_field_text(self.body, word);
            let score = Self::score(self.searcher.doc_freq(&term)?);
            self.scores.insert(word.to_owned(), score);
            return Ok(Some(score));
        }
        Ok(None)
    }
}

/// A run of a text's words, with the places of those marked.
#[derive(Default)]
struct Run {
    score: Score,
    place: Range<usize>,
    marks: Vec<Range<usize>>,
}

impl Run {
    fn restart(&mut self, from: usize) {
        self.score = 0.0;
        self.place = from..from;
        self.marks.clear();
    }
}

/// The runs of a text read so far: the best, the first of equals, and the one
/// being read.
struct Runs {
    best: Run,
    run: Run,
}

impl Runs {
    /// None yet of a text whose first letter is at `from`.
    fn of_text(from: usize) -> Self {
        let mut run = Run::default();
        run.restart(from);
        Self {
            best: Run::default(),
            run,
        }
    }

    /// Read `word`, which stands at `place`.
    fn read<M: Meter>(
        &mut self,
        word: &str,
        place: Range<usize>,
        marked: &mut Marked<'_>,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        meter.work(1)?;
        let run = &mut self.run;
        if place.end > run.place.start + LONGEST {
            if run.score > self.best.score {
                core::mem::swap(&mut self.best, run);
            }
            run.restart(place.start);
        }
        // A dictionary may give a part of a word after the word itself.
        run.place.start = run.place.start.min(place.start);
        run.place.end = run.place.end.max(place.end);
        if let Some(score) = marked.score_of(word, meter)? {
            run.score += score;
            run.marks.push(place);
        }
        Ok(())
    }

    /// The best of them as HTML with the marked words in `<b>`; empty when
    /// none holds one.
    fn passage(self, text: &str) -> String {
        let best = if self.run.score > self.best.score {
            self.run
        } else {
            self.best
        };
        html(text, best)
    }
}

/// The passage of `text` that scores best by `marked`, its words told by
/// `analyzer`. Each is work told to `meter`. The caller has paid
/// [`PASSAGE`] and for the text (see `ReadFields::stored_document`).
pub(super) fn of_analyzed<M: Meter>(
    marked: &mut Marked<'_>,
    analyzer: &mut TextAnalyzer,
    text: &str,
    meter: &mut M,
) -> Result<String, TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    let text = text.trim();
    let mut runs = Runs::of_text(0);
    let mut words = analyzer.token_stream(text);
    while words.advance() {
        let word = words.token();
        let place = word.offset_from..word.offset_to;
        runs.read(&word.text, place, marked, meter)?;
    }
    Ok(runs.passage(text))
}

/// [`of_analyzed`] with the words `text` was indexed with, whatever language
/// made them of it.
///
/// # Errors
///
/// Words that do not stand in `text`, or the stop of `meter`.
pub(super) fn of_stored<M: Meter>(
    marked: &mut Marked<'_>,
    words: StoredWords<'_>,
    text: &str,
    meter: &mut M,
) -> Result<String, TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    let mut runs = Runs::of_text(text.len() - text.trim_start().len());
    for word in words {
        let (word, place) = word?;
        if text.get(place.clone()).is_none() {
            return Err(TextSearchError::IndexCorrupted(format!(
                "a word is stored at {place:?} of a text of {} bytes",
                text.len()
            )));
        }
        runs.read(word, place, marked, meter)?;
    }
    Ok(runs.passage(text))
}

fn html(text: &str, mut run: Run) -> String {
    const MARK: (&str, &str) = ("<b>", "</b>");
    run.marks.sort_unstable_by_key(|mark| mark.start);
    let marks = collapse_overlapped_ranges(&run.marks);
    let mut html =
        String::with_capacity(run.place.len() + marks.len() * (MARK.0.len() + MARK.1.len()));
    let mut from = run.place.start;
    for mark in marks {
        escape(&text[from..mark.start], &mut html);
        html.push_str(MARK.0);
        escape(&text[mark.clone()], &mut html);
        html.push_str(MARK.1);
        from = mark.end;
    }
    escape(&text[from..run.place.end], &mut html);
    html
}

/// Append `text` to `html` as character data (HTML Living Standard, 13.3
/// "Serializing HTML fragments"), with both quotes escaped too.
fn escape(text: &str, html: &mut String) {
    for letter in text.chars() {
        match letter {
            '&' => html.push_str("&amp;"),
            '<' => html.push_str("&lt;"),
            '>' => html.push_str("&gt;"),
            '"' => html.push_str("&quot;"),
            '\'' => html.push_str("&#x27;"),
            letter => html.push(letter),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
