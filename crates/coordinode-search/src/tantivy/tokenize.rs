//! Manual tokenization pipeline for per-document language selection.
//!
//! Provides `tokenize_text()` which runs any supported language's tokenizer
//! pipeline (Snowball stemmer, CJK segmenter, "none", or "auto_detect")
//! and returns a `Vec<Token>`. Used by:
//!
//! - **Write path**: build `PreTokenizedString` for per-document language
//! - **Search path**: tokenize query with a specific language

use coordinode_core::budget::{Meter, Unmetered};
use tantivy::tokenizer::{SimpleTokenizer, Token, TokenStream, Tokenizer};

use crate::stem;

/// Tokenize text using the specified language's full pipeline.
///
/// Returns a list of tokens with correct offsets and positions.
///
/// Language resolution:
/// - `"none"` → whitespace + lowercase, no stemming
/// - `"auto_detect"` → detect via whatlang, then use detected language
/// - CJK names (`"chinese_jieba"`, `"japanese_lindera"`, `"korean_lindera"`) → dictionary segmenter
/// - Snowball names (`"english"`, `"russian"`, etc.) → whitespace + lowercase + stemmer
/// - Unknown → whitespace + lowercase (same as "none")
pub fn tokenize_text(text: &str, language: &str) -> Vec<Token> {
    let mut meter = Unmetered;
    let mut tokens = Tokens::over(Vec::new(), &mut meter);
    let Ok(()) = tokens.add(text, language);
    tokens.list
}

/// Reserve what detecting the language of a text of `len` bytes takes: a
/// lowercase copy, at most half longer in a buffer that doubles, and a map of
/// its distinct trigrams, no more than it has characters. A slot of the map
/// is 17 bytes, at most 16 slots for 7 trigrams, and a list of 16 bytes for
/// each or the map half its size stands beside it.
pub(super) fn reserve_detection<M: Meter>(len: usize, meter: &mut M) -> Result<(), M::Stop> {
    meter.scratch(64 * len as u64)
}

/// The tokens of one or several texts, gathered. What they take is reserved
/// from `meter` before it is allocated, a block at a time.
pub(super) struct Tokens<'m, M: Meter> {
    pub(super) list: Vec<Token>,
    meter: &'m mut M,
    /// Bytes reserved for the tokens' texts and not taken yet.
    ahead: usize,
    /// The longest token so far.
    longest: usize,
}

impl<'m, M: Meter> Tokens<'m, M> {
    /// The least reserved at a time for the tokens' texts.
    const TEXT_BLOCK: usize = 4 << 10;
    /// Room of the list at first, as a list of tokens takes it.
    const FIRST: usize = 4;

    /// Tokens to add to those of `list`.
    pub(super) fn over(list: Vec<Token>, meter: &'m mut M) -> Self {
        Self {
            list,
            meter,
            ahead: 0,
            longest: 0,
        }
    }

    /// Tell the meter of one more part of a query whose words are added.
    pub(super) fn part(&mut self) -> Result<(), M::Stop> {
        self.meter.work(1)
    }

    /// Add the tokens of `text` by the pipeline of `language`, as
    /// [`tokenize_text`] makes them.
    pub(super) fn add(&mut self, text: &str, language: &str) -> Result<(), M::Stop> {
        match language {
            "none" => self.words(text, None),
            "auto_detect" => {
                reserve_detection(text.len(), self.meter)?;
                match crate::lang::detect_language(text) {
                    Some(detected) => self.add(text, detected.name),
                    None => self.words(text, None),
                }
            }
            #[cfg(feature = "cjk-zh")]
            "chinese_jieba" => {
                // Three segments a character at most, each in two lists that
                // double, 72 bytes together, and the segmenter's path.
                self.meter.scratch(256 * text.len() as u64)?;
                self.segments(
                    text,
                    crate::cjk::CjkDictConfig::from_env().chinese_tokenizer(),
                )
            }
            #[cfg(feature = "cjk-ja")]
            "japanese_lindera" => {
                self.meter.scratch(Self::LATTICE * text.len() as u64)?;
                self.segments(
                    text,
                    crate::cjk::CjkDictConfig::from_env().japanese_tokenizer(),
                )
            }
            #[cfg(feature = "cjk-ko")]
            "korean_lindera" => {
                self.meter.scratch(Self::LATTICE * text.len() as u64)?;
                self.segments(
                    text,
                    crate::cjk::CjkDictConfig::from_env().korean_tokenizer(),
                )
            }
            lang => self.words(text, stem::algorithm_for_language(lang)),
        }
    }

    /// What the morphological analyzer takes for a character, reserved for
    /// each byte: room for 16 edges of its lattice, which most positions do
    /// not fill, and the segments made of them.
    #[cfg(any(feature = "cjk-ja", feature = "cjk-ko"))]
    const LATTICE: u64 = 1 << 10;

    /// Add the words of `text`, lowercased and stemmed by `algorithm`.
    ///
    /// Uses the same tokenizer as tantivy's QueryParser to ensure consistency
    /// between index-time and query-time tokenization. SimpleTokenizer splits
    /// on non-alphanumeric boundaries (not just whitespace), so "ERR_TIMEOUT"
    /// becomes ["err", "timeout"].
    fn words(&mut self, text: &str, algorithm: Option<frostem::Algorithm>) -> Result<(), M::Stop> {
        let mut tokenizer = SimpleTokenizer::default();
        let stemmer = algorithm.map(frostem::Stemmer::new);
        self.gather(text.len(), tokenizer.token_stream(text), stemmer.as_ref())
    }

    /// Add the segments a dictionary finds in `text`, or its words when the
    /// dictionary could not be loaded. Lowercased too, for mixed CJK and
    /// ASCII.
    #[cfg(any(feature = "cjk-zh", feature = "cjk-ja", feature = "cjk-ko"))]
    fn segments<T: Tokenizer, E: std::fmt::Display>(
        &mut self,
        text: &str,
        tokenizer: Result<T, E>,
    ) -> Result<(), M::Stop> {
        match tokenizer {
            Ok(mut tokenizer) => self.gather(text.len(), tokenizer.token_stream(text), None),
            Err(e) => {
                tracing::error!("failed to create a CJK tokenizer: {e}");
                self.words(text, None)
            }
        }
    }

    /// Add every token of `stream`, which reads a text of `len` bytes.
    fn gather(
        &mut self,
        len: usize,
        mut stream: impl TokenStream,
        stemmer: Option<&frostem::Stemmer>,
    ) -> Result<(), M::Stop> {
        // The stream copies each token into one buffer, which is no longer
        // than the text: that buffer doubled, beside the one it replaces.
        self.meter.scratch(3 * len as u64)?;
        while stream.advance() {
            let t = stream.token();
            self.reserve_token(t.text.len())?;
            let lowered = t.text.to_lowercase();
            let text = match stemmer {
                Some(stemmer) => stemmer.stem(&lowered).into_owned(),
                None => lowered,
            };
            self.list.push(Token {
                offset_from: t.offset_from,
                offset_to: t.offset_to,
                position: t.position,
                position_length: t.position_length,
                text,
            });
        }
        Ok(())
    }

    /// Reserve what a token of `len` bytes takes: its slot in the list, and
    /// its text. Lowercase it is at most half longer, in a buffer that
    /// doubles; a stem is no longer than its word but for a few bytes.
    fn reserve_token(&mut self, len: usize) -> Result<(), M::Stop> {
        const FEW: usize = 32;
        // The lowercase word is let go once its stem is made of it, so that
        // of the longest token covers every one.
        let mut text = 3 * len + FEW;
        if len > self.longest {
            text += 6 * (len - self.longest);
            self.longest = len;
        }
        if text > self.ahead {
            let block = text.max(Self::TEXT_BLOCK);
            self.meter.scratch(block as u64)?;
            self.ahead += block;
        }
        self.ahead -= text;
        if self.list.len() == self.list.capacity() {
            let room = (2 * self.list.capacity()).max(Self::FIRST);
            // The old lists were reserved each as it was taken, so the one
            // moved from is covered beside the new.
            self.meter
                .scratch((room * core::mem::size_of::<Token>()) as u64)?;
            self.list.reserve_exact(room - self.list.len());
        }
        Ok(())
    }
}

/// Check if a language name is recognized.
///
/// Returns `true` for "none", "auto_detect", all Snowball languages,
/// and CJK languages (when their features are enabled).
pub fn is_known_language(lang: &str) -> bool {
    match lang {
        "none" | "auto_detect" => true,
        #[cfg(feature = "cjk-zh")]
        "chinese_jieba" => true,
        #[cfg(feature = "cjk-ja")]
        "japanese_lindera" => true,
        #[cfg(feature = "cjk-ko")]
        "korean_lindera" => true,
        other => stem::algorithm_for_language(other).is_some(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
