//! Language stemmers via Snowball (frostem, built from Snowball's own
//! algorithms).
//!
//! Provides per-language stemmer selection and a convenience function
//! to stem text using a named language. The `"auto"` language uses
//! whatlang-rs to detect the language automatically.

use frostem::{Algorithm, Stemmer};
use std::borrow::Cow;

/// Supported stemmer language names.
///
/// Maps string names (as used in analyzer config) to a Snowball algorithm.
/// Returns `None` for unknown languages or CJK (which need tokenizers, not stemmers).
/// Letter case does not matter. A name comes from a node's property as well,
/// of any length: no more of it is read or kept than the longest known one.
pub fn algorithm_for_language(lang: &str) -> Option<Algorithm> {
    const LONGEST: usize = "portuguese".len();
    let mut name = [0; LONGEST];
    let mut len = 0;
    for letter in lang.chars().flat_map(char::to_lowercase) {
        if !letter.is_ascii() || len == LONGEST {
            return None;
        }
        name[len] = letter as u8;
        len += 1;
    }
    match core::str::from_utf8(&name[..len]).ok()? {
        "arabic" | "ar" => Some(Algorithm::Arabic),
        "armenian" | "hy" => Some(Algorithm::Armenian),
        "danish" | "da" => Some(Algorithm::Danish),
        "dutch" | "nl" => Some(Algorithm::Dutch),
        "english" | "en" => Some(Algorithm::English),
        "finnish" | "fi" => Some(Algorithm::Finnish),
        "french" | "fr" => Some(Algorithm::French),
        "german" | "de" => Some(Algorithm::German),
        "greek" | "el" => Some(Algorithm::Greek),
        "hungarian" | "hu" => Some(Algorithm::Hungarian),
        "italian" | "it" => Some(Algorithm::Italian),
        "norwegian" | "no" | "nb" => Some(Algorithm::Norwegian),
        "portuguese" | "pt" => Some(Algorithm::Portuguese),
        "romanian" | "ro" => Some(Algorithm::Romanian),
        "russian" | "ru" => Some(Algorithm::Russian),
        "spanish" | "es" => Some(Algorithm::Spanish),
        "swedish" | "sv" => Some(Algorithm::Swedish),
        "tamil" | "ta" => Some(Algorithm::Tamil),
        "turkish" | "tr" => Some(Algorithm::Turkish),
        "ukrainian" | "uk" => Some(Algorithm::Ukrainian),
        _ => None,
    }
}

/// Stem a single word using the specified language.
///
/// Returns the stemmed form, or the original word if the language
/// is not supported.
pub fn stem_word<'a>(word: &'a str, lang: &str) -> Cow<'a, str> {
    match algorithm_for_language(lang) {
        Some(algo) => Stemmer::new(algo).stem(word),
        None => Cow::Borrowed(word),
    }
}

/// List all supported stemmer language names.
pub fn supported_languages() -> &'static [&'static str] {
    &[
        "arabic",
        "armenian",
        "danish",
        "dutch",
        "english",
        "finnish",
        "french",
        "german",
        "greek",
        "hungarian",
        "italian",
        "norwegian",
        "portuguese",
        "romanian",
        "russian",
        "spanish",
        "swedish",
        "tamil",
        "turkish",
        "ukrainian",
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
