//! The functions whose answer is a text or a list of texts.
//!
//! An answer that is the argument itself is handed on. Any other is measured
//! first, so that exactly what it takes is charged before it is allocated,
//! once for the whole answer. Lengths and positions count Unicode characters,
//! not bytes. An argument of another type gives NULL.

use core::fmt::{self, Write as _};
use core::str::Split;

use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
use coordinode_core::graph::types::Value;
use smallvec::SmallVec;
use unicode_normalization::char::{
    canonical_combining_class, decompose_canonical, decompose_compatible,
};
use unicode_normalization::{
    IsNormalized, UnicodeNormalization as _, is_nfc_quick, is_nfd_quick, is_nfkc_quick,
    is_nfkd_quick,
};

use super::eval::{Arguments, EvalError};
use super::evaluated::{Evaluated, ListBuilder, Placed, SLOT, list_len, pay, pay_counted};

/// Counts what is written to it.
#[derive(Default)]
pub(crate) struct Measured(pub(crate) usize);

impl fmt::Write for Measured {
    fn write_str(&mut self, part: &str) -> fmt::Result {
        self.0 += part.len();
        Ok(())
    }
}

fn argument<'a>(args: &'a Arguments<'_, '_>, at: usize) -> Option<&'a Value> {
    args.get(at).map(Evaluated::as_value)
}

fn text<'a>(args: &'a Arguments<'_, '_>, at: usize) -> Option<&'a str> {
    match argument(args, at)? {
        Value::String(text) => Some(text),
        _ => None,
    }
}

fn integer(args: &Arguments<'_, '_>, at: usize) -> Option<i64> {
    match argument(args, at)? {
        Value::Int(n) => Some(*n),
        _ => None,
    }
}

/// A count of characters given as an argument; none is negative.
fn characters(args: &Arguments<'_, '_>, at: usize) -> Option<usize> {
    usize::try_from(integer(args, at)?).ok()
}

/// The first argument itself.
fn first<'v, 'b>(args: Arguments<'v, 'b>) -> Evaluated<'v, 'b> {
    args.into_iter().next().unwrap_or(Evaluated::NULL)
}

/// The part of the first argument `cut` leaves; the argument itself when that
/// is all of it.
pub(super) fn part<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
    cut: impl FnOnce(&str) -> &str,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(whole) = text(&args, 0) else {
        return Ok(Evaluated::NULL);
    };
    let part = cut(whole);
    if part.len() == whole.len() {
        return Ok(first(args));
    }
    Evaluated::text(part, budget)
}

/// Where the character number `at` of `text` begins, its end past the last.
fn begins(text: &str, at: usize) -> usize {
    text.char_indices()
        .nth(at)
        .map_or(text.len(), |(begins, _)| begins)
}

/// `left(s, len)`: the first `len` characters. A negative `len` gives NULL:
/// a string function never fails a statement for its argument.
pub(super) fn left<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(len) = characters(&args, 1) else {
        return Ok(Evaluated::NULL);
    };
    part(args, budget, |text| &text[..begins(text, len)])
}

/// `right(s, len)`: the last `len` characters, all of a shorter text.
pub(super) fn right<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(len) = characters(&args, 1) else {
        return Ok(Evaluated::NULL);
    };
    part(args, budget, |text| match len.checked_sub(1) {
        None => "",
        Some(before) => {
            let from = text.char_indices().nth_back(before);
            &text[from.map_or(0, |(begins, _)| begins)..]
        }
    })
}

/// `substring(s, start[, len])`: from character `start`, the first being 0;
/// to the end without a `len`. A start past the end gives an empty text, a
/// negative start or `len` NULL.
pub(super) fn substring<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(start) = characters(&args, 1) else {
        return Ok(Evaluated::NULL);
    };
    let len = match integer(&args, 2).map(usize::try_from) {
        Some(Ok(len)) => Some(len),
        Some(Err(_)) => return Ok(Evaluated::NULL),
        None => None,
    };
    part(args, budget, |text| {
        let rest = &text[begins(text, start)..];
        len.map_or(rest, |len| &rest[..begins(rest, len)])
    })
}

/// `replace(original, search, replacement)`: every occurrence replaced. An
/// empty `search` occurs before every character and at the end.
pub(super) fn replace<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let (Some(original), Some(search), Some(with)) =
        (text(&args, 0), text(&args, 1), text(&args, 2))
    else {
        return Ok(Evaluated::NULL);
    };
    let found = original.matches(search).count();
    if found == 0 {
        return Ok(first(args));
    }
    // The occurrences do not overlap, so what they take is in `original`.
    let kept = original.len() - found * search.len();
    let mut charge = budget.empty_charge();
    let bytes = pay_counted(
        &mut charge,
        kept as u128 + found as u128 * with.len() as u128,
    )?;
    let mut replaced = String::with_capacity(bytes);
    let mut copied = 0;
    for (at, occurrence) in original.match_indices(search) {
        replaced.push_str(&original[copied..at]);
        replaced.push_str(with);
        copied = at + occurrence.len();
    }
    replaced.push_str(&original[copied..]);
    Ok(Evaluated::Owned {
        value: Value::String(replaced),
        charge,
    })
}

/// The first argument through `convert`, which writes `converted` for each
/// character: `toLower` and `toUpper`.
pub(super) fn cased<'v, 'b, C: Iterator<Item = char>>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
    converted: impl Fn(char) -> C,
    convert: impl FnOnce(&str) -> String,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(text) = text(&args, 0) else {
        return Ok(Evaluated::NULL);
    };
    let made: usize = if text.is_ascii() {
        text.len()
    } else {
        text.chars().flat_map(converted).map(char::len_utf8).sum()
    };
    // Converted into as much room as the original takes. A few characters
    // grow in the other case; the text then moves to at most twice the room
    // it needs, beside the one it leaves.
    let room = if made <= text.len() {
        text.len()
    } else {
        3 * made
    };
    Evaluated::made_within(room as u64, budget, || Value::String(convert(text)))
}

/// `reverse(x)`: a text by its characters, or a list.
pub(super) fn reverse<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    if let Some(text) = text(&args, 0) {
        let mut charge = budget.empty_charge();
        pay(&mut charge, text.len() as u64)?;
        let mut reversed = String::with_capacity(text.len());
        reversed.extend(text.chars().rev());
        return Ok(Evaluated::Owned {
            value: Value::String(reversed),
            charge,
        });
    }
    let list = first(args);
    if list_len(list.as_value()).is_none() {
        return Ok(Evaluated::NULL);
    }
    let mut list = list.into_owned(budget)?;
    if let Evaluated::Owned { value, .. } = &mut list {
        match value {
            Value::Array(items) => items.reverse(),
            Value::Document(rmpv::Value::Array(items)) => items.reverse(),
            _ => {}
        }
    }
    Ok(list)
}

/// The parts of a text at each depth of the delimiters being applied.
type OpenParts<'a> = SmallVec<[Split<'a, &'a str>; 4]>;

/// Bytes searched for a delimiter that count as one unit of work.
const SEARCHED_PER_UNIT: usize = 64;

/// Gives `take` every part of `text` split on the first of `delimiters`, each
/// of those on the second, and so on, in the order of the text. Every search
/// is counted in `work` before it is made, whether it finds anything or not:
/// a delimiter that is nowhere still has the whole part read for it.
fn each_part<'a>(
    text: &'a str,
    delimiters: &'a [&'a str],
    open: &mut OpenParts<'a>,
    work: &mut BatchedWork<'_>,
    mut take: impl FnMut(&'a str),
) -> Result<(), BudgetStop> {
    let mut search = |part: &'a str, delimiter: &'a str| {
        work.add(1 + (part.len() / SEARCHED_PER_UNIT) as u64)?;
        Ok::<_, BudgetStop>(part.split(delimiter))
    };
    let [outermost, ..] = delimiters else {
        take(text);
        return Ok(());
    };
    open.push(search(text, outermost)?);
    while let Some(parts) = open.last_mut() {
        match (parts.next(), delimiters.get(open.len())) {
            (Some(part), Some(delimiter)) => open.push(search(part, delimiter)?),
            (Some(part), None) => take(part),
            (None, _) => {
                open.pop();
            }
        }
    }
    Ok(())
}

/// `split(original, delimiter)`: the texts between delimiters, of which there
/// may be one or a list (split on any). An empty delimiter splits nothing.
pub(super) fn split<'v, 'b>(
    whole: Evaluated<'v, 'b>,
    delimiters: &Placed<'_, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, EvalError> {
    let Some(original) = whole.as_value().as_str() else {
        return Ok(Evaluated::NULL);
    };
    let one = delimiters.text();
    let given = match one {
        Some(_) => 1,
        None => match delimiters.list_len() {
            Some(given) => given,
            None => return Ok(Evaluated::NULL),
        },
    };
    let splits = |at: usize| {
        let delimiter = one.or_else(|| delimiters.text_at(at))?;
        (!delimiter.is_empty()).then_some(delimiter)
    };
    let mut work = BatchedWork::new(budget);
    // Pays for the delimiters beside the list and the parts open at once:
    // bound before them, it goes after them.
    let mut scratch = budget.empty_charge();
    let mut applied = SmallVec::<[&str; 4]>::new();
    for at in 0..given {
        work.add(1)?;
        let Some(delimiter) = splits(at) else {
            continue;
        };
        let room = applied.capacity();
        if applied.len() == room {
            // Both buffers are there while the delimiters move.
            scratch.grow((2 * room * size_of::<&str>()) as u64)?;
            let moved = if applied.spilled() { room } else { 0 };
            applied.reserve_exact(room);
            scratch.shrink((moved * size_of::<&str>()) as u64);
        }
        applied.push(delimiter);
    }
    if applied.is_empty() {
        work.finish()?;
        let mut parts = ListBuilder::with_slots(1, budget)?;
        parts.push(whole)?;
        return Ok(parts.finish());
    }
    let mut open = OpenParts::new();
    if applied.len() > open.inline_size() {
        scratch.grow((applied.len() * size_of::<Split<'_, &str>>()) as u64)?;
        open.reserve_exact(applied.len());
    }

    let (mut count, mut bytes) = (0usize, 0usize);
    each_part(original, &applied, &mut open, &mut work, |part| {
        count += 1;
        bytes += part.len();
    })?;
    let mut charge = budget.empty_charge();
    pay(&mut charge, count as u64 * SLOT + bytes as u64)?;
    let mut parts = Vec::with_capacity(count);
    each_part(original, &applied, &mut open, &mut work, |part| {
        parts.push(Value::String(part.to_owned()));
    })?;
    work.finish()?;
    Ok(Evaluated::Owned {
        value: Value::Array(parts),
        charge,
    })
}

/// The length of `value` as a text, for a value that converts to one.
fn text_bytes(value: &Value) -> Option<usize> {
    let mut measured = Measured::default();
    match value {
        Value::String(text) => return Some(text.len()),
        Value::Int(n) => write!(measured, "{n}"),
        Value::Float(x) => write!(measured, "{x}"),
        Value::Bool(b) => write!(measured, "{b}"),
        _ => return None,
    }
    .ok()?;
    Some(measured.0)
}

/// `value` as a text of the `bytes` [`text_bytes`] gave for it, NULL without.
fn as_text(value: &Value, bytes: Option<usize>) -> Value {
    let Some(bytes) = bytes else {
        return Value::Null;
    };
    let mut text = String::with_capacity(bytes);
    let written = match value {
        Value::String(whole) => text.write_str(whole),
        Value::Int(n) => write!(text, "{n}"),
        Value::Float(x) => write!(text, "{x}"),
        Value::Bool(b) => write!(text, "{b}"),
        _ => Err(fmt::Error),
    };
    written.map_or(Value::Null, |()| Value::String(text))
}

/// `toString(x)` of a text, a number or a truth value; NULL for others.
pub(super) fn to_string<'v, 'b>(
    value: Evaluated<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    if matches!(value.as_value(), Value::String(_)) {
        return Ok(value);
    }
    let bytes = text_bytes(value.as_value());
    let mut charge = budget.empty_charge();
    pay(&mut charge, bytes.unwrap_or(0) as u64)?;
    Ok(Evaluated::Owned {
        value: as_text(value.as_value(), bytes),
        charge,
    })
}

/// `normalize(s[, form])`: one of the Unicode normal forms, NFC when none is
/// named. NULL for a form there is not.
pub(super) fn normalize<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let Some(original) = text(&args, 0) else {
        return Ok(Evaluated::NULL);
    };
    let name = text(&args, 1).unwrap_or("NFC");
    let is = |form: &str| name.eq_ignore_ascii_case(form);
    let (checked, compatible) = if is("NFC") {
        (is_nfc_quick(original.chars()), false)
    } else if is("NFD") {
        (is_nfd_quick(original.chars()), false)
    } else if is("NFKC") {
        (is_nfkc_quick(original.chars()), true)
    } else if is("NFKD") {
        (is_nfkd_quick(original.chars()), true)
    } else {
        return Ok(Evaluated::NULL);
    };
    if checked == IsNormalized::Yes {
        return Ok(first(args));
    }
    // Held while the text is walked, and given back with the walk.
    let mut scratch = budget.empty_charge();
    pay(&mut scratch, reordering_bytes(original, compatible))?;
    match (is("NFC") || is("NFKC"), compatible) {
        (true, false) => collected(|| original.nfc(), budget),
        (true, true) => collected(|| original.nfkc(), budget),
        (false, false) => collected(|| original.nfd(), budget),
        (false, true) => collected(|| original.nfkd(), budget),
    }
}

/// The characters `walk` gives, counted by a first walk.
fn collected<'v, 'b, C: Iterator<Item = char>>(
    walk: impl Fn() -> C,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let bytes = walk().map(char::len_utf8).sum();
    let mut charge = budget.empty_charge();
    pay(&mut charge, bytes as u64)?;
    let mut text = String::with_capacity(bytes);
    for character in walk() {
        text.push(character);
    }
    Ok(Evaluated::Owned {
        value: Value::String(text),
        charge,
    })
}

/// What normalizing `text` holds beside its answer. The combining marks after
/// a character are put in order together, so all of the longest run of them
/// is held at once, and nothing for the few that need no allocation.
fn reordering_bytes(text: &str, compatible: bool) -> u64 {
    /// Marks held without allocating.
    const INLINE: usize = 4;
    /// A mark with its class, in a buffer that doubles beside the one it
    /// leaves or beside a copy being sorted, and once more to be recomposed.
    const MARK: usize = 3 * size_of::<(u8, char)>() + 3 * size_of::<char>();
    let (mut run, mut longest) = (0usize, 0usize);
    let mut count = |decomposed: char| {
        run = match canonical_combining_class(decomposed) {
            0 => 1,
            _ => run + 1,
        };
        longest = longest.max(run);
    };
    for character in text.chars() {
        if compatible {
            decompose_compatible(character, &mut count);
        } else {
            decompose_canonical(character, &mut count);
        }
    }
    if longest <= INLINE {
        return 0;
    }
    (longest * MARK) as u64
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
