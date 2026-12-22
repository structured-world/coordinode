//! The statements of one Simple Query message.
//!
//! A Simple Query may carry several statements separated by semicolons
//! (PostgreSQL documentation, 55.2.2.1 "Multiple Statements in a Simple
//! Query"); each runs in turn, under its own statement timeout. A semicolon
//! separates only outside a string constant, a quoted identifier, a
//! dollar-quoted string and a comment (4.1.2 "Constants", 4.1.1
//! "Identifiers and Key Words", 4.1.5 "Comments").

/// The statements of `query`, in order, each with its surrounding blanks
/// removed; an empty one (nothing but blanks and comments between two
/// semicolons) is left out.
pub(crate) fn statements(query: &str) -> Vec<&str> {
    let bytes = query.as_bytes();
    let mut statements = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b';' => {
                push(&mut statements, &query[start..i]);
                i += 1;
                start = i;
            }
            // 4.1.2.2: E'...' takes backslash escapes; '...' only doubled
            // quotes.
            b'\'' => {
                let escapes = i > 0 && matches!(bytes[i - 1], b'e' | b'E');
                i = past_quoted(bytes, i + 1, b'\'', escapes);
            }
            b'"' => i = past_quoted(bytes, i + 1, b'"', false),
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                i = bytes[i..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |end| i + end + 1);
            }
            // 4.1.5: block comments nest.
            b'/' if bytes.get(i + 1) == Some(&b'*') => i = past_block_comment(bytes, i + 2),
            b'$' => i = past_dollar_quoted(query, i),
            _ => i += 1,
        }
    }
    push(&mut statements, &query[start..]);
    statements
}

/// Add `text` to `statements` unless it holds nothing but blanks and
/// comments.
fn push<'q>(statements: &mut Vec<&'q str>, text: &'q str) {
    let text = text.trim();
    if !only_comments(text) {
        statements.push(text);
    }
}

/// Whether `text` holds nothing but blanks and comments.
fn only_comments(text: &str) -> bool {
    past_comments(text).is_empty()
}

/// The words of `statement` a comment does not hold, as far as the first
/// character that is no word's: its verb, and what the verb is about.
pub(crate) fn leading_words(statement: &str) -> impl Iterator<Item = &str> {
    let mut rest = statement;
    std::iter::from_fn(move || {
        let text = past_comments(rest);
        let end = text
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(text.len());
        let (word, after) = text.split_at(end);
        rest = after;
        (!word.is_empty()).then_some(word)
    })
}

/// `text` from the first byte that is neither blank nor a comment's.
fn past_comments(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b if b.is_ascii_whitespace() => i += 1,
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                i = bytes[i..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |end| i + end + 1);
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => i = past_block_comment(bytes, i + 2),
            _ => break,
        }
    }
    // Stopped at the end, or before a byte that starts a character: every
    // byte passed was ASCII or inside a comment closed by an ASCII one.
    &text[i..]
}

/// The index past the quote closing a string or identifier opened before
/// `i`; a doubled quote stands for itself, and with `escapes` a backslash
/// escapes the byte after it. An unclosed one runs to the end.
fn past_quoted(bytes: &[u8], mut i: usize, quote: u8, escapes: bool) -> usize {
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if escapes => i += 2,
            b if b == quote => {
                if bytes.get(i + 1) == Some(&quote) {
                    i += 2;
                } else {
                    return i + 1;
                }
            }
            _ => i += 1,
        }
    }
    bytes.len()
}

/// The index past the end of a block comment whose opening ends before `i`.
fn past_block_comment(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    bytes.len()
}

/// The index past a dollar-quoted string starting at `i` (4.1.2.4: `$tag$`
/// ... `$tag$`, the tag empty or an identifier not starting with a digit);
/// `i + 1` when the `$` opens none, as in a positional parameter.
fn past_dollar_quoted(query: &str, i: usize) -> usize {
    let rest = &query[i + 1..];
    let tag_len = rest
        .find(|c: char| !(c.is_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    let tag = &rest[..tag_len];
    if tag.starts_with(|c: char| c.is_ascii_digit()) || !rest[tag_len..].starts_with('$') {
        return i + 1;
    }
    let delimiter = &query[i..i + tag_len + 2];
    let body = i + delimiter.len();
    query[body..]
        .find(delimiter)
        .map_or(query.len(), |end| body + end + delimiter.len())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
