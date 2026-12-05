//! The `statement_timeout` setting of a PostgreSQL wire connection.
//!
//! PostgreSQL's spelling (documentation, 20.11.2 "Statement Behavior" and the
//! `SET` / `RESET` / `SHOW` reference pages): an integer is milliseconds, a
//! quoted value may name a unit (`us`, `ms`, `s`, `min`, `h`, `d`, 20.1.1
//! "Parameter Names and Values"), and zero disables the timer. `SET LOCAL`
//! lasts until the end of the current transaction, and outside a
//! transaction block it has no effect. `DEFAULT` and `RESET` return to the
//! server's value.

use std::time::Duration;

use coordinode_core::txn::command::StatementTimeout;

/// The largest value PostgreSQL takes, in milliseconds (`INT_MAX`).
const MAX_MS: u64 = i32::MAX as u64;

/// A statement about the connection's statement timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeoutCommand {
    /// `SET [SESSION | LOCAL] statement_timeout TO value`; `None` for
    /// `DEFAULT`, the server's value.
    Set {
        local: bool,
        value: Option<StatementTimeout>,
    },
    /// `RESET statement_timeout`: the server's value.
    Reset,
    /// `SHOW statement_timeout`.
    Show,
}

/// A refused statement timeout command: the SQLSTATE and the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refused {
    pub(crate) sqlstate: &'static str,
    pub(crate) message: String,
}

/// The command `statement` makes about the statement timeout; `None` for
/// any other statement.
pub(crate) fn command(statement: &str) -> Option<Result<TimeoutCommand, Refused>> {
    // `=` may touch its neighbours: `statement_timeout=5000`.
    let spaced = statement.trim().replace('=', " = ");
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let lower = |i: usize| words.get(i).map(|w| w.to_ascii_lowercase());
    let named = |i: usize| lower(i).as_deref() == Some("statement_timeout");
    match lower(0).as_deref() {
        Some("show") if named(1) && words.len() == 2 => Some(Ok(TimeoutCommand::Show)),
        Some("reset") if named(1) && words.len() == 2 => Some(Ok(TimeoutCommand::Reset)),
        Some("set") => {
            let (local, at) = match lower(1).as_deref() {
                Some("local") => (true, 2),
                Some("session") => (false, 2),
                _ => (false, 1),
            };
            if !named(at) {
                return None;
            }
            if !matches!(lower(at + 1).as_deref(), Some("to" | "=")) || words.len() < at + 3 {
                return Some(Err(Refused {
                    sqlstate: "42601",
                    message: "syntax error: SET statement_timeout TO <value>".to_owned(),
                }));
            }
            // A quoted value may hold blanks: `'5 s'`.
            let text = words[at + 2..].join(" ");
            Some(value(&text).map(|value| TimeoutCommand::Set { local, value }))
        }
        _ => None,
    }
}

/// The value a SET names; `None` for `DEFAULT`.
fn value(text: &str) -> Result<Option<StatementTimeout>, Refused> {
    let invalid = |message: String| Refused {
        sqlstate: "22023",
        message,
    };
    if text.eq_ignore_ascii_case("default") {
        return Ok(None);
    }
    let quoted = text.len() >= 2 && text.starts_with('\'') && text.ends_with('\'');
    let inner = if quoted {
        &text[1..text.len() - 1]
    } else {
        text
    };
    let inner = inner.trim();
    let digits_end = inner
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(inner.len());
    let (number, unit) = inner.split_at(digits_end);
    // A unit is only taken quoted: unquoted, `5s` is not one value.
    let unit = unit.trim();
    if !quoted && !unit.is_empty() {
        return Err(invalid(format!(
            "invalid value for parameter \"statement_timeout\": \"{text}\""
        )));
    }
    let number: f64 = number.parse().map_err(|_| {
        invalid(format!(
            "invalid value for parameter \"statement_timeout\": \"{text}\""
        ))
    })?;
    let per_unit_ms = match unit {
        "" | "ms" => 1.0,
        "us" => 0.001,
        "s" => 1_000.0,
        "min" => 60_000.0,
        "h" => 3_600_000.0,
        "d" => 86_400_000.0,
        _ => {
            return Err(invalid(format!(
                "invalid value for parameter \"statement_timeout\": \"{text}\"; valid units are \
                 \"us\", \"ms\", \"s\", \"min\", \"h\", and \"d\""
            )));
        }
    };
    // 20.1.1: a fractional value is rounded to the nearest whole unit of
    // the parameter, milliseconds here.
    let ms = (number * per_unit_ms).round();
    if !(0.0..=MAX_MS as f64).contains(&ms) {
        return Err(invalid(format!(
            "{text} is outside the valid range for parameter \"statement_timeout\" (0 .. \
             {MAX_MS})"
        )));
    }
    // In range by the check above: a whole number of milliseconds.
    let ms = ms as u64;
    Ok(Some(if ms == 0 {
        StatementTimeout::Unlimited
    } else {
        StatementTimeout::Limit(Duration::from_millis(ms))
    }))
}

/// `timeout` as `SHOW` reports it: `0` for none, else in the largest unit
/// that divides it.
pub(crate) fn render(timeout: StatementTimeout) -> String {
    let Some(limit) = timeout.limit() else {
        return "0".to_owned();
    };
    let ms = limit.as_millis();
    for (unit, size) in [
        ("d", 86_400_000u128),
        ("h", 3_600_000),
        ("min", 60_000),
        ("s", 1_000),
    ] {
        if ms % size == 0 {
            return format!("{}{unit}", ms / size);
        }
    }
    format!("{ms}ms")
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
