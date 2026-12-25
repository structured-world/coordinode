//! A pattern crosses no relationship twice: which of its steps could, and
//! what each has to do about it.

use crate::cypher::ast::{Direction, RelationshipPattern};

/// What a step of a pattern does so that the pattern crosses no relationship
/// twice. The default does nothing: no other step can cross the same one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepeatGuard {
    /// The relationships this step crosses that a later step may meet again.
    pub passes_on: PassedOn,
    /// An earlier step may have crossed a relationship this one meets.
    pub skips_earlier: bool,
    /// No later step skips any: what the steps passed on ends here.
    pub ends: bool,
}

/// Which of the relationships it crosses a step passes on to the later ones.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum PassedOn {
    /// No later step can meet one again.
    #[default]
    Nothing,
    /// Only one from a node to itself can be met again.
    Loops,
    /// Any can be.
    All,
}

/// A step of a pattern: its place among the pattern's relationships as they
/// are written, and the relationship.
pub(super) type WrittenStep<'p> = (usize, &'p RelationshipPattern);

/// The guard of each of `steps`, all those of one pattern, in the order they
/// are walked in.
pub(super) fn repeat_guards(steps: &[WrittenStep<'_>]) -> Vec<RepeatGuard> {
    let skips_earlier = |at: usize| {
        let (earlier, step) = (&steps[..at], steps[at]);
        earlier
            .iter()
            .any(|other| met_by_both(*other, step) != PassedOn::Nothing)
    };
    let last_to_skip = (0..steps.len()).rev().find(|&at| skips_earlier(at));
    (0..steps.len())
        .map(|at| RepeatGuard {
            passes_on: steps[at + 1..]
                .iter()
                .map(|later| met_by_both(steps[at], *later))
                .max()
                .unwrap_or_default(),
            skips_earlier: skips_earlier(at),
            ends: last_to_skip == Some(at),
        })
        .collect()
}

/// Which relationships both steps can cross in one match.
fn met_by_both((at, one): WrittenStep<'_>, (other_at, other): WrittenStep<'_>) -> PassedOn {
    // No type named is any type.
    let share_a_type = one.rel_types.is_empty()
        || other.rel_types.is_empty()
        || one.rel_types.iter().any(|t| other.rel_types.contains(t));
    if !share_a_type {
        return PassedOn::Nothing;
    }
    // Two in a row the same way: the second starts where the first ends, so
    // one relationship is both only if it starts there too.
    let in_a_row = at.abs_diff(other_at) == 1
        && one.length.is_none()
        && other.length.is_none()
        && one.direction == other.direction
        && one.direction != Direction::Both;
    if in_a_row {
        PassedOn::Loops
    } else {
        PassedOn::All
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
