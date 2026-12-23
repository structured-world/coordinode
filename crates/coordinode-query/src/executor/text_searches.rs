//! The text indexes a statement's searches run on, taken from one state of
//! the store.
//!
//! Each operator searches its text index when its rows come to it, and a
//! commit may land between two of them: a word moved from one property to
//! another by that commit would be found by both or by neither. So the first
//! search takes every index the statement may still search, at every
//! valid-time instant it searches at, and each later one runs on what was
//! taken. Only searches the statement comes to are run.
//!
//! What the statement itself writes is read again before the next search, the
//! nodes it wrote alone: what others committed stays as it was taken.

use std::sync::Arc;

use crate::index::text_registry::TextView;
use crate::plan::expr::Expr;
use crate::planner::logical::LogicalOp;
use crate::planner::text_searches::{SearchedText, SharedSearches, for_each_instant_of};

/// What the text searches of the running statement share.
#[derive(Debug, Default)]
pub struct TextSearches {
    /// What the statement searches, when it searches more than once.
    shared: Option<Arc<SharedSearches>>,
    /// Each instant the plan names, by the place of its expression in the
    /// plan: one that reads the clock is evaluated once for the statement.
    named: Vec<(usize, i64)>,
    view: Option<TextView>,
    /// The statement wrote since `view` last read its writes.
    outdated: bool,
    /// An operator that writes is running: a search inside it may follow any
    /// of its writes.
    writing: bool,
}

/// Where an expression stands in a plan that is not moved while it runs.
fn place(expr: &Expr) -> usize {
    core::ptr::from_ref(expr) as usize
}

impl TextSearches {
    /// The searches of a statement
    /// ([`shared_text_searches`](crate::planner::text_searches::shared_text_searches)).
    pub fn over(shared: Option<Arc<SharedSearches>>) -> Self {
        Self {
            shared,
            ..Self::default()
        }
    }

    /// Whether [`Self::name_instants`] has anything to find.
    pub(crate) fn names_instants(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|shared| shared.names_instants)
    }

    /// Learn the instants the plan under `root` names, which `evaluate` gives
    /// the values of (`None` for one that names none). The plan has to stay
    /// where it is from here on.
    pub(crate) fn name_instants(
        &mut self,
        root: &mut LogicalOp,
        evaluate: impl Fn(&Expr) -> Option<i64>,
    ) {
        if self.names_instants() {
            for_each_instant_of(root, &mut |_, at| {
                if let Some(value) = evaluate(at) {
                    self.named.push((place(at), value));
                }
            });
        }
    }

    /// The value of the instant `at`, an expression of the plan, if it was
    /// learnt.
    pub(crate) fn instant(&self, at: &Expr) -> Option<i64> {
        let found = self.named.iter().find(|(known, _)| *known == place(at));
        found.map(|(_, value)| *value)
    }

    /// The instants to take a view for, ascending: `at`, the one searched at
    /// now, and with it every other one the statement may search at, `now`
    /// among them.
    pub(crate) fn instants(&self, at: i64, now: i64) -> Vec<i64> {
        let mut instants = vec![at];
        if self.shared.is_some() {
            instants.push(now);
            instants.extend(self.named.iter().map(|(_, value)| *value));
            instants.sort_unstable();
            instants.dedup();
        }
        instants
    }

    /// What the statement searches, when it searches more than once.
    pub(crate) fn searched_texts(&self) -> &[SearchedText] {
        self.shared.as_ref().map_or(&[], |shared| &shared.searched)
    }

    /// An operator that writes begins; what this returns goes to
    /// [`Self::end_write`].
    pub(crate) fn begin_write(&mut self) -> bool {
        core::mem::replace(&mut self.writing, true)
    }

    /// The operator ended, and with it the writes inside `enclosing`.
    pub(crate) fn end_write(&mut self, enclosing: bool) {
        self.writing = enclosing;
        self.outdated = self.view.is_some();
    }

    /// The view to search: the one kept, once `read_own` has read into it
    /// what the statement wrote meanwhile, else one `take`n now. `read_own`
    /// tells with `false` that the view cannot be brought up to date and is
    /// taken anew.
    ///
    /// # Errors
    ///
    /// What `take` or `read_own` fails with. No view is kept then.
    pub(crate) fn view<E>(
        &mut self,
        take: impl FnOnce(&Self) -> Result<TextView, E>,
        read_own: impl FnOnce(&mut TextView) -> Result<bool, E>,
    ) -> Result<&mut TextView, E> {
        let mut kept = self.view.take();
        if (self.outdated || self.writing)
            && let Some(view) = &mut kept
            && !read_own(view)?
        {
            kept = None;
        }
        self.outdated = false;
        let view = match kept {
            Some(view) => view,
            None => take(self)?,
        };
        Ok(self.view.insert(view))
    }

    /// A search ended. A view no other search shares is let go.
    pub(crate) fn searched(&mut self) {
        if self.shared.is_none() {
            self.view = None;
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
