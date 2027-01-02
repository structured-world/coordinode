//! A short list that carries what pays for it.

use core::ops::Deref;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget, QueryCharge};
use smallvec::SmallVec;

use super::list_bytes;

/// How many items lie in place, with nothing allocated and nothing charged.
const IN_PLACE: usize = 8;

/// The labels of one node, or another list as short as a rule: a few items lie
/// in place, and more take an allocation the list pays for until it is gone.
pub(crate) struct PaidList<T> {
    items: SmallVec<[T; IN_PLACE]>,
    /// Given back after the items: a field goes in the order it stands in.
    _paid: Option<QueryCharge>,
}

impl<T> PaidList<T> {
    /// The items of `items`, `at_most` of them, their room paid for before it
    /// is taken.
    ///
    /// # Errors
    ///
    /// The budget's refusal, with nothing taken.
    pub(crate) fn collect(
        at_most: usize,
        items: impl IntoIterator<Item = T>,
        budget: &Arc<QueryBudget>,
    ) -> Result<Self, BudgetStop> {
        let paid = if at_most > IN_PLACE {
            Some(budget.hold_for_query(list_bytes::<T>(at_most))?)
        } else {
            None
        };
        let mut list = SmallVec::with_capacity(at_most);
        list.extend(items);
        debug_assert!(list.len() <= at_most, "more items than were paid for");
        Ok(Self {
            items: list,
            _paid: paid,
        })
    }

    /// Keep the items `keep` says to, in their order.
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        self.items.retain(|item| keep(item));
    }
}

impl<T> Deref for PaidList<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items
    }
}
