//! A node's live operations as a test says they are, listed within the budget
//! of the statement that reads them as the real ones are.

use coordinode_core::budget::{BudgetStop, MemoryCharge, reserve_charged};
use coordinode_core::operations::{
    ChangeStreamSnapshot, ChangeStreamTransport, ChangeStreamWait, OperationsView, SessionSnapshot,
    TransactionSnapshot, TransactionsView,
};
use coordinode_core::txn::command::{TimeoutOutcome, TransactionId};

#[derive(Default)]
pub struct Live {
    /// Number, peer and attached transactions of each session.
    pub sessions: Vec<(u64, String, Vec<TransactionId>)>,
    pub transactions: Vec<TransactionId>,
    /// Namespace and interest of each change stream.
    pub streams: Vec<(String, String)>,
}

impl OperationsView for Live {
    fn sessions(&self, paid: &mut MemoryCharge<'_>) -> Result<Vec<SessionSnapshot>, BudgetStop> {
        let mut listed = Vec::new();
        reserve_charged(&mut listed, self.sessions.len(), paid)?;
        for (session_id, peer, transactions) in &self.sessions {
            let mut attached = Vec::new();
            reserve_charged(&mut attached, transactions.len(), paid)?;
            attached.extend_from_slice(transactions);
            paid.grow(peer.len() as u64)?;
            listed.push(SessionSnapshot {
                session_id: *session_id,
                peer: peer.clone(),
                age_ms: 1,
                in_flight: 0,
                attached,
            });
        }
        Ok(listed)
    }

    fn change_streams(
        &self,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<ChangeStreamSnapshot>, BudgetStop> {
        let mut listed = Vec::new();
        reserve_charged(&mut listed, self.streams.len(), paid)?;
        for (namespace, interest) in &self.streams {
            paid.grow((namespace.len() + interest.len()) as u64)?;
            listed.push(change_stream(namespace, interest));
        }
        Ok(listed)
    }
}

impl TransactionsView for Live {
    fn transactions(
        &self,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<TransactionSnapshot>, BudgetStop> {
        let mut listed = Vec::new();
        reserve_charged(&mut listed, self.transactions.len(), paid)?;
        listed.extend(
            self.transactions
                .iter()
                .map(|&transaction| TransactionSnapshot {
                    transaction,
                    timeout_outcome: TimeoutOutcome::Rollback,
                    age_ms: 1,
                    expires_in_ms: None,
                }),
        );
        Ok(listed)
    }
}

/// A stream that delivered three entries fewer than were applied.
fn change_stream(namespace: &str, interest: &str) -> ChangeStreamSnapshot {
    ChangeStreamSnapshot {
        transport: ChangeStreamTransport::Session,
        namespace: namespace.to_owned(),
        peer: String::new(),
        principal: None,
        consumer: None,
        interest: interest.to_owned(),
        age_ms: 1,
        start: 10,
        delivered: Some(12),
        inside_unit: false,
        applied: Some(15),
        credit: None,
        waiting: ChangeStreamWait::Applied,
    }
}
