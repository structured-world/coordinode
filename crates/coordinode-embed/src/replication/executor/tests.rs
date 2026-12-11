use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::txn::command::{ActingContext, AdmissionSignal, TransactionId};
use coordinode_core::txn::read_concern::Readiness;
use parking_lot::RwLock;

use super::MemberCommandExecutor;
use crate::replication::admission::Admitter;
use crate::replication::routing::{
    AnswerWriter, CommandExecutor, RoutedSettings, RoutedStatement, TransactionStart,
};
use crate::{Database, DatabaseError};

/// A routed transaction's first statement runs every stage on its member by
/// the one end the member fixed when it arrived, never by the time the wire
/// carried taken afresh. Here that end has already passed while the wire
/// still names half a minute: the start has no bound to wait for, and the
/// begin and the statement end with the deadline, so nothing of the
/// statement is written. Before, the begin and the statement each turned the
/// time sent into a new end of their own, and the statement ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routed_first_statement_ends_by_its_one_deadline_on_the_member() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(Database::open(dir.path()).expect("open")));
    let executor = Arc::new(MemberCommandExecutor::new(
        Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let statement = RoutedStatement {
        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: "CREATE (:Late) RETURN 1 AS one".to_owned(),
        params: HashMap::new(),
        settings: RoutedSettings::default(),
        transaction: Some(TransactionId::from_raw([0x42; 16])),
        operation: None,
        // What crossed the wire: far more than is left.
        deadline: Some(Duration::from_secs(30)),
        source: None,
        start: Some(TransactionStart {
            readiness: Readiness::Await,
            ..TransactionStart::default()
        }),
        for_update: false,
    };
    // The end the member fixed when it arrived, passed since.
    let arrived = Instant::now();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let deadline = Some(arrived);
    let ran = {
        let executor = Arc::clone(&executor);
        tokio::task::spawn_blocking(move || {
            executor.execute(
                statement,
                &CancelFlag::new(),
                &AdmissionSignal::new(|| {}),
                &mut AnswerWriter::unread(),
                deadline,
            )
        })
        .await
        .expect("joined")
    };
    assert!(
        matches!(ran, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "the statement ends with its member's deadline, not the time sent: {ran:?}"
    );
}
