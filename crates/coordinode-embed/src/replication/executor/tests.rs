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

/// A read that takes time in proportion to `n`, checking its budget as it
/// goes.
fn slow(n: u64) -> String {
    format!("UNWIND range(1, {n}) AS x WITH x WHERE x % 7 = 3 RETURN count(x) AS c")
}

/// How long [`slow`] of `n` takes here, the median of three runs.
fn timed(db: &RwLock<Database>, n: u64) -> Duration {
    let mut runs: Vec<Duration> = (0..3)
        .map(|_| {
            let started = Instant::now();
            db.read()
                .execute_cypher_shared(&slow(n), None, None, None, None)
                .expect("the slow read runs");
            started.elapsed()
        })
        .collect();
    runs.sort();
    runs[1]
}

/// A routed transaction's first statement has one end on the member that
/// runs it, fixed when it arrives: the time its start spends waiting for its
/// causal bound is not given again to the begin and the statement. Here the
/// start waits for an earlier commit in flight for part of the time, and the
/// statement then needs more than what is left but less than the time sent
/// in full: it ends with its deadline, by the original end, and returns no
/// rows. The ingress keeps no timer of its own here. Before, the begin and
/// the statement each took the sent time afresh once the start was met, so
/// the statement ran to its end past the original deadline.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_routed_first_statement_ends_by_its_one_deadline_on_the_member() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(Database::open(dir.path()).expect("open")));
    // A read that takes long enough to tell the two ends apart.
    let mut n = 200_000;
    let mut takes = timed(&database, n);
    while takes < Duration::from_millis(300) {
        n *= 2;
        takes = timed(&database, n);
    }
    // The statement needs about 0.72 of the time sent; the start's wait
    // spends 0.45 of it first, leaving less than the statement needs.
    let sent = takes.mul_f64(1.0 / 0.72);
    let start_wait = sent.mul_f64(0.45);

    let engine = database.read().engine_shared();
    let oracle = engine.oracle().expect("the store keeps a clock");
    let (after_ts, held) = engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("an earlier commit in flight");
    let executor = Arc::new(MemberCommandExecutor::new(
        Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let statement = RoutedStatement {
        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: slow(n),
        params: HashMap::new(),
        settings: RoutedSettings::default(),
        transaction: Some(TransactionId::from_raw([0x42; 16])),
        operation: None,
        deadline: Some(sent),
        source: None,
        start: Some(TransactionStart {
            after_ts: Some(after_ts),
            readiness: Readiness::Await,
            ..TransactionStart::default()
        }),
    };
    let started = Instant::now();
    // The end its member fixes when it arrives.
    let deadline = super::deadline_after(statement.deadline);
    let running = {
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
    };
    tokio::time::sleep(start_wait).await;
    assert!(
        !running.is_finished(),
        "the start waits for the commit in flight"
    );
    drop(held);
    let ran = running.await.expect("joined");
    let elapsed = started.elapsed();
    assert!(
        matches!(ran, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "the statement ends with its deadline, not its rows, after {elapsed:?} of {sent:?}: {ran:?}"
    );
    assert!(
        elapsed < sent + sent.mul_f64(0.2),
        "it ended by the original deadline: {elapsed:?} of {sent:?}"
    );
}
