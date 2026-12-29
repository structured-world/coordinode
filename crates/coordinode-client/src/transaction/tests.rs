use std::collections::HashMap;

use tonic_types::{ErrorDetails, StatusExt as _};

use super::*;
use crate::operation::{Issuer, IssuerState};

fn op() -> OperationRef {
    Issuer::new(
        IssuerState {
            issuer: [1; 16],
            incarnation: 1,
            next_sequence: 1,
            deployment: [2; 16],
        },
        None,
    )
    .allocate()
    .unwrap()
}

fn refusal(code: tonic::Code, reason: &str, metadata: &[(&str, &str)]) -> ClientError {
    let metadata: HashMap<String, String> = metadata
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    tonic::Status::with_error_details(
        code,
        "refused",
        ErrorDetails::with_error_info(reason, "coordinode.dev", metadata),
    )
    .into()
}

/// Transaction IDs are version-4 UUIDs, and two are never equal.
#[test]
fn transaction_ids_are_random_uuids() {
    let a = random_txid();
    let b = random_txid();
    assert_ne!(a, b);
    assert_eq!(a[6] >> 4, 4, "version 4");
    assert_eq!(a[8] >> 6, 0b10, "RFC 9562 variant");
}

/// A refusal naming a settled operation becomes OperationSettled with its
/// outcome; one without an operation stays the plain refusal.
#[test]
fn a_settled_refusal_names_its_operation() {
    let operation = op();
    let settled = settle(
        Some(operation),
        refusal(
            tonic::Code::FailedPrecondition,
            "OPERATION_SETTLED",
            &[("outcome", "COMMITTED"), ("commit_ts", "8")],
        ),
    );
    match settled {
        ClientError::OperationSettled {
            operation: named,
            outcome,
            ..
        } => {
            assert_eq!(named, operation);
            assert_eq!(outcome, crate::OperationOutcome::Committed { commit_ts: 8 });
        }
        other => panic!("{other}"),
    }
    let unbound = settle(
        None,
        refusal(tonic::Code::FailedPrecondition, "OPERATION_SETTLED", &[]),
    );
    assert!(matches!(unbound, ClientError::Server(_)), "{unbound}");
}

/// An outcome the server itself does not know is an unknown outcome of the
/// operation, never a refusal.
#[test]
fn a_server_unknown_outcome_carries_the_operation() {
    let operation = op();
    let unknown = settle(
        Some(operation),
        refusal(tonic::Code::Unavailable, "WRITE_OUTCOME_UNKNOWN", &[]),
    );
    assert!(
        matches!(unknown, ClientError::OutcomeUnknown { operation: named, .. } if named == operation),
        "{unknown}"
    );
}

/// A plain refusal of a bound write stays a refusal: nothing was applied.
#[test]
fn a_conflict_stays_a_refusal() {
    let refused = settle(
        Some(op()),
        refusal(tonic::Code::Aborted, "TRANSACTION_CONFLICT", &[]),
    );
    assert_eq!(refused.reason(), Some(Reason::TransactionConflict));
}

/// A lost commit answer with an operation is resolvable; without one it is
/// the bare cause.
#[test]
fn a_lost_commit_answer_is_resolvable_only_with_an_operation() {
    let operation = op();
    assert!(matches!(
        unknown(Some(operation), ClientError::SessionClosed),
        ClientError::OutcomeUnknown { .. }
    ));
    assert!(matches!(
        unknown(None, ClientError::SessionClosed),
        ClientError::SessionClosed
    ));
}

/// Expectations carry the version, or its absence for create-if-absent.
#[test]
fn expectations_carry_versions() {
    assert_eq!(Expect::version(5, 9).to_proto().version, Some(9));
    assert_eq!(Expect::absent(5).to_proto().version, None);
    assert_eq!(Expect::absent(5).to_proto().node_id, 5);
}

/// An open transaction on a link with no server behind it.
fn open_on(link: Arc<SessionLink>) -> Transaction {
    Transaction {
        link,
        txid: random_txid(),
        operation: None,
        state: State::Open,
        source_tracking: false,
        causal: Arc::default(),
        settings: Settings::default(),
    }
}

/// The frames sent so far, without waiting.
fn sent(
    frames: &mut tokio::sync::mpsc::Receiver<crate::proto::session::ClientFrame>,
) -> Vec<client_frame::Op> {
    let mut ops = Vec::new();
    while let Ok(frame) = frames.try_recv() {
        ops.extend(frame.op);
    }
    ops
}

/// A statement whose call is dropped after its Execute left the client and
/// before its answer ended (a `select!` or a timeout around it): whether it
/// ran, and what it did, is unknown. The transaction does not continue: a
/// commit after it is refused here and no Commit leaves the client. The
/// interrupted statement is cancelled at the server and its answer is no
/// longer routed, and the dropped transaction asks for its rollback.
#[tokio::test]
async fn a_commit_after_an_interrupted_statement_sends_no_commit() {
    let (link, mut frames) = SessionLink::detached(16);
    let mut tx = open_on(Arc::clone(&link));
    let execute_id = {
        let run = tx.execute("CREATE (n:Interrupted)");
        tokio::pin!(run);
        let frame = tokio::select! {
            ran = &mut run => panic!("answered with no server: {ran:?}"),
            frame = frames.recv() => frame.expect("the Execute left the client"),
        };
        assert!(
            matches!(frame.op, Some(client_frame::Op::Execute(_))),
            "{frame:?}"
        );
        frame.request_id
        // The call is dropped here, before any answer.
    };

    // A commit sent here would wait for an answer that never comes.
    let committed = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        tx.commit(CommitOptions::default()),
    )
    .await;
    let committed = match committed {
        Ok(committed) => committed,
        Err(_) => {
            let ops = sent(&mut frames);
            panic!("the commit went out and waited for its answer: {ops:?}");
        }
    };
    assert!(
        matches!(committed, Err(ClientError::InvalidArgument(_))),
        "{committed:?}"
    );
    let ops = sent(&mut frames);
    assert!(
        !ops.iter()
            .any(|op| matches!(op, client_frame::Op::Commit(_))),
        "no Commit after an interrupted statement: {ops:?}"
    );
    assert!(
        ops.iter().any(|op| matches!(op,
            client_frame::Op::Cancel(cancel) if cancel.target_request_id == execute_id)),
        "the interrupted statement is cancelled: {ops:?}"
    );
    assert!(
        ops.iter()
            .any(|op| matches!(op, client_frame::Op::Rollback(_))),
        "the transaction asks for its rollback: {ops:?}"
    );
    assert_eq!(link.open_routes(), 0, "its answer is no longer routed");
}

/// A commit dropped while the outbound queue has not taken it yet was never
/// sent: the dropped transaction still asks for its rollback. One the queue
/// took asks for none: it may be submitted, and its operation resolves it.
#[tokio::test]
async fn a_commit_dropped_before_it_was_queued_still_rolls_back() {
    let (link, mut frames) = SessionLink::detached(1);
    let tx = open_on(Arc::clone(&link));
    // The queue is full: the commit waits to be queued.
    assert!(link.try_send(
        link.fresh_id(),
        client_frame::Op::Cancel(Default::default())
    ));
    {
        let committing = tx.commit(CommitOptions::default());
        tokio::pin!(committing);
        // Polled once: it waits for room.
        tokio::select! {
            biased;
            done = &mut committing => panic!("committed into a full queue: {done:?}"),
            () = std::future::ready(()) => {}
        }
        // Room appears, and the caller stops waiting before the commit is
        // polled again.
        let filler = frames.recv().await.expect("the frame that filled it");
        assert!(matches!(filler.op, Some(client_frame::Op::Cancel(_))));
    }
    let ops = sent(&mut frames);
    assert!(
        !ops.iter()
            .any(|op| matches!(op, client_frame::Op::Commit(_))),
        "{ops:?}"
    );
    assert!(
        ops.iter()
            .any(|op| matches!(op, client_frame::Op::Rollback(_))),
        "the unsent commit leaves the rollback: {ops:?}"
    );
}

/// A session whose answers end when the returned sender is dropped, its
/// outbound side, `outbound` frames at most waiting there, still held.
fn ending(
    outbound: usize,
) -> (
    Arc<SessionLink>,
    tokio::sync::mpsc::Receiver<crate::proto::session::ClientFrame>,
    tokio::sync::mpsc::Sender<Result<crate::proto::session::ServerFrame, tonic::Status>>,
) {
    let (out, frames) = tokio::sync::mpsc::channel(outbound);
    let (answers, inbound) = tokio::sync::mpsc::channel(1);
    let link = SessionLink::start(out, tokio_stream::wrappers::ReceiverStream::new(inbound));
    (link, frames, answers)
}

/// A rollback refused because the session ended was not sent, and the
/// transaction dropped with the refusal sends none either. Bug prevented:
/// the drop queued the rollback the caller had just been told was not sent.
#[tokio::test]
async fn a_rollback_refused_on_an_ended_session_is_not_sent() {
    let (link, mut frames, answers) = ending(4);
    let tx = open_on(Arc::clone(&link));
    let (_id, mut waiting) = link.request(1).unwrap();
    drop(answers);
    assert!(waiting.recv().await.is_none(), "the session ended");

    let rolled_back = tx.rollback().await;
    assert!(
        matches!(rolled_back, Err(ClientError::SessionClosed)),
        "{rolled_back:?}"
    );
    let ops = sent(&mut frames);
    assert!(ops.is_empty(), "{ops:?}");
}

/// A commit under an operation is unknown only once it may have been sent:
/// one still waiting for room when the session ends is refused and never
/// sent, one queued before the end is OutcomeUnknown. Neither leaves a
/// rollback behind.
#[tokio::test]
async fn a_commit_is_unknown_only_once_it_was_queued() {
    let operation = op();
    let options = || CommitOptions {
        operation: Some(operation),
        ..Default::default()
    };

    let (link, mut frames, answers) = ending(1);
    let (_id, mut waiting) = link.request(1).unwrap();
    assert!(link.try_send(
        link.fresh_id(),
        client_frame::Op::Cancel(Default::default())
    ));
    let committing = open_on(Arc::clone(&link)).commit(options());
    tokio::pin!(committing);
    tokio::select! {
        biased;
        done = &mut committing => panic!("committed into a full queue: {done:?}"),
        () = std::future::ready(()) => {}
    }
    drop(answers);
    assert!(waiting.recv().await.is_none(), "the session ended");
    let filler = frames.try_recv().unwrap();
    assert!(matches!(filler.op, Some(client_frame::Op::Cancel(_))));
    let refused = committing.await;
    assert!(
        matches!(refused, Err(ClientError::SessionClosed)),
        "{refused:?}"
    );
    let ops = sent(&mut frames);
    assert!(ops.is_empty(), "{ops:?}");

    let (link, mut frames, answers) = ending(4);
    let committing = open_on(Arc::clone(&link)).commit(options());
    tokio::pin!(committing);
    let frame = tokio::select! {
        done = &mut committing => panic!("answered with no server: {done:?}"),
        frame = frames.recv() => frame.expect("the commit left the client"),
    };
    assert!(matches!(frame.op, Some(client_frame::Op::Commit(_))));
    drop(answers);
    match committing.await {
        Err(ClientError::OutcomeUnknown {
            operation: named, ..
        }) => assert_eq!(named, operation),
        other => panic!("a lost answer is an unknown outcome: {other:?}"),
    }
    let ops = sent(&mut frames);
    assert!(ops.is_empty(), "{ops:?}");
}

/// A statement answered whole leaves the transaction open: its commit goes
/// out. So does one refused as busy before it ran.
#[tokio::test]
async fn a_statement_answered_or_refused_before_it_ran_leaves_the_commit_open() {
    use crate::proto::session::{CursorEnd, CursorOpen, ServerFrame, server_frame::Event};

    let (link, mut frames) = SessionLink::detached(16);
    let mut tx = open_on(Arc::clone(&link));
    let answering = Arc::clone(&link);
    let rows = {
        let run = tx.execute("RETURN 1");
        tokio::pin!(run);
        let frame = tokio::select! {
            ran = &mut run => panic!("answered with no server: {ran:?}"),
            frame = frames.recv() => frame.expect("the Execute left the client"),
        };
        for event in [
            Event::CursorOpen(CursorOpen::default()),
            Event::CursorEnd(CursorEnd::default()),
        ] {
            assert!(
                answering
                    .deliver(ServerFrame {
                        request_id: frame.request_id,
                        event: Some(event),
                    })
                    .await
            );
        }
        run.await
    };
    assert!(rows.is_ok(), "{rows:?}");

    let busy = {
        let run = tx.execute("RETURN 2");
        tokio::pin!(run);
        let frame = tokio::select! {
            ran = &mut run => panic!("answered with no server: {ran:?}"),
            frame = frames.recv() => frame.expect("the Execute left the client"),
        };
        let refusal = tonic::Status::with_error_details(
            tonic::Code::Aborted,
            "busy",
            ErrorDetails::with_error_info("TRANSACTION_BUSY", "coordinode.dev", HashMap::new()),
        );
        assert!(
            answering
                .deliver(ServerFrame {
                    request_id: frame.request_id,
                    event: Some(Event::Error(crate::proto::session::SessionError {
                        code: refusal.code() as u32,
                        message: refusal.message().to_owned(),
                        status: Some(
                            <tonic_types::pb::Status as prost::Message>::decode(refusal.details(),)
                                .expect("the refusal's canonical status"),
                        ),
                    })),
                })
                .await
        );
        run.await
    };
    assert_eq!(
        busy.as_ref().err().and_then(ClientError::reason),
        Some(Reason::TransactionBusy),
        "{busy:?}"
    );

    let committing = tokio::spawn(tx.commit(CommitOptions::default()));
    let frame = frames.recv().await.expect("a frame");
    assert!(
        matches!(frame.op, Some(client_frame::Op::Commit(_))),
        "the commit goes out: {frame:?}"
    );
    committing.abort();
}

/// A commit dropped before its answer asks the server to cancel exactly that
/// request, when the outbound queue has room; one answered asks nothing.
/// With the queue full the attempt is not queued: the commit then runs to its
/// end and its outcome is resolved by its operation.
#[tokio::test]
async fn a_commit_dropped_before_its_answer_asks_to_cancel_it() {
    use crate::session::Unanswered;

    let (link, mut frames) = SessionLink::detached(1);
    let commit = || client_frame::Op::Commit(Commit::default());

    let (id, _answers) = link.request(1).unwrap();
    let mut pending = Unanswered::new(&*link, id);
    pending.send(commit()).await.unwrap();
    assert!(matches!(
        frames.try_recv().unwrap().op,
        Some(client_frame::Op::Commit(_))
    ));
    drop(pending);
    // A Cancel was queued, and the answer is no longer routed.
    let frame = frames.try_recv().unwrap();
    assert!(
        matches!(
            frame.op,
            Some(client_frame::Op::Cancel(crate::proto::session::Cancel { target_request_id }))
                if target_request_id == id
        ),
        "{frame:?}"
    );
    assert_ne!(frame.request_id, id, "the Cancel is a request of its own");
    assert_eq!(link.open_routes(), 0);

    let (id, _answers) = link.request(1).unwrap();
    let mut pending = Unanswered::new(&*link, id);
    pending.send(commit()).await.unwrap();
    frames.try_recv().unwrap();
    pending.answered();
    drop(pending);
    assert!(
        frames.try_recv().is_err(),
        "an answered commit asks nothing"
    );

    // A full queue: the attempt is dropped, nothing waits on it.
    let (id, _answers) = link.request(1).unwrap();
    let mut pending = Unanswered::new(&*link, id);
    pending.send(commit()).await.unwrap();
    drop(pending);
    // The commit that filled the queue.
    let queued = frames.try_recv().unwrap();
    assert!(
        matches!(queued.op, Some(client_frame::Op::Commit(_))),
        "{queued:?}"
    );
    assert!(frames.try_recv().is_err(), "the Cancel was not queued");
    assert_eq!(link.open_routes(), 0, "its answer is no longer routed");
}
