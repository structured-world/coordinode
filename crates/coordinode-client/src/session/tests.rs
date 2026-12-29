use std::time::Duration;

use super::*;

type Answers = mpsc::Sender<Result<ServerFrame, tonic::Status>>;

/// A session whose transport is the test: what it sends arrives on the
/// receiver, `outbound` frames at most waiting there, and what is sent on
/// the sender answers it. Dropping the sender ends the session while its
/// outbound side is still held, as a transport that has not let go of the
/// request body yet does.
fn session(outbound: usize) -> (Arc<SessionLink>, mpsc::Receiver<ClientFrame>, Answers) {
    let (out, frames) = mpsc::channel(outbound);
    let (answers, inbound) = mpsc::channel(4);
    let link = SessionLink::start(out, ReceiverStream::new(inbound));
    (link, frames, answers)
}

fn cancel() -> client_frame::Op {
    client_frame::Op::Cancel(crate::proto::session::Cancel::default())
}

/// What `waits` comes to: nothing of an ended session may wait.
async fn at_once<T>(waits: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), waits)
        .await
        .expect("it waits on a session that ended")
}

/// End the session, and return once its reader has let its requests go.
async fn end(link: &SessionLink, answers: Answers) {
    let (_id, mut waiting) = link.request(1).unwrap();
    drop(answers);
    assert!(at_once(waiting.recv()).await.is_none());
}

/// A call made after the session's answers ended, while the transport still
/// holds its outbound side, is refused. Bug prevented: the call registered
/// itself where nothing ends it anymore, was queued to nobody, and waited
/// forever.
#[tokio::test]
async fn a_call_after_the_answers_ended_is_refused() {
    let (link, mut frames, answers) = session(4);
    end(&link, answers).await;

    let answered = at_once(link.call(cancel())).await;
    assert!(
        matches!(answered, Err(ClientError::SessionClosed)),
        "{answered:?}"
    );
    assert!(link.is_closed(), "the client opens another session");
    assert_eq!(link.open_routes(), 0);
    let queued = frames.try_recv();
    assert!(
        queued.is_err(),
        "nothing goes to an ended session: {queued:?}"
    );
}

/// A frame nobody waits an answer for is refused on an ended session too:
/// success says it was sent.
#[tokio::test]
async fn a_frame_after_the_answers_ended_is_refused() {
    let (link, _frames, answers) = session(4);
    end(&link, answers).await;

    let sent = link.send(link.fresh_id(), cancel()).await;
    assert!(matches!(sent, Err(ClientError::SessionClosed)), "{sent:?}");
}

/// A call waiting for its answer when the session ends, by the server
/// closing it or by a transport failure, ends with it.
#[tokio::test]
async fn a_call_waiting_when_the_session_ends_ends_with_it() {
    for failure in [None, Some(tonic::Status::unavailable("connection lost"))] {
        let (link, mut frames, answers) = session(4);
        let calling = tokio::spawn({
            let link = Arc::clone(&link);
            async move { link.call(cancel()).await }
        });
        at_once(frames.recv()).await.expect("the call was sent");
        if let Some(failure) = failure {
            answers.send(Err(failure)).await.unwrap();
        } else {
            drop(answers);
        }
        let answered = at_once(calling).await.unwrap();
        assert!(
            matches!(answered, Err(ClientError::SessionClosed)),
            "{answered:?}"
        );
    }
}

/// A frame waiting for room in the outbound queue when the session ends is
/// refused, not queued: nobody empties the queue of an ended session.
#[tokio::test]
async fn a_frame_waiting_for_room_when_the_session_ends_is_refused() {
    let (link, mut frames, answers) = session(1);
    link.send(1, cancel()).await.unwrap();
    let sending = link.send(2, cancel());
    tokio::pin!(sending);
    tokio::select! {
        biased;
        sent = &mut sending => panic!("sent into a full queue: {sent:?}"),
        () = std::future::ready(()) => {}
    }
    drop(answers);
    let sent = at_once(sending).await;
    assert!(matches!(sent, Err(ClientError::SessionClosed)), "{sent:?}");
    assert_eq!(frames.try_recv().unwrap().request_id, 1);
    assert!(frames.try_recv().is_err(), "the refused frame was queued");
}

/// Neither way of queueing a frame reaches the queue of an ended session,
/// also when the end comes together with room for a frame that waited.
#[tokio::test]
async fn room_that_comes_with_the_end_takes_no_frame() {
    let (link, mut frames, answers) = session(1);
    let (_id, mut waiting) = link.request(1).unwrap();
    link.send(100, cancel()).await.unwrap();
    let sending = link.send(101, cancel());
    tokio::pin!(sending);
    tokio::select! {
        biased;
        sent = &mut sending => panic!("sent into a full queue: {sent:?}"),
        () = std::future::ready(()) => {}
    }
    drop(answers);
    assert!(at_once(waiting.recv()).await.is_none());
    assert_eq!(frames.try_recv().unwrap().request_id, 100);

    let sent = at_once(sending).await;
    assert!(matches!(sent, Err(ClientError::SessionClosed)), "{sent:?}");
    assert!(!link.try_send(102, cancel()), "queued after the end");
    let queued = frames.try_recv();
    assert!(queued.is_err(), "{queued:?}");
}

/// A call dropped before its answer leaves no route behind on a session that
/// stays open, and cancels nothing: what it sent runs to its end.
#[tokio::test]
async fn a_call_dropped_before_its_answer_leaves_no_route() {
    let (link, mut frames, _answers) = session(4);
    {
        let calling = link.call(client_frame::Op::Acknowledge(Default::default()));
        tokio::pin!(calling);
        tokio::select! {
            answered = &mut calling => panic!("answered with no server: {answered:?}"),
            frame = frames.recv() => {
                frame.expect("the call was sent");
            }
        }
        assert_eq!(link.open_routes(), 1);
    }
    assert_eq!(link.open_routes(), 0);
    let queued = frames.try_recv();
    assert!(queued.is_err(), "{queued:?}");
    assert!(!link.is_closed());
}

/// A session whose runtime is gone has ended too: a caller on another
/// runtime is refused, not left waiting for a reader that no longer runs.
#[test]
fn a_session_ends_with_the_runtime_that_read_it() {
    let reading = tokio::runtime::Runtime::new().unwrap();
    let (link, _frames, _answers) = reading.block_on(async { session(4) });
    drop(reading);

    let calling = tokio::runtime::Runtime::new().unwrap();
    let answered = calling.block_on(async { at_once(link.call(cancel())).await });
    assert!(
        matches!(answered, Err(ClientError::SessionClosed)),
        "{answered:?}"
    );
}

/// An open session answers each request its own frames, and a full queue
/// holds a sender only until there is room.
#[tokio::test]
async fn an_open_session_answers_its_requests() {
    let (link, mut frames, answers) = session(1);
    link.send(100, cancel()).await.unwrap();
    let calling = tokio::spawn({
        let link = Arc::clone(&link);
        async move { link.call(cancel()).await }
    });
    assert_eq!(at_once(frames.recv()).await.unwrap().request_id, 100);
    let asked = at_once(frames.recv()).await.expect("the call was sent");
    // An answer of no open request goes nowhere.
    for request_id in [asked.request_id + 1, asked.request_id] {
        answers
            .send(Ok(ServerFrame {
                request_id,
                ..Default::default()
            }))
            .await
            .unwrap();
    }
    let answer = at_once(calling).await.unwrap().unwrap();
    assert_eq!(answer.request_id, asked.request_id);
    assert!(!link.is_closed());
}
