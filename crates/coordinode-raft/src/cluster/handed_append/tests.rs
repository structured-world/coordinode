use std::sync::{Arc, Weak};

use tokio::sync::{mpsc, oneshot};

use super::*;

/// What a request holds, watched from outside.
fn kept() -> (Arc<()>, Weak<()>) {
    let kept = Arc::new(());
    let watched = Arc::downgrade(&kept);
    (kept, watched)
}

/// Wait until nothing holds what `watched` watches.
async fn let_go(watched: &Weak<()>) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while watched.strong_count() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("never let go");
}

/// Let every task that can run do so: the runtime has one thread.
async fn settle() {
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
}

/// An append whose answer the test gives; it ends when the sender is gone.
fn append() -> (oneshot::Sender<u32>, oneshot::Receiver<u32>) {
    oneshot::channel()
}

type Requests = mpsc::UnboundedSender<(oneshot::Receiver<u32>, Option<Arc<()>>)>;

/// A stream of requests the test sends, whose first answer above 100, or
/// lost, is its last.
fn stream() -> (
    Requests,
    impl Stream<Item = Result<u32, oneshot::error::RecvError>> + Unpin,
) {
    let (requests, mut input) = mpsc::unbounded_channel();
    let answers = AnswersInOrder::new(
        futures_util::stream::poll_fn(move |cx| input.poll_recv(cx)),
        |answer: &Result<u32, _>| answer.as_ref().map_or(true, |answer| *answer > 100),
        |_: &Arc<()>| false,
    );
    (requests, answers)
}

/// An answered append lets go of what it held with the answer.
#[tokio::test]
async fn an_answered_append_holds_nothing_more() {
    let (held, watched) = kept();
    assert_eq!(answered(async { 7 }, held).await, 7);
    assert_eq!(watched.strong_count(), 0);
}

/// An append whose call is gone holds on until its answer, or until the
/// consensus stopped without one.
/// Bug prevented: the room went with the call while the consensus still had
/// the entries to write.
#[tokio::test]
async fn an_append_left_by_its_call_holds_until_it_is_answered() {
    for gives_answer in [true, false] {
        let (held, watched) = kept();
        let (answer, waits) = append();
        let mut call = Box::pin(answered(waits, held));
        assert!(futures_util::poll!(&mut call).is_pending());
        drop(call);
        settle().await;
        assert_eq!(watched.strong_count(), 1, "held while unanswered");
        if gives_answer {
            answer.send(1).expect("still awaited");
        } else {
            drop(answer);
        }
        let_go(&watched).await;
    }
}

/// Requests go over without waiting for one another, their answers come out
/// in their order, and each lets go at its own answer.
#[tokio::test]
async fn answers_keep_the_order_of_the_requests() {
    let (requests, mut answers) = stream();
    let (first, first_waits) = append();
    let (second, second_waits) = append();
    let (first_held, first_watched) = kept();
    let (second_held, second_watched) = kept();
    requests.send((first_waits, Some(first_held))).unwrap();
    requests.send((second_waits, Some(second_held))).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());

    second.send(2).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    assert_eq!(second_watched.strong_count(), 0, "answered");
    assert_eq!(first_watched.strong_count(), 1, "not answered");
    first.send(1).unwrap();
    assert_eq!(answers.next().await, Some(Ok(1)));
    assert_eq!(answers.next().await, Some(Ok(2)));
    assert_eq!(first_watched.strong_count(), 0);

    drop(requests);
    assert_eq!(answers.next().await, None, "the requests ended");
}

/// A stream takes no more than its bound of unanswered requests, and takes
/// the next once one is answered.
#[tokio::test]
async fn a_stream_bounds_what_is_unanswered() {
    let (requests, mut answers) = stream();
    let mut waiting = VecDeque::new();
    let mut held = VecDeque::new();
    for _ in 0..=MOST_UNANSWERED {
        let (answer, waits) = append();
        let (keep, watched) = kept();
        requests.send((waits, Some(keep))).unwrap();
        waiting.push_back(answer);
        held.push_back(watched);
    }
    assert!(futures_util::poll!(answers.next()).is_pending());
    // Not taken, so not handed over: its answer would let go of what it
    // holds if it were.
    waiting.pop_back().unwrap().send(9).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    assert_eq!(held.back().unwrap().strong_count(), 1, "past the bound");

    waiting.pop_front().unwrap().send(1).unwrap();
    assert_eq!(answers.next().await, Some(Ok(1)));
    assert!(futures_util::poll!(answers.next()).is_pending());
    assert_eq!(held.back().unwrap().strong_count(), 0, "taken by now");
}

/// The requests of a stream whose reader stops lets go at their answers all
/// the same, no more than the bound are taken meanwhile, and the answers come
/// out in their order once it reads again.
/// Bug prevented: what others wait for was let go only when the peer that
/// sent the requests came for its next answer.
#[tokio::test]
async fn requests_others_wait_for_let_go_while_nobody_reads() {
    let (requests, mut input) = mpsc::unbounded_channel();
    let mut answers = Answers::new(
        futures_util::stream::poll_fn(move |cx| input.poll_recv(cx)),
        |answer: &Result<u32, oneshot::error::RecvError>| answer.is_err(),
        |_: &Arc<()>| true,
    );
    let mut waiting = VecDeque::new();
    let mut held = VecDeque::new();
    for _ in 0..MOST_UNANSWERED + 2 {
        let (answer, waits) = append();
        let (keep, watched) = kept();
        requests.send((waits, Some(keep))).unwrap();
        waiting.push_back(answer);
        held.push_back(watched);
    }
    assert!(futures_util::poll!(answers.next()).is_pending());
    settle().await;

    // Nobody reads from here on. The later ones are answered first.
    let past_the_bound = waiting.split_off(MOST_UNANSWERED);
    for (request, answer) in waiting.into_iter().enumerate().rev() {
        assert_eq!(held[request].strong_count(), 1, "not answered");
        answer.send(u32::try_from(request).unwrap()).unwrap();
        let_go(&held[request]).await;
    }
    // Every answer waits for the reader, so no further request is taken.
    settle().await;
    let mut past_the_bound = past_the_bound.into_iter();
    let (next, last) = (past_the_bound.next(), past_the_bound.next());
    last.unwrap().send(65).unwrap();
    settle().await;
    assert_eq!(held.back().unwrap().strong_count(), 1, "past the bound");

    for request in 0..u32::try_from(MOST_UNANSWERED).unwrap() {
        assert_eq!(answers.next().await, Some(Ok(request)));
    }
    next.unwrap().send(64).unwrap();
    assert_eq!(answers.next().await, Some(Ok(64)));
    assert_eq!(answers.next().await, Some(Ok(65)));
    drop(requests);
    assert_eq!(answers.next().await, None, "the requests ended");
}

/// A stream given to its task ends with its reader: no request is taken any
/// more, and the unanswered ones hold on until their answers.
#[tokio::test]
async fn a_stream_given_to_a_task_ends_with_its_reader() {
    let (requests, mut input) = mpsc::unbounded_channel();
    let mut answers = Answers::new(
        futures_util::stream::poll_fn(move |cx| input.poll_recv(cx)),
        |answer: &Result<u32, oneshot::error::RecvError>| answer.is_err(),
        |_: &Arc<()>| true,
    );
    let (answer, waits) = append();
    let (held, watched) = kept();
    requests.send((waits, Some(held))).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    settle().await;
    // Here before the reader leaves; the task sees both at once.
    let (late, late_waits) = append();
    let (late_held, late_watched) = kept();
    requests.send((late_waits, Some(late_held))).unwrap();
    drop(answers);
    settle().await;
    assert!(requests.is_closed(), "no request is taken any more");
    assert!(late.is_closed(), "not taken from a reader that is gone");
    assert_eq!(late_watched.strong_count(), 0);
    assert_eq!(watched.strong_count(), 1, "not answered");
    answer.send(1).unwrap();
    let_go(&watched).await;
}

/// The answer that ends a stream says nothing of the requests after it: each
/// holds on until its own answer, also once the stream is gone. A request
/// not handed over by then never is.
/// Bug prevented: the end of the answers gave away the room of requests the
/// consensus still had to write.
#[tokio::test]
async fn requests_after_the_last_answer_hold_until_their_own() {
    let (requests, mut answers) = stream();
    let (first, first_waits) = append();
    let (second, second_waits) = append();
    let (third, third_waits) = append();
    let (second_held, second_watched) = kept();
    let (third_held, third_watched) = kept();
    requests.send((first_waits, None)).unwrap();
    requests.send((second_waits, Some(second_held))).unwrap();
    requests.send((third_waits, Some(third_held))).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());

    first.send(101).unwrap();
    assert_eq!(answers.next().await, Some(Ok(101)));
    assert!(requests.is_closed(), "no request is taken any more");
    assert_eq!(answers.next().await, None);
    drop(answers);
    settle().await;
    assert_eq!(second_watched.strong_count(), 1, "not answered");
    second.send(2).unwrap();
    let_go(&second_watched).await;
    assert_eq!(third_watched.strong_count(), 1, "not answered");
    // The consensus stopped.
    drop(third);
    let_go(&third_watched).await;
}

/// A stream dropped with requests unanswered leaves them as a call does; one
/// whose unanswered requests hold nothing leaves nothing behind.
#[tokio::test]
async fn a_stream_left_by_its_call_holds_each_request_until_its_answer() {
    let (requests, mut answers) = stream();
    let (answer, waits) = append();
    let (held, watched) = kept();
    requests.send((waits, Some(held))).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    drop(answers);
    settle().await;
    assert_eq!(watched.strong_count(), 1, "not answered");
    answer.send(1).unwrap();
    let_go(&watched).await;

    let (requests, mut answers) = stream();
    let (heartbeat, waits) = append();
    requests.send((waits, None)).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    drop(answers);
    assert!(heartbeat.is_closed(), "nothing waits for it");
}

/// Requests left unanswered are answered in any order, and each lets go at
/// its own answer; one that holds nothing is waited for by nobody.
/// Bug prevented: a refused request kept its room until the ones before it
/// were answered.
#[tokio::test]
async fn requests_left_by_their_stream_let_go_in_the_order_of_their_answers() {
    let (requests, mut answers) = stream();
    let (first, first_waits) = append();
    let (second, second_waits) = append();
    let (heartbeat, heartbeat_waits) = append();
    let (first_held, first_watched) = kept();
    let (second_held, second_watched) = kept();
    requests.send((first_waits, Some(first_held))).unwrap();
    requests.send((second_waits, Some(second_held))).unwrap();
    requests.send((heartbeat_waits, None)).unwrap();
    assert!(futures_util::poll!(answers.next()).is_pending());
    drop(answers);

    second.send(2).unwrap();
    let_go(&second_watched).await;
    assert_eq!(first_watched.strong_count(), 1, "not answered");
    assert!(heartbeat.is_closed(), "nothing waits for it");
    first.send(1).unwrap();
    let_go(&first_watched).await;
}
