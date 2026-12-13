//! Change-stream subscriptions carried by the bidirectional Session.
//!
//! Against a real `coordinode` binary: a subscription opened on the session is
//! delivered in batches within the credit its client grants, a subscription
//! without credit sends nothing and leaves the session's queries alone,
//! acknowledging and cancelling ride the same stream, and the registration
//! outlives the session.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Duration;

use coordinode_integration::harness::CoordinodeProcess;
use coordinode_integration::proto::replication::{
    AcknowledgeSubscriptionRequest, CancelSubscriptionRequest, ConsumerRetention, StrictRetention,
    SubscribeRequest, consumer_retention,
};
use coordinode_integration::proto::session::server_frame::Event;
use coordinode_integration::proto::session::session_service_client::SessionServiceClient;
use coordinode_integration::proto::session::{
    Cancel, ClientFrame, Credit, Execute, ServerFrame, Subscribe, client_frame,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Streaming;
use tonic_types::StatusExt;

/// One open session: frames go out on `tx`, come back on `inbound`.
struct Session {
    tx: mpsc::Sender<ClientFrame>,
    inbound: Streaming<ServerFrame>,
}

impl Session {
    async fn open(proc: &CoordinodeProcess) -> Self {
        let channel = tonic::transport::Endpoint::from_shared(proc.endpoint())
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel::<ClientFrame>(32);
        let inbound = SessionServiceClient::with_interceptor(
            channel,
            coordinode_integration::harness::NameNamespace,
        )
        .session(ReceiverStream::new(rx))
        .await
        .expect("open session")
        .into_inner();
        Self { tx, inbound }
    }

    async fn send(&self, request_id: u64, op: client_frame::Op) {
        self.tx
            .send(ClientFrame {
                request_id,
                op: Some(op),
            })
            .await
            .expect("send frame");
    }

    /// The next frame, or `None` when none arrives within `within`.
    async fn next(&mut self, within: Duration) -> Option<ServerFrame> {
        tokio::time::timeout(within, self.inbound.message())
            .await
            .ok()
            .map(|frame| frame.expect("frame").expect("session open"))
    }

    /// Frames until one for `request_id` arrives; the others are handed to
    /// `other`.
    async fn answer(&mut self, request_id: u64, mut other: impl FnMut(ServerFrame)) -> Event {
        loop {
            let Some(frame) = self.next(Duration::from_secs(10)).await else {
                panic!("no answer to request {request_id} within 10 s");
            };
            if frame.request_id == request_id {
                return frame.event.expect("an event");
            }
            other(frame);
        }
    }

    /// Run `query` to its end, collecting subscription batches that arrive
    /// meanwhile into `batches`.
    async fn run(&mut self, request_id: u64, query: &str, batches: &mut Vec<ServerFrame>) {
        self.send(
            request_id,
            client_frame::Op::Execute(Execute {
                query: query.to_string(),
                parameters: Default::default(),
                ..Default::default()
            }),
        )
        .await;
        loop {
            let frame = self
                .next(Duration::from_secs(10))
                .await
                .expect("the query answers within 10 s");
            if frame.request_id != request_id {
                batches.push(frame);
                continue;
            }
            match frame.event {
                Some(Event::CursorEnd(_)) => return,
                Some(Event::Error(e)) => panic!("{query}: {}", e.message),
                _ => {}
            }
        }
    }
}

fn subscribe(consumer_id: &str, credit: u32) -> client_frame::Op {
    client_frame::Op::Subscribe(Subscribe {
        request: Some(SubscribeRequest {
            cursor: Vec::new(),
            interest: None,
            consumer_id: consumer_id.to_string(),
            incarnation: 0,
            retention: Some(ConsumerRetention {
                policy: Some(consumer_retention::Policy::Strict(StrictRetention {})),
            }),
        }),
        credit,
    })
}

/// Log entries the change batches among `frames` for `request_id` passed:
/// the credit they used.
fn entries_for(frames: &[ServerFrame], request_id: u64) -> u32 {
    frames
        .iter()
        .filter(|f| f.request_id == request_id)
        .map(|f| match &f.event {
            Some(Event::ChangeEvents(batch)) => batch.entries,
            _ => 0,
        })
        .sum()
}

/// Whether the last change-event batch for `request_id` among `frames` said
/// applied entries were still waiting past it.
fn last_more(frames: &[ServerFrame], request_id: u64) -> bool {
    frames
        .iter()
        .rev()
        .filter(|f| f.request_id == request_id)
        .find_map(|f| match &f.event {
            Some(Event::ChangeEvents(batch)) => Some(batch.more),
            _ => None,
        })
        .expect("a batch")
}

/// A subscription reads exactly as many log entries as its client granted,
/// in batches; more credit releases more. A batch cut short by the credit
/// says more is waiting, and the one that reaches everything applied says
/// not. A subscription with no credit left sends nothing and does not hold
/// up the session's queries.
#[tokio::test(flavor = "multi_thread")]
async fn a_subscription_is_sent_what_its_credit_allows() {
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    let mut frames = Vec::new();
    for i in 0..10 {
        s.run(100 + i, &format!("CREATE (:Item {{n: {i}}})"), &mut frames)
            .await;
    }

    s.send(1, subscribe("credited", 3)).await;
    match s.answer(1, |f| frames.push(f)).await {
        Event::Subscribed(sub) => assert_eq!(sub.incarnation, 1),
        other => panic!("expected Subscribed, got {other:?}"),
    }
    // Everything the credit allows arrives; then nothing more.
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        frames.push(frame);
    }
    assert_eq!(entries_for(&frames, 1), 3, "the initial credit");
    assert!(last_more(&frames, 1), "the log holds more than 3 entries");

    // Out of credit: a query on the same session still answers at once.
    s.run(200, "RETURN 1 AS one", &mut frames).await;

    s.send(
        2,
        client_frame::Op::Credit(Credit {
            target_request_id: 1,
            events: 4,
        }),
    )
    .await;
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        frames.push(frame);
    }
    assert_eq!(
        entries_for(&frames, 1),
        7,
        "the initial and the granted credit"
    );

    // Enough credit to drain the log: the last batch reaches the end.
    s.send(
        3,
        client_frame::Op::Credit(Credit {
            target_request_id: 1,
            events: 10_000,
        }),
    )
    .await;
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        frames.push(frame);
    }
    assert!(entries_for(&frames, 1) > 7, "the rest of the log");
    assert!(!last_more(&frames, 1), "drained to what was applied");
    // The session ends before the server: an open stream holds its stop.
    drop(s);
    proc.stop().await;
}

/// Acknowledging and cancelling ride the session: an acknowledgement is
/// answered, and cancelling the registration ends the open subscription with
/// CONSUMER_TERMINATED carried in the canonical status.
#[tokio::test(flavor = "multi_thread")]
async fn acknowledging_and_cancelling_ride_the_session() {
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    let mut frames = Vec::new();
    s.run(100, "CREATE (:Item {n: 1})", &mut frames).await;

    s.send(1, subscribe("acker", 1_000)).await;
    let incarnation = match s.answer(1, |f| frames.push(f)).await {
        Event::Subscribed(sub) => sub.incarnation,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    let cursor = loop {
        let frame = s.next(Duration::from_secs(10)).await.expect("batches");
        if let (1, Some(Event::ChangeEvents(batch))) = (frame.request_id, &frame.event) {
            break batch.batch.as_ref().expect("a batch").cursor.clone();
        }
    };

    s.send(
        2,
        client_frame::Op::Acknowledge(AcknowledgeSubscriptionRequest {
            consumer_id: "acker".to_string(),
            incarnation,
            cursor,
        }),
    )
    .await;
    assert!(matches!(s.answer(2, |_| {}).await, Event::Acknowledged(_)));

    s.send(
        3,
        client_frame::Op::CancelSubscription(CancelSubscriptionRequest {
            consumer_id: "acker".to_string(),
            incarnation,
        }),
    )
    .await;
    // The subscription may end before the cancellation is answered: the two
    // are answers to different requests, in no fixed order, so its frames
    // are kept rather than dropped while waiting.
    let mut subscription = Vec::new();
    assert!(matches!(
        s.answer(3, |f| subscription.push(f)).await,
        Event::SubscriptionCancelled(_)
    ));
    // Events applied before the end (the cancellation is itself a log entry)
    // still arrive first; the subscription then ends.
    let mut subscription = subscription.into_iter();
    let end = loop {
        let frame = match subscription.next() {
            Some(frame) => frame,
            None => match s.next(Duration::from_secs(10)).await {
                Some(frame) => frame,
                None => panic!("the cancelled subscription did not end within 10 s"),
            },
        };
        match (frame.request_id, frame.event) {
            (1, Some(Event::ChangeEvents(_))) => continue,
            (1, Some(other)) => break other,
            other => panic!("unexpected frame {other:?}"),
        }
    };
    match end {
        Event::Error(e) => {
            let status = e.status.expect("the canonical status");
            let status = tonic::Status::with_details(
                tonic::Code::from_i32(status.code),
                status.message.clone(),
                prost::Message::encode_to_vec(&status).into(),
            );
            let info = status.get_details_error_info().expect("ErrorInfo");
            assert_eq!(info.reason, "CONSUMER_TERMINATED");
        }
        other => panic!("expected the subscription to end, got {other:?}"),
    }
    drop(s);
    proc.stop().await;
}

/// An ordinary watch: an interest alone, no consumer, incarnation or
/// retention.
fn ordinary_watch(credit: u32) -> client_frame::Op {
    client_frame::Op::Subscribe(Subscribe {
        request: Some(SubscribeRequest {
            cursor: Vec::new(),
            interest: None,
            consumer_id: String::new(),
            incarnation: 0,
            retention: None,
        }),
        credit,
    })
}

/// The `google.rpc.Status` code and `ErrorInfo` reason of an error event.
fn error_of(event: &Event) -> (i32, String) {
    let Event::Error(e) = event else {
        panic!("expected an error, got {event:?}");
    };
    let status = e.status.as_ref().expect("the canonical status");
    let reason = tonic::Status::with_details(
        tonic::Code::from_i32(status.code),
        status.message.clone(),
        prost::Message::encode_to_vec(status).into(),
    )
    .get_details_error_info()
    .map(|info| info.reason)
    .unwrap_or_default();
    (status.code, reason)
}

/// In one session, an explicit registration whose reader used up its credit
/// is cancelled without more credit or new data: the cancellation is
/// answered, the reader ends with CONSUMER_TERMINATED, credit for it then
/// finds nothing, and an ordinary watch beside it receives the next write.
/// Bug prevented: a reader parked for credit never hearing of its end, so
/// its request held the session until the client granted credit again.
#[tokio::test(flavor = "multi_thread")]
async fn a_registration_out_of_credit_is_cancelled_beside_an_ordinary_watch() {
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    let mut frames = Vec::new();
    for i in 0..3 {
        s.run(100 + i, &format!("CREATE (:Item {{n: {i}}})"), &mut frames)
            .await;
    }

    s.send(1, subscribe("spent", 1)).await;
    let incarnation = match s.answer(1, |f| frames.push(f)).await {
        Event::Subscribed(sub) => sub.incarnation,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    s.send(2, ordinary_watch(1_000)).await;
    assert!(
        matches!(s.answer(2, |f| frames.push(f)).await, Event::Subscribed(_)),
        "the ordinary watch opens"
    );
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        frames.push(frame);
    }
    assert_eq!(entries_for(&frames, 1), 1, "the reader used its credit");
    assert!(last_more(&frames, 1), "more is waiting past its credit");

    s.send(
        3,
        client_frame::Op::CancelSubscription(CancelSubscriptionRequest {
            consumer_id: "spent".to_string(),
            incarnation,
        }),
    )
    .await;
    let mut ended = None;
    let mut cancelled = false;
    while ended.is_none() || !cancelled {
        let frame = s
            .next(Duration::from_secs(10))
            .await
            .expect("the cancellation and the reader's end, without more credit");
        match (frame.request_id, frame.event) {
            (3, Some(event)) => {
                assert!(
                    matches!(event, Event::SubscriptionCancelled(_)),
                    "the cancellation is answered: {event:?}"
                );
                cancelled = true;
            }
            (1, Some(Event::ChangeEvents(_))) => panic!("the spent reader was sent more"),
            (1, Some(event)) => ended = Some(event),
            _ => {}
        }
    }
    let (_, reason) = error_of(&ended.expect("the reader ended"));
    assert_eq!(reason, "CONSUMER_TERMINATED");

    s.send(
        4,
        client_frame::Op::Credit(Credit {
            target_request_id: 1,
            events: 10,
        }),
    )
    .await;
    let (code, _) = error_of(&s.answer(4, |_| {}).await);
    assert_eq!(
        code,
        tonic::Code::NotFound as i32,
        "credit for an ended reader"
    );

    // The ordinary watch receives the next write.
    let mut after = Vec::new();
    s.run(200, "CREATE (:Item {n: 99})", &mut after).await;
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        after.push(frame);
    }
    assert!(
        after.iter().any(|f| f.request_id == 2 && puts_an_item(f)),
        "the ordinary watch receives the next write"
    );
    drop(s);
    proc.stop().await;
}

/// In one long-lived session, opens refused under distinct request IDs
/// leave nothing behind: once each refusal is seen, credit for its ID gets
/// the same NOT_FOUND as credit for an ID never used, and a valid watch on
/// the same session goes on receiving writes. Bug prevented: a refused open
/// keeping a per-request entry the client would have to cancel, so a long
/// session accumulated them.
#[tokio::test(flavor = "multi_thread")]
async fn refused_opens_leave_nothing_on_a_long_session() {
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    s.send(1, ordinary_watch(1_000)).await;
    assert!(
        matches!(s.answer(1, |_| {}).await, Event::Subscribed(_)),
        "the valid watch opens"
    );
    let (unknown, _) = {
        s.send(
            2,
            client_frame::Op::Credit(Credit {
                target_request_id: 999,
                events: 1,
            }),
        )
        .await;
        error_of(&s.answer(2, |_| {}).await)
    };
    assert_eq!(unknown, tonic::Code::NotFound as i32);

    for request_id in 10..20 {
        // A cursor no history wrote: refused before anything opens.
        s.send(
            request_id,
            client_frame::Op::Subscribe(Subscribe {
                request: Some(SubscribeRequest {
                    cursor: vec![0xff; 16],
                    interest: None,
                    consumer_id: String::new(),
                    incarnation: 0,
                    retention: None,
                }),
                credit: 10,
            }),
        )
        .await;
        let (code, _) = error_of(&s.answer(request_id, |_| {}).await);
        assert_ne!(code, 0, "the open is refused");
        s.send(
            100 + request_id,
            client_frame::Op::Credit(Credit {
                target_request_id: request_id,
                events: 1,
            }),
        )
        .await;
        let (code, _) = error_of(&s.answer(100 + request_id, |_| {}).await);
        assert_eq!(
            code, unknown,
            "credit for a refused open is credit for nothing"
        );
    }

    let mut after = Vec::new();
    s.run(300, "CREATE (:Item {n: 7})", &mut after).await;
    while let Some(frame) = s.next(Duration::from_millis(500)).await {
        after.push(frame);
    }
    assert!(
        after.iter().any(|f| f.request_id == 1 && puts_an_item(f)),
        "the valid watch goes on receiving writes"
    );
    drop(s);
    proc.stop().await;
}

/// The driver's subscription drains a backlog larger than its window by
/// granting credit as batches are taken, each node written arriving as a
/// node put, and a subscription resumed after an acknowledgement starts
/// right past it.
#[tokio::test(flavor = "multi_thread")]
async fn the_driver_drains_and_resumes_after_its_acknowledgement() {
    use coordinode_client::{
        ChangeAction, ChangeTarget, ChangeUnit, CoordinodeClient, Retention, SubscribeOptions,
    };

    let proc = CoordinodeProcess::start().await;
    let mut client = CoordinodeClient::builder(proc.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .build()
        .await
        .expect("connect");
    for i in 0..20 {
        client
            .execute_cypher(format!("CREATE (:Item {{n: {i}}})"))
            .await
            .expect("write");
    }
    let node_puts = |units: &[ChangeUnit]| {
        units
            .iter()
            .flat_map(|u| &u.events)
            .filter(|e| {
                e.action == ChangeAction::Put && matches!(e.target, Some(ChangeTarget::Node { .. }))
            })
            .count()
    };

    let mut sub = client
        .subscribe(SubscribeOptions::register("driver", Retention::Strict).window(4))
        .await
        .expect("subscribe");
    let incarnation = sub.incarnation().expect("a named registration");
    let mut seen = Vec::new();
    let mut cursor = None;
    while node_puts(&seen) < 20 {
        let batch = tokio::time::timeout(Duration::from_secs(10), sub.next())
            .await
            .expect("the backlog drains")
            .expect("a batch")
            .expect("session open");
        seen.extend(batch.units);
        cursor = Some(batch.cursor);
    }
    let cursor = cursor.expect("a cursor");
    sub.acknowledge(&cursor).await.expect("acknowledge");
    drop(sub);

    client
        .execute_cypher("CREATE (:Item {n: 20})")
        .await
        .expect("write after");
    let mut resumed = client
        .subscribe(SubscribeOptions::resume("driver", incarnation))
        .await
        .expect("resume");
    let batch = tokio::time::timeout(Duration::from_secs(10), resumed.next())
        .await
        .expect("the new write arrives")
        .expect("a batch")
        .expect("session open");
    assert!(
        batch
            .units
            .iter()
            .all(|u| u.log_index > seen.last().expect("seen").log_index),
        "resumed past the acknowledged cursor"
    );
    resumed.cancel_registration().await.expect("cancel");
    drop(client);
    proc.stop().await;
}

/// Cancelling a subscription's request ends only its delivery: the
/// registration stays, and a later session resumes its incarnation.
#[tokio::test(flavor = "multi_thread")]
async fn the_registration_outlives_the_subscription() {
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    s.send(1, subscribe("survivor", 0)).await;
    let incarnation = match s.answer(1, |_| {}).await {
        Event::Subscribed(sub) => sub.incarnation,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    s.send(
        2,
        client_frame::Op::Cancel(Cancel {
            target_request_id: 1,
        }),
    )
    .await;
    drop(s);

    let mut again = Session::open(&proc).await;
    let mut resume = subscribe("survivor", 1);
    if let client_frame::Op::Subscribe(sub) = &mut resume
        && let Some(request) = sub.request.as_mut()
    {
        request.incarnation = incarnation;
    }
    again.send(1, resume).await;
    match again.answer(1, |_| {}).await {
        Event::Subscribed(sub) => assert_eq!(sub.incarnation, incarnation),
        other => panic!("expected the incarnation resumed, got {other:?}"),
    }
    drop(again);
    proc.stop().await;
}

/// The code of the session error a frame carries.
fn error_code(event: &Event) -> Option<u32> {
    match event {
        Event::Error(error) => Some(error.code),
        _ => None,
    }
}

/// A subscription that ends on the server is let go there with no Cancel
/// from the client: one refused at its open (a cursor of another history,
/// no credit) and one a terminal error ends (its registration cancelled).
/// A Credit naming either is answered NOT_FOUND, as for a request that never
/// opened one, for several request ids in turn; a live watch on the same
/// session keeps reading.
#[tokio::test(flavor = "multi_thread")]
async fn an_ended_subscription_is_released_without_a_cancel() {
    const NOT_FOUND: u32 = tonic::Code::NotFound as u32;
    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    let mut frames = Vec::new();
    s.run(100, "CREATE (:Item {n: 1})", &mut frames).await;

    let watch = |cursor: Vec<u8>, credit: u32| {
        client_frame::Op::Subscribe(Subscribe {
            request: Some(SubscribeRequest {
                cursor,
                interest: None,
                consumer_id: String::new(),
                incarnation: 0,
                retention: None,
            }),
            credit,
        })
    };
    let credit = |target_request_id: u64| {
        client_frame::Op::Credit(Credit {
            target_request_id,
            events: 10,
        })
    };

    // A live watch, with no credit yet.
    s.send(1, watch(Vec::new(), 0)).await;
    let start = match s.answer(1, |f| frames.push(f)).await {
        Event::Subscribed(sub) => sub.cursor,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    // A cursor of another deployment: its history byte range differs.
    let mut foreign = start.clone();
    foreign[2] ^= 0xFF;

    for (id, grant) in [(10, 50), (11, 51), (12, 52)] {
        s.send(id, watch(foreign.clone(), 0)).await;
        let refused = s.answer(id, |f| frames.push(f)).await;
        assert_eq!(
            error_code(&refused),
            Some(tonic::Code::InvalidArgument as u32),
            "{refused:?}"
        );
        s.send(grant, credit(id)).await;
        let answer = s.answer(grant, |f| frames.push(f)).await;
        assert_eq!(
            error_code(&answer),
            Some(NOT_FOUND),
            "request {id} was refused and is not open: {answer:?}"
        );
    }

    // A terminal error ends a registered subscription while it waits for
    // credit: one granted none, and one whose single entry of credit its
    // first batch used. Cancelling each registration ends its delivery with
    // CONSUMER_TERMINATED, with no further credit, write or Cancel.
    s.send(20, subscribe("unread", 0)).await;
    let unread = match s.answer(20, |f| frames.push(f)).await {
        Event::Subscribed(sub) => sub.incarnation,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    s.send(23, subscribe("spent", 1)).await;
    let spent = match s.answer(23, |f| frames.push(f)).await {
        Event::Subscribed(sub) => sub.incarnation,
        other => panic!("expected Subscribed, got {other:?}"),
    };
    let used = loop {
        let frame = s.next(Duration::from_secs(10)).await.expect("frames");
        if frame.request_id == 23
            && let Some(Event::ChangeEvents(batch)) = frame.event
        {
            break batch.entries;
        }
    };
    assert_eq!(used, 1, "the batch used all the credit granted");
    let cancel = |consumer_id: &str, incarnation| {
        client_frame::Op::CancelSubscription(CancelSubscriptionRequest {
            consumer_id: consumer_id.to_string(),
            incarnation,
        })
    };
    s.send(21, cancel("unread", unread)).await;
    s.send(24, cancel("spent", spent)).await;
    // The four answers, in whatever order they come.
    let mut cancelled = std::collections::BTreeSet::new();
    let mut ended = std::collections::BTreeMap::new();
    while cancelled.len() < 2 || ended.len() < 2 {
        let frame = s
            .next(Duration::from_secs(10))
            .await
            .unwrap_or_else(|| panic!("cancelled {cancelled:?}, ended {:?}", ended.keys()));
        match (frame.request_id, frame.event) {
            (21 | 24, Some(Event::SubscriptionCancelled(_))) => {
                cancelled.insert(frame.request_id);
            }
            (20 | 23, Some(Event::Error(error))) => {
                ended.insert(frame.request_id, error);
            }
            (21 | 24, other) => panic!("cancel {}: {other:?}", frame.request_id),
            (20 | 23, Some(Event::ChangeEvents(batch))) => {
                panic!("a batch past the credit: {batch:?}")
            }
            _ => {}
        }
    }
    for (id, error) in ended {
        let status = error.status.expect("the canonical status");
        let status = tonic::Status::with_details(
            tonic::Code::from_i32(status.code),
            status.message.clone(),
            prost::Message::encode_to_vec(&status).into(),
        );
        let info = status.get_details_error_info().expect("ErrorInfo");
        assert_eq!(info.reason, "CONSUMER_TERMINATED", "{id}: {status:?}");
    }
    for (id, grant) in [(20, 22), (23, 25)] {
        s.send(grant, credit(id)).await;
        let answer = s.answer(grant, |f| frames.push(f)).await;
        assert_eq!(
            error_code(&answer),
            Some(NOT_FOUND),
            "the ended subscription {id} is not open: {answer:?}"
        );
    }

    // The live watch still reads: credit, then the node written after it
    // opened, the only one, arrives on it. Its batches may come while the
    // write is answered, so the frames kept meanwhile count too.
    s.send(30, credit(1)).await;
    let mut seen = Vec::new();
    s.run(101, "CREATE (:Item {n: 2})", &mut seen).await;
    let mut live = false;
    let mut pending = seen.into_iter();
    while !live {
        let frame = match pending.next() {
            Some(frame) => frame,
            None => s
                .next(Duration::from_secs(10))
                .await
                .expect("the watch reads the new node"),
        };
        assert!(
            !(frame.request_id == 30 && matches!(frame.event, Some(Event::Error(_)))),
            "the live watch's credit was refused: {frame:?}"
        );
        live = frame.request_id == 1 && puts_an_item(&frame);
    }
    drop(s);
    proc.stop().await;
}

/// `SHOW CHANGE STREAMS` on `proc`: each row by column name.
async fn change_streams(
    proc: &CoordinodeProcess,
) -> Vec<std::collections::HashMap<String, coordinode_integration::proto::common::PropertyValue>> {
    use coordinode_integration::proto::query::ExecuteCypherRequest;
    let resp = proc
        .cypher_client()
        .await
        .execute_cypher(ExecuteCypherRequest {
            query: "SHOW CHANGE STREAMS".to_string(),
            ..Default::default()
        })
        .await
        .expect("SHOW CHANGE STREAMS")
        .into_inner();
    let columns = resp.columns;
    resp.rows
        .into_iter()
        .map(|row| columns.iter().cloned().zip(row.values).collect())
        .collect()
}

/// Two readers of one store are independent: a session watch whose one
/// entry of credit its first batch used stops there, while a server-stream
/// watch reads every write, and writes go on committing. `SHOW CHANGE
/// STREAMS` lists both where they serve, the session one waiting for credit
/// with none left and entries applied past what it was given; once the
/// server stream's client leaves, its row is gone and the other stays.
#[tokio::test(flavor = "multi_thread")]
async fn show_change_streams_lists_both_transports_and_each_reader_alone() {
    use coordinode_integration::proto::common::property_value::Value as Pv;
    use coordinode_integration::proto::replication::{ChangeInterest, NameList};

    let proc = CoordinodeProcess::start().await;
    let mut s = Session::open(&proc).await;
    let mut frames = Vec::new();
    s.run(100, "CREATE (:Item {n: 0})", &mut frames).await;
    let interest = || {
        Some(ChangeInterest {
            labels: Some(NameList {
                names: vec!["Item".into()],
            }),
            edge_types: None,
            blobs: false,
        })
    };
    let watch = |credit: u32| {
        client_frame::Op::Subscribe(Subscribe {
            request: Some(SubscribeRequest {
                cursor: Vec::new(),
                interest: interest(),
                consumer_id: String::new(),
                incarnation: 0,
                retention: None,
            }),
            credit,
        })
    };

    // A slow session reader: one entry of credit.
    s.send(1, watch(1)).await;
    match s.answer(1, |f| frames.push(f)).await {
        Event::Subscribed(_) => {}
        other => panic!("expected Subscribed, got {other:?}"),
    }
    // A server-stream reader of the same interest.
    let mut streamed = proc
        .change_stream_client()
        .await
        .subscribe(SubscribeRequest {
            cursor: Vec::new(),
            interest: interest(),
            consumer_id: String::new(),
            incarnation: 0,
            retention: None,
        })
        .await
        .expect("a server-stream watch")
        .into_inner();
    streamed.message().await.expect("the start").expect("open");

    // Writes commit while the session reader holds no credit.
    for n in 1..=3 {
        s.run(100 + n, &format!("CREATE (:Item {{n: {n}}})"), &mut frames)
            .await;
    }
    let mut puts = 0;
    while puts < 3 {
        let batch = tokio::time::timeout(Duration::from_secs(10), streamed.message())
            .await
            .expect("the server stream reads on")
            .expect("reads")
            .expect("open");
        puts += batch.units.iter().map(|u| u.events.len()).sum::<usize>();
    }

    let int = |row: &std::collections::HashMap<
        _,
        coordinode_integration::proto::common::PropertyValue,
    >,
               col: &str| match row.get(col).and_then(|v| v.value.clone()) {
        Some(Pv::IntValue(n)) => Some(n),
        _ => None,
    };
    let text = |row: &std::collections::HashMap<
        String,
        coordinode_integration::proto::common::PropertyValue,
    >,
                col: &str| match row.get(col).and_then(|v| v.value.clone()) {
        Some(Pv::StringValue(s)) => Some(s),
        _ => None,
    };
    // Both listed once the slow one waits and the fast one is delivered.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let rows = loop {
        let rows = change_streams(&proc).await;
        let settled = rows.len() == 2
            && rows.iter().any(|r| {
                text(r, "transport").as_deref() == Some("session")
                    && text(r, "waiting").as_deref() == Some("credit")
            })
            && rows.iter().any(|r| {
                text(r, "transport").as_deref() == Some("stream") && int(r, "lag") == Some(0)
            });
        if settled || std::time::Instant::now() > deadline {
            break rows;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(rows.len(), 2, "{rows:?}");
    let session = rows
        .iter()
        .find(|r| text(r, "transport").as_deref() == Some("session"))
        .expect("the session reader");
    assert_eq!(
        text(session, "waiting").as_deref(),
        Some("credit"),
        "{session:?}"
    );
    assert_eq!(int(session, "credit"), Some(0), "{session:?}");
    assert!(
        int(session, "lag").is_some_and(|lag| lag > 0),
        "{session:?}"
    );
    assert!(
        text(session, "peer").is_some_and(|p| !p.is_empty()),
        "{session:?}"
    );
    assert_eq!(text(session, "namespace").as_deref(), Some("default"));
    let stream = rows
        .iter()
        .find(|r| text(r, "transport").as_deref() == Some("stream"))
        .expect("the server-stream reader");
    assert_eq!(int(stream, "lag"), Some(0), "{stream:?}");
    assert_eq!(int(stream, "credit"), None, "a server stream has no credit");

    // The server stream's client leaves: its row goes, the other stays.
    drop(streamed);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let rows = loop {
        let rows = change_streams(&proc).await;
        if rows.len() == 1 || std::time::Instant::now() > deadline {
            break rows;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(text(&rows[0], "transport").as_deref(), Some("session"));
    drop(s);
    proc.stop().await;
}

/// Whether `frame` is a batch carrying a node put of an `Item`.
fn puts_an_item(frame: &ServerFrame) -> bool {
    use coordinode_integration::proto::replication::{ChangeAction, logical_change};
    let Some(Event::ChangeEvents(batch)) = &frame.event else {
        return false;
    };
    batch
        .batch
        .iter()
        .flat_map(|b| &b.units)
        .flat_map(|u| &u.events)
        .any(|e| {
            e.action == ChangeAction::Put as i32
                && matches!(e.target, Some(logical_change::Target::Node(_)))
                && e.labels_after.iter().any(|l| l.name == "Item")
        })
}
