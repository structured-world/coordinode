use super::*;
use crate::proto::session::{Cancel, ClientFrame, ServerFrame, SessionError, Subscribed};

/// Every operation queued so far.
fn sent(frames: &mut mpsc::Receiver<ClientFrame>) -> Vec<client_frame::Op> {
    let mut ops = Vec::new();
    while let Ok(frame) = frames.try_recv() {
        ops.extend(frame.op);
    }
    ops
}

/// The only operation in `ops` ends the delivery of `request_id`; the named
/// registration is left alone.
fn assert_only_delivery_ends(ops: &[client_frame::Op], request_id: u64) {
    assert!(
        matches!(
            ops,
            [client_frame::Op::Cancel(Cancel { target_request_id })]
                if *target_request_id == request_id
        ),
        "{ops:?}"
    );
}

/// Open `options` on `link` and answer it with `event`, returning the id of
/// its Subscribe with what the open came to.
async fn open_answered(
    link: &Arc<SessionLink>,
    frames: &mut mpsc::Receiver<ClientFrame>,
    options: &SubscribeOptions,
    event: Event,
) -> (u64, Result<Subscription, ClientError>) {
    let opening = Subscription::open(Arc::clone(link), options);
    tokio::pin!(opening);
    let frame = tokio::select! {
        opened = &mut opening => panic!("opened with no server: {:?}", opened.err()),
        frame = frames.recv() => frame.expect("the Subscribe left the client"),
    };
    let request_id = frame.request_id;
    assert!(
        link.deliver(ServerFrame {
            request_id,
            event: Some(event),
        })
        .await
    );
    (request_id, opening.await)
}

/// An open dropped after its Subscribe was sent and before the answer ends
/// the delivery the server may have started, keeps the registration, and
/// leaves no route. Bug prevented: the server went on delivering to nobody,
/// and the route stayed as long as the session.
#[tokio::test]
async fn an_open_dropped_before_its_answer_ends_the_delivery() {
    let (link, mut frames) = SessionLink::detached(4);
    let options = SubscribeOptions::register("reader", Retention::Strict);
    let request_id = {
        let opening = Subscription::open(Arc::clone(&link), &options);
        tokio::pin!(opening);
        let frame = tokio::select! {
            opened = &mut opening => panic!("opened with no server: {:?}", opened.err()),
            frame = frames.recv() => frame.expect("the Subscribe left the client"),
        };
        assert!(matches!(frame.op, Some(client_frame::Op::Subscribe(_))));
        frame.request_id
    };
    assert_only_delivery_ends(&sent(&mut frames), request_id);
    assert_eq!(link.open_routes(), 0);
}

/// An open dropped while its Subscribe waits for room was never sent: there
/// is no delivery to end.
#[tokio::test]
async fn an_open_dropped_before_it_was_queued_sends_nothing() {
    let (link, mut frames) = SessionLink::detached(1);
    assert!(link.try_send(link.fresh_id(), client_frame::Op::Credit(Credit::default())));
    let options = SubscribeOptions::watch();
    {
        let opening = Subscription::open(Arc::clone(&link), &options);
        tokio::pin!(opening);
        tokio::select! {
            biased;
            opened = &mut opening => panic!("sent into a full queue: {:?}", opened.err()),
            () = std::future::ready(()) => {}
        }
        // Room for a Cancel, if one were sent.
        frames.recv().await.expect("the frame that filled it");
    }
    let ops = sent(&mut frames);
    assert!(ops.is_empty(), "{ops:?}");
    assert_eq!(link.open_routes(), 0);
}

/// A subscription the server refused has no delivery to end.
#[tokio::test]
async fn a_refused_open_sends_no_cancel() {
    let (link, mut frames) = SessionLink::detached(4);
    let refusal = Event::Error(SessionError {
        code: tonic::Code::PermissionDenied as u32,
        message: "refused".to_owned(),
        status: None,
    });
    let (_id, opened) =
        open_answered(&link, &mut frames, &SubscribeOptions::watch(), refusal).await;
    match opened.err() {
        Some(ClientError::Server(error)) => {
            assert_eq!(error.code(), tonic::Code::PermissionDenied);
        }
        other => panic!("not the server's refusal: {other:?}"),
    }
    let ops = sent(&mut frames);
    assert!(ops.is_empty(), "{ops:?}");
    assert_eq!(link.open_routes(), 0);
}

/// Dropping an open subscription ends its delivery and keeps its named
/// registration.
#[tokio::test]
async fn a_dropped_subscription_ends_its_delivery_only() {
    let (link, mut frames) = SessionLink::detached(4);
    let options = SubscribeOptions::register("reader", Retention::Strict);
    let subscribed = Event::Subscribed(Subscribed {
        incarnation: 3,
        cursor: vec![1],
    });
    let (request_id, opened) = open_answered(&link, &mut frames, &options, subscribed).await;
    let subscription = opened.unwrap();
    assert_eq!(subscription.incarnation(), Some(3));
    assert_eq!(link.open_routes(), 1, "its batches are routed");

    drop(subscription);
    assert_only_delivery_ends(&sent(&mut frames), request_id);
    assert_eq!(link.open_routes(), 0);
}
