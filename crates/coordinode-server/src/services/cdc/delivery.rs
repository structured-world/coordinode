//! Where a change stream's batches go: the change-stream service's server
//! stream, one batch per message, or a subscription of a session, one batch
//! per frame within the credit of log entries its client granted.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::Arc;

use prost::Message as _;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc};
use tonic::Status;

use super::live::LiveStream;
use crate::proto::replication::cdc::ChangeBatch;
use crate::proto::session::server_frame::Event;
use crate::proto::session::{ChangeEventBatch, ServerFrame, SessionError};

/// Log entries a session subscription may still be read: granted by its
/// client, used by every entry a batch sent passes. Also how the session
/// stops one subscription.
#[derive(Debug)]
pub(crate) struct Credit {
    left: AtomicU64,
    /// Set when the client cancels the subscription: delivery ends, the
    /// registration stays.
    cancelled: AtomicBool,
    /// Set once the subscription's Subscribed answer is on its way: nothing
    /// of the stream, a batch or the error that ends it, goes before it.
    opened: AtomicBool,
    /// Wakes a wait on a grant, the opening or a cancellation.
    granted: Notify,
}

impl Credit {
    /// A credit holding `events` to start with, already open.
    pub(crate) fn new(events: u64) -> Self {
        Self {
            left: AtomicU64::new(events),
            cancelled: AtomicBool::new(false),
            opened: AtomicBool::new(true),
            granted: Notify::new(),
        }
    }

    /// A credit holding nothing, for a subscription not yet answered.
    pub(crate) fn unopened() -> Self {
        Self {
            opened: AtomicBool::new(false),
            ..Self::new(0)
        }
    }

    /// The subscription's Subscribed answer is sent: delivery starts with
    /// the `events` the client granted with its Subscribe.
    pub(crate) fn open(&self, events: u64) {
        self.grant(events);
        self.opened.store(true, Ordering::Release);
        self.granted.notify_waiters();
    }

    fn is_opened(&self) -> bool {
        self.opened.load(Ordering::Acquire)
    }

    /// End delivery of the subscription.
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.granted.notify_waiters();
        self.granted.notify_one();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Add `events` granted by the client.
    pub(crate) fn grant(&self, events: u64) {
        // A client granting past u64::MAX in total has granted unlimited
        // credit; the clamp is that meaning.
        let mut left = self.left.load(Ordering::Acquire);
        while let Err(now) = self.left.compare_exchange_weak(
            left,
            left.saturating_add(events),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            left = now;
        }
        self.granted.notify_one();
    }

    pub(crate) fn left(&self) -> u64 {
        self.left.load(Ordering::Acquire)
    }

    /// Use `events` of the credit. The stream reads at most what is left, and
    /// only it uses credit, so there is always enough.
    fn take(&self, events: u64) {
        let previous = self.left.fetch_sub(events, Ordering::AcqRel);
        debug_assert!(previous >= events, "sent {events} with {previous} left");
    }
}

/// A message on its way to the transport, with the stream's slot when it
/// carries a batch: the slot returns, and the stream reads its next batch,
/// only once the transport takes the message or the client is gone and it
/// is dropped.
pub(crate) struct Outgoing<T> {
    item: T,
    _slot: Option<OwnedSemaphorePermit>,
    /// The batch's end, marked on its stream once the transport takes it: a
    /// batch queued or dropped is not delivered.
    delivers: Option<Delivers>,
}

/// Where a batch ends, for the stream that sent it.
pub(crate) struct Delivers {
    pub(crate) stream: Arc<LiveStream>,
    pub(crate) position: u64,
    pub(crate) inside_unit: bool,
}

impl<T> Outgoing<T> {
    /// A message holding no stream's slot: an answer or an error.
    pub(crate) fn free(item: T) -> Self {
        Self {
            item,
            _slot: None,
            delivers: None,
        }
    }

    /// A batch holding its stream's slot.
    fn holding(item: T, slot: OwnedSemaphorePermit, delivers: Option<Delivers>) -> Self {
        Self {
            item,
            _slot: Some(slot),
            delivers,
        }
    }

    /// The message, as the transport takes it: its slot returns, and a batch
    /// counts as delivered on its stream.
    pub(crate) fn into_inner(self) -> T {
        if let Some(delivers) = self.delivers {
            delivers
                .stream
                .delivered(delivers.position, delivers.inside_unit);
        }
        self.item
    }
}

/// A session's open subscriptions, by the request id that opened them.
/// Locked only to insert, look up or remove one entry, never across an
/// await or while a batch is sent.
pub(crate) type Subscriptions = Arc<parking_lot::Mutex<HashMap<u64, Arc<Credit>>>>;

/// A session subscription's end: it removes the subscription from its
/// session itself, when its delivery is dropped (a refused open, a stream
/// that ended) and before the error that ends it is sent, so a client that
/// names it again finds it gone. Only this subscription is removed: a newer
/// one opened under the same request id stays.
pub(crate) struct SessionEnd {
    request_id: u64,
    credit: Arc<Credit>,
    subscriptions: Subscriptions,
}

impl SessionEnd {
    pub(crate) fn new(request_id: u64, credit: Arc<Credit>, subscriptions: Subscriptions) -> Self {
        Self {
            request_id,
            credit,
            subscriptions,
        }
    }

    fn release(&self) {
        let mut open = self.subscriptions.lock();
        if open
            .get(&self.request_id)
            .is_some_and(|credit| Arc::ptr_eq(credit, &self.credit))
        {
            open.remove(&self.request_id);
        }
    }
}

impl Drop for SessionEnd {
    fn drop(&mut self) {
        self.release();
    }
}

/// How a stream's batches reach its client.
pub(crate) enum Delivery {
    /// The change-stream service's server stream: one message per batch.
    Stream {
        tx: mpsc::Sender<Outgoing<Result<ChangeBatch, Status>>>,
    },
    /// A subscription of a session: one frame per batch on the subscription's
    /// request id, within its credit.
    Session {
        frames: mpsc::Sender<Outgoing<Result<ServerFrame, Status>>>,
        request_id: u64,
        credit: Arc<Credit>,
        end: SessionEnd,
    },
}

impl Delivery {
    pub(crate) fn is_closed(&self) -> bool {
        match self {
            Self::Stream { tx } => tx.is_closed(),
            Self::Session { frames, credit, .. } => frames.is_closed() || credit.is_cancelled(),
        }
    }

    /// Hand the client the cursor the stream starts at, before any batch: on
    /// a server stream as a first batch with no unit; a session carries it in
    /// its Subscribed answer instead. Uses no credit and no slot.
    pub(crate) async fn start_at(&self, cursor: Vec<u8>) -> Result<(), ()> {
        match self {
            Self::Stream { tx } => tx
                .send(Outgoing::free(Ok(ChangeBatch {
                    units: Vec::new(),
                    cursor,
                })))
                .await
                .map_err(|_| ()),
            Self::Session { .. } => Ok(()),
        }
    }

    /// Wait until the subscription's Subscribed answer is on its way, so
    /// nothing of the stream goes before it; `false` once the client is
    /// gone or the subscription was cancelled first. A server stream sent
    /// its start already.
    pub(crate) async fn opened(&self) -> bool {
        let Self::Session { credit, frames, .. } = self else {
            return true;
        };
        loop {
            let woken = credit.granted.notified();
            if credit.is_cancelled() {
                return false;
            }
            if credit.is_opened() {
                return true;
            }
            tokio::select! {
                () = woken => {}
                () = frames.closed() => return false,
            }
        }
    }

    /// Whether a session subscription has no credit left: its next read
    /// waits for a grant. A server stream never does.
    pub(crate) fn out_of_credit(&self) -> bool {
        matches!(self, Self::Session { credit, .. } if credit.left() == 0)
    }

    /// Resolves once the client can take nothing more.
    pub(crate) async fn closed(&self) {
        match self {
            Self::Stream { tx } => tx.closed().await,
            Self::Session { frames, credit, .. } => loop {
                let woken = credit.granted.notified();
                if credit.is_cancelled() {
                    return;
                }
                tokio::select! {
                    () = frames.closed() => return,
                    () = woken => {}
                }
            },
        }
    }

    /// How many log entries the client takes now, waiting for a session
    /// client to grant credit if it has none left; `None` once the client is
    /// gone. A stream reads; its wait writes nothing.
    pub(crate) async fn room(&self, batch_size: usize) -> Option<usize> {
        let Self::Session { credit, frames, .. } = self else {
            return Some(batch_size);
        };
        loop {
            // Registered before the read, so a grant in between still wakes
            // the wait.
            let granted = credit.granted.notified();
            if credit.is_cancelled() {
                return None;
            }
            let left = credit.left();
            if left > 0 {
                return Some(usize::try_from(left).map_or(batch_size, |l| l.min(batch_size)));
            }
            tokio::select! {
                () = granted => {}
                () = frames.closed() => return None,
            }
        }
    }

    /// The stream's slot for its next batch: free once the transport took
    /// the batch before it, or the client left and it was dropped. `None`
    /// once the client is gone.
    pub(crate) async fn slot(&self, slot: &Arc<Semaphore>) -> Option<OwnedSemaphorePermit> {
        tokio::select! {
            permit = Arc::clone(slot).acquire_owned() => permit.ok(),
            () = self.closed() => None,
        }
    }

    /// Send `batch`, read from `entries` log entries, at most the room last
    /// returned, holding the stream's `slot` until the transport takes it;
    /// `more` when applied entries were left past them. `Err` once the
    /// client is gone.
    pub(crate) async fn send(
        &self,
        batch: ChangeBatch,
        slot: OwnedSemaphorePermit,
        entries: u64,
        more: bool,
        delivers: Option<Delivers>,
    ) -> Result<(), ()> {
        match self {
            // The slot was free: the batch before this one left the channel.
            Self::Stream { tx } => tx
                .send(Outgoing::holding(Ok(batch), slot, delivers))
                .await
                .map_err(|_| ()),
            Self::Session {
                frames,
                request_id,
                credit,
                ..
            } => {
                credit.take(entries);
                let frame = ServerFrame {
                    request_id: *request_id,
                    event: Some(Event::ChangeEvents(ChangeEventBatch {
                        batch: Some(batch),
                        more,
                        // At most the credit left, a u32 the client granted.
                        entries: u32::try_from(entries).unwrap_or(u32::MAX),
                    })),
                };
                frames
                    .send(Outgoing::holding(Ok(frame), slot, delivers))
                    .await
                    .map_err(|_| ())
            }
        }
    }

    /// End the stream with `status`.
    pub(crate) async fn fail(&self, status: Status) {
        match self {
            Self::Stream { tx } => {
                let _ = tx.send(Outgoing::free(Err(status))).await;
            }
            Self::Session {
                frames,
                request_id,
                end,
                ..
            } => {
                // Let go first: a client that reads the error and names the
                // subscription again finds it gone.
                end.release();
                let _ = frames
                    .send(Outgoing::free(Ok(ServerFrame {
                        request_id: *request_id,
                        event: Some(Event::Error(session_error(&status))),
                    })))
                    .await;
            }
        }
    }
}

/// A session error carrying `status` whole: its code, its message and the
/// canonical status with the typed details the unary RPC would return.
pub(crate) fn session_error(status: &Status) -> SessionError {
    // tonic encodes the details as a google.rpc.Status; a status built
    // without details has none, and gets one from its code and message.
    let canonical = tonic_types::Status::decode(status.details())
        .ok()
        .filter(|s| s.code != 0)
        .unwrap_or_else(|| tonic_types::Status {
            code: status.code() as i32,
            message: status.message().to_string(),
            details: Vec::new(),
        });
    SessionError {
        code: status.code() as u32,
        message: status.message().to_string(),
        status: Some(canonical),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
