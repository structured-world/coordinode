//! The change streams this node delivers now, as `SHOW CHANGE STREAMS` reads
//! them: one entry per running delivery of either transport, added when it
//! starts reading and removed when it ends. A delivery marks where the last
//! batch its transport took ends, once per batch, and what it waits for, at
//! each wait; nothing is counted per event and nothing is written anywhere.

use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use coordinode_core::budget::{BatchedWork, BudgetStop, MemoryCharge, reserve_charged};
use coordinode_core::operations::{ChangeStreamSnapshot, ChangeStreamTransport, ChangeStreamWait};
use rustc_hash::FxHashMap;

use super::delivery::Credit;

/// Nothing delivered yet.
const NONE_DELIVERED: u64 = u64::MAX;

/// One running delivery: what it is, and the little it updates while it runs.
#[derive(Debug)]
pub(crate) struct LiveStream {
    transport: ChangeStreamTransport,
    namespace: String,
    peer: String,
    consumer: Option<String>,
    interest: String,
    opened: Instant,
    start: u64,
    /// Where the last batch its transport took ends, and whether it stopped
    /// inside a transaction, as one word so a reader never pairs one batch's
    /// position with another's flag: the position doubled, plus one when
    /// inside. [`NONE_DELIVERED`] before the first.
    delivered: AtomicU64,
    credit: Option<Arc<Credit>>,
    waiting: AtomicU8,
}

/// What a delivery is, as it starts.
pub(crate) struct LiveStreamInfo {
    pub(crate) transport: ChangeStreamTransport,
    pub(crate) namespace: String,
    pub(crate) peer: String,
    pub(crate) consumer: Option<String>,
    pub(crate) interest: String,
    pub(crate) start: u64,
    pub(crate) credit: Option<Arc<Credit>>,
}

impl LiveStream {
    /// The transport took a batch ending at `position`, `inside_unit` when it
    /// stopped inside a transaction.
    pub(crate) fn delivered(&self, position: u64, inside_unit: bool) {
        // A log position is below 2^63, so doubling it cannot overflow; one
        // past that is left unmarked rather than shown wrong.
        if let Some(doubled) = position.checked_mul(2) {
            self.delivered
                .store(doubled | u64::from(inside_unit), Ordering::Release);
        }
    }

    /// The delivery waits for `wait` now.
    pub(crate) fn waits(&self, wait: ChangeStreamWait) {
        self.waiting.store(wait_code(wait), Ordering::Relaxed);
    }

    /// Its state now, the texts copied charged to `paid` first.
    fn snapshot(
        &self,
        applied: Option<u64>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<ChangeStreamSnapshot, BudgetStop> {
        let consumer = self.consumer.as_ref().map_or(0, String::len);
        let texts = self.namespace.len() + self.peer.len() + consumer + self.interest.len();
        paid.grow(texts as u64)?;
        let delivered = self.delivered.load(Ordering::Acquire);
        Ok(ChangeStreamSnapshot {
            transport: self.transport,
            namespace: self.namespace.clone(),
            peer: self.peer.clone(),
            principal: None,
            consumer: self.consumer.clone(),
            interest: self.interest.clone(),
            age_ms: u64::try_from(self.opened.elapsed().as_millis()).unwrap_or(u64::MAX),
            start: self.start,
            delivered: (delivered != NONE_DELIVERED).then_some(delivered / 2),
            inside_unit: delivered != NONE_DELIVERED && delivered % 2 == 1,
            applied,
            credit: self.credit.as_ref().map(|credit| credit.left()),
            waiting: wait_of(self.waiting.load(Ordering::Relaxed)),
        })
    }
}

fn wait_code(wait: ChangeStreamWait) -> u8 {
    match wait {
        ChangeStreamWait::Nothing => 0,
        ChangeStreamWait::Credit => 1,
        ChangeStreamWait::Transport => 2,
        ChangeStreamWait::Applied => 3,
    }
}

fn wait_of(code: u8) -> ChangeStreamWait {
    match code {
        1 => ChangeStreamWait::Credit,
        2 => ChangeStreamWait::Transport,
        3 => ChangeStreamWait::Applied,
        _ => ChangeStreamWait::Nothing,
    }
}

/// The running deliveries of this node.
#[derive(Debug, Default)]
pub(crate) struct LiveStreams {
    next: AtomicU64,
    /// Locked only to add, remove or copy the entries out, never across an
    /// await.
    running: parking_lot::Mutex<FxHashMap<u64, Arc<LiveStream>>>,
}

impl LiveStreams {
    /// Add a delivery starting now; it stays until the returned guard drops.
    pub(crate) fn start(self: &Arc<Self>, info: LiveStreamInfo) -> LiveGuard {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let stream = Arc::new(LiveStream {
            transport: info.transport,
            namespace: info.namespace,
            peer: info.peer,
            consumer: info.consumer,
            interest: info.interest,
            opened: Instant::now(),
            start: info.start,
            delivered: AtomicU64::new(NONE_DELIVERED),
            credit: info.credit,
            waiting: AtomicU8::new(wait_code(ChangeStreamWait::Nothing)),
        });
        self.running.lock().insert(id, Arc::clone(&stream));
        LiveGuard {
            streams: Arc::clone(self),
            id,
            stream,
        }
    }

    /// Every running delivery, with `applied` the position one past the last
    /// entry this node applied when it knows it, in memory `paid` pays for.
    pub(crate) fn snapshot(
        &self,
        applied: Option<u64>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<ChangeStreamSnapshot>, BudgetStop> {
        let mut work = BatchedWork::new(paid.budget());
        let mut held = paid.empty_like();
        let mut running: Vec<Arc<LiveStream>> = Vec::new();
        {
            let streams = self.running.lock();
            reserve_charged(&mut running, streams.len(), &mut held)?;
            running.extend(streams.values().cloned());
        }
        let mut listed = Vec::new();
        reserve_charged(&mut listed, running.len(), paid)?;
        for stream in &running {
            work.add(1)?;
            listed.push(stream.snapshot(applied, paid)?);
        }
        work.finish()?;
        Ok(listed)
    }
}

/// A running delivery's place among them, given up when it drops.
pub(crate) struct LiveGuard {
    streams: Arc<LiveStreams>,
    id: u64,
    stream: Arc<LiveStream>,
}

impl LiveGuard {
    /// The delivery this guard keeps listed.
    pub(crate) fn stream(&self) -> &Arc<LiveStream> {
        &self.stream
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.streams.running.lock().remove(&self.id);
    }
}
