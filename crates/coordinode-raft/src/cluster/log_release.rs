//! Giving back the part of a member's log its tables hold, when a hard limit
//! refuses a write.
//!
//! The log's own thresholds count entries and bytes, and a limit can be
//! reached long before either. A refusal is what starts the work here, never
//! an append or a clock.

use std::sync::Arc;

use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::error::StorageError;

use super::RaftInstance;
use crate::engine_hold::EngineHold;
use crate::storage::{EngineWork, LogPurge};

/// Where openraft stands: the indexes of its snapshot and of the last entry
/// it applied.
#[derive(Debug, Clone, Copy)]
struct Standing {
    snapshot: Option<u64>,
    applied: Option<u64>,
}

/// What gives a part of the log back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Release {
    /// A purge through openraft of the entries through this one: the snapshot
    /// covers them, and openraft still counts on them.
    Purge(u64),
    /// The rest of what openraft gave up before, while the store had no room
    /// to record it or still needed it. openraft names no entry twice, so it
    /// cannot be asked again.
    Finish,
    /// A snapshot at what is applied, then a purge.
    Compact,
    /// Nothing does now: every whole segment holds an entry still needed.
    Nothing,
}

/// What gives back whole segments of the log `purge` works on. Only what the
/// storage would really remove is named, since openraft forgets the entries
/// it is asked to purge before the storage sees them.
///
/// # Errors
///
/// The coverage or a segment's footer cannot be read.
fn release(
    engine: &StorageEngine,
    purge: &LogPurge,
    at: Standing,
) -> Result<Release, StorageError> {
    let needed = engine.raft_log_needed_from()?;
    let given_up = purge.given_up();
    // A purge that reaches further also takes what was given up before.
    if let Some(snapshot) = at.snapshot
        && let Some(end) = purge.end_below(needed.min(snapshot + 1))?
        && given_up.is_none_or(|given_up| given_up + 1 < end)
    {
        return Ok(Release::Purge(end - 1));
    }
    if let Some(given_up) = given_up
        && purge.end_below(needed.min(given_up + 1))?.is_some()
    {
        return Ok(Release::Finish);
    }
    // The snapshot makes every tree hold what is applied; the latest
    // checkpoint still needs its part.
    if let Some(applied) = at.applied
        && at.applied > at.snapshot
        && purge
            .end_below((applied + 1).min(engine.raft_log_keep_from()))?
            .is_some()
    {
        return Ok(Release::Compact);
    }
    Ok(Release::Nothing)
}

/// The writes of a store a hard limit refused, as one pending look at the
/// log however many they are.
pub(super) struct Refusals(Arc<tokio::sync::Notify>);

impl Refusals {
    /// Listen for the refusals of `engine` from now on: one that comes before
    /// anybody waits is kept. `None` without a hard limit, which refuses
    /// nothing.
    pub(super) fn listen(engine: &StorageEngine) -> Option<Self> {
        let footprints = engine.footprints();
        if footprints.is_empty() {
            return None;
        }
        let refused = Arc::new(tokio::sync::Notify::new());
        footprints.on_squeeze({
            let refused = Arc::clone(&refused);
            move || refused.notify_one()
        });
        Some(Self(refused))
    }

    /// Until a write is refused, or at once when one was since the last wait.
    async fn next(&self) {
        self.0.notified().await;
    }
}

/// What a look at the log left under way, which the next one waits for.
#[derive(Debug, Clone, Copy)]
enum Awaited {
    /// Nothing: segments just went, and others may go now.
    Nothing,
    /// The purge through this entry, which openraft reports once the storage
    /// is done with it.
    Purge(u64),
    /// A snapshot past the one there was. One put off for lack of room never
    /// comes; the next refusal asks for it again.
    Snapshot(Option<u64>),
}

impl Awaited {
    /// Until it has come; `false` when the Raft instance shut down first.
    async fn come(self, metrics: &mut MetricsWatch) -> bool {
        use openraft::rt::watch::WatchReceiver;

        loop {
            let come = {
                let now = metrics.borrow_and_update();
                match self {
                    Self::Nothing => true,
                    Self::Purge(through) => now.purged.is_some_and(|id| id.index >= through),
                    Self::Snapshot(before) => now.snapshot.map(|id| id.index) > before,
                }
            };
            if come {
                return true;
            }
            if metrics.changed().await.is_err() {
                return false;
            }
        }
    }
}

type MetricsWatch = openraft::type_config::alias::WatchReceiverOf<
    crate::storage::TypeConfig,
    openraft::RaftMetrics<crate::storage::TypeConfig>,
>;

/// Give back what the tables hold of the log each time a hard limit refuses a
/// write. Runs until its owner drops it: with nothing under way it waits for
/// a refusal alone, and no progress of the Raft instance, nor its end, wakes
/// it. Never returns without `refusals`.
///
/// One refusal gives back every whole segment of what was applied by then
/// that nothing needs, in as many steps as that takes: a member may be
/// refused no second write. Each step waits for the one before to be done,
/// not for a clock. What is applied later waits for the next refusal, or a
/// member written to would take one snapshot after another. Neither does a
/// step the store had no room for run again before that.
pub(super) async fn release_when_refused(
    refusals: Option<Refusals>,
    raft: &RaftInstance,
    engine: &EngineHold,
    purge: &LogPurge,
    work: &EngineWork,
) {
    use openraft::rt::watch::WatchReceiver as _;

    let Some(refusals) = refusals else {
        return std::future::pending().await;
    };
    let mut metrics = raft.metrics();
    let mut awaited: Option<Awaited> = None;
    // As of the last refusal.
    let mut applied = None;
    loop {
        let refused = match awaited.take() {
            None => {
                refusals.next().await;
                true
            }
            Some(step) => tokio::select! {
                () = refusals.next() => true,
                running = step.come(&mut metrics) => {
                    if !running {
                        return;
                    }
                    false
                }
            },
        };
        let at = {
            let metrics = metrics.borrow_watched();
            if refused {
                applied = metrics.last_applied.map(|id| id.index);
            }
            Standing {
                snapshot: metrics.snapshot.map(|id| id.index),
                applied,
            }
        };
        let (held, purging, working) = (engine.share("log release"), purge.clone(), work.start());
        let found = tokio::task::spawn_blocking(move || {
            // Locals drop in reverse: the engine before the guard.
            let _working = working;
            let held = held;
            let found = release(&held, &purging, at)?;
            let gone = match found {
                Release::Finish => purging
                    .finish(&held)
                    .map_err(|e| StorageError::Io(e.to_string()))?,
                _ => 0,
            };
            Ok::<_, StorageError>((found, gone))
        })
        .await;
        let asked = match found {
            Ok(Ok((Release::Purge(through), _))) => {
                tracing::debug!(through, "log release: purging what the tables hold");
                awaited = Some(Awaited::Purge(through));
                raft.trigger().purge_log(through).await
            }
            Ok(Ok((Release::Finish, gone))) => {
                if gone > 0 {
                    awaited = Some(Awaited::Nothing);
                }
                continue;
            }
            Ok(Ok((Release::Compact, _))) => {
                // The disk itself is below its reserve: no snapshot then.
                if engine.space().is_paused_by_free_space() {
                    continue;
                }
                tracing::debug!(applied = at.applied, "log release: compacting the log");
                // A build under way takes the place of this one and may end
                // below `applied`: the look after it asks again.
                awaited = Some(Awaited::Snapshot(at.snapshot));
                let asked = raft.trigger().snapshot().await;
                #[cfg(test)]
                SNAPSHOTS_ASKED.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
                asked
            }
            Ok(Ok((Release::Nothing, _))) => continue,
            Ok(Err(e)) => {
                tracing::warn!(%e, "log release: the log gives nothing back");
                continue;
            }
            Err(e) => {
                tracing::warn!(%e, "log release: the look at the log stopped");
                continue;
            }
        };
        if asked.is_err() {
            tracing::debug!("log release: raft shut down, stopping");
            return;
        }
    }
}

/// Snapshots the work asked openraft for, counted once the request is queued
/// there, so a test can tell what openraft was asked while a build is held.
#[cfg(test)]
static SNAPSHOTS_ASKED: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
