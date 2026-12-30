//! Removing the start of the Raft log: what openraft gave up, as far as the
//! store no longer needs it.

use std::io;
use std::sync::{Arc, Mutex};

use coordinode_storage::engine::core::{LocalSync, LocalWrite, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::promise::Incarnation;
use coordinode_storage::error::StorageError;
use coordinode_storage::oplog::OplogManager;

use super::{KEY_PURGED, LogId, live_promises, read_log_segments};

/// The purge of one member's log, shared by the log store openraft calls and
/// by the work that gives room back when a hard limit refuses a write. Holds
/// neither the engine nor the log's writer, so keeping it delays no shutdown.
#[derive(Clone)]
pub(crate) struct LogPurge {
    oplog: Arc<Mutex<OplogManager>>,
    /// The last entry actually purged, as the store records it.
    purged: Arc<Mutex<Option<LogId>>>,
    /// The last entry openraft gave up. It names each once and never again,
    /// so what the store could not remove then is remembered here. Held for
    /// the length of a purge: one runs at a time.
    given_up: Arc<parking_lot::Mutex<Option<LogId>>>,
    /// The store incarnation the second copy of the purge point is written
    /// for.
    incarnation: Incarnation,
}

impl LogPurge {
    /// The purge of `oplog`, whose recorded purge point is `purged`: openraft
    /// starts from it, so it gave up as much.
    pub(super) fn new(
        oplog: Arc<Mutex<OplogManager>>,
        purged: Option<LogId>,
        incarnation: Incarnation,
    ) -> Self {
        Self {
            oplog,
            purged: Arc::new(Mutex::new(purged)),
            given_up: Arc::new(parking_lot::Mutex::new(purged)),
            incarnation,
        }
    }

    /// The last entry purged.
    pub(super) fn purged(&self) -> Result<Option<LogId>, io::Error> {
        Ok(*self
            .purged
            .lock()
            .map_err(|_| io::Error::other("last_purged mutex poisoned"))?)
    }

    /// The index of the last entry openraft gave up. Waits out a purge under
    /// way.
    pub(crate) fn given_up(&self) -> Option<u64> {
        self.given_up.lock().map(|id| id.index)
    }

    /// The index just past the last entry a purge of what lies below `below`
    /// would remove; `None` when it would remove no segment.
    ///
    /// # Errors
    ///
    /// A segment's footer cannot be read.
    pub(crate) fn end_below(&self, below: u64) -> Result<Option<u64>, StorageError> {
        self.oplog
            .lock()
            .map_err(|_| StorageError::Io("raft log mutex poisoned".into()))?
            .purge_end(below)
    }

    /// The last entry openraft gave up, as it is told at its start.
    pub(super) fn given_up_through(&self) -> Option<LogId> {
        *self.given_up.lock()
    }

    /// Have openraft start with the entries through `through` given up. The
    /// log keeps them, and nothing is recorded: only a later purge does that.
    pub(super) fn start_given_up(&self, through: LogId) {
        let mut given_up = self.given_up.lock();
        *given_up = (*given_up).max(Some(through));
    }

    /// Purge the entries through `through`, which openraft gives up now;
    /// `held` tells whether the log reaches that far. Waits on the disk.
    ///
    /// # Errors
    ///
    /// The coverage cannot be read, or the purge point cannot be recorded for
    /// a reason other than room. When the log ends below `through`, also for
    /// lack of room, and when the tables lack an entry given up: the log goes
    /// on past entries it never had, and without the record a reopen would
    /// take that gap for a loss.
    pub(super) fn give_up(
        &self,
        engine: &StorageEngine,
        through: LogId,
        held: bool,
    ) -> Result<(), io::Error> {
        let mut given_up = self.given_up.lock();
        if self.remove(engine, through, held)?.is_none() && !held {
            return Err(io::Error::other(format!(
                "no room to record that the raft log starts past entry {}",
                through.index
            )));
        }
        *given_up = (*given_up).max(Some(through));
        Ok(())
    }

    /// Purge what openraft gave up earlier and the store then kept: it had no
    /// room to record the purge, or a tree or a checkpoint still needed the
    /// entries. What they need now is judged anew. Returns how many segments
    /// went. Waits on the disk.
    ///
    /// # Errors
    ///
    /// The coverage cannot be read, or the purge point cannot be recorded for
    /// a reason other than room.
    pub(crate) fn finish(&self, engine: &StorageEngine) -> Result<usize, io::Error> {
        let given_up = self.given_up.lock();
        match *given_up {
            // One the log did not reach is on record already.
            Some(through) => Ok(self.remove(engine, through, true)?.unwrap_or(0)),
            None => Ok(0),
        }
    }

    /// Purge the entries through `log_id` that the store does not need, with
    /// `given_up` held; returns how many segments went, `None` when the purge
    /// was put off for lack of room. `held` tells whether the log reaches
    /// `log_id`.
    fn remove(
        &self,
        engine: &StorageEngine,
        log_id: LogId,
        held: bool,
    ) -> Result<Option<usize>, io::Error> {
        // A log that ends below `log_id` goes on past a gap, so all of it goes
        // or none: stopping short would leave the log no recorded start past
        // the gap. The tables must hold every entry given up. No rebuild from
        // a checkpoint can replay across the gap, so what a checkpoint needs
        // holds nothing back. A tree nothing shows to be whole counts as
        // holding none. Read before the flush below, which puts it on disk.
        if !held {
            let coverage = engine
                .raft_coverage()
                .map_err(|e| io::Error::other(format!("raft coverage: {e}")))?;
            let next = coverage.resume_point().map_or(0, |(next, _)| next);
            if next <= log_id.index {
                return Err(io::Error::other(format!(
                    "the raft log ends before entry {}, and the tables hold only the \
                     entries below {next}",
                    log_id.index
                )));
            }
        }
        // openraft may forget an entry once applied, but the entry is the
        // only copy of whatever a tree has not flushed yet. Purge only below
        // the entries every tree durably records as applied, whatever openraft
        // asked for; the rest stays and a later purge takes it. So does all
        // of it when a full store refuses the purge's own writes: an error
        // would stop the member, which has lost nothing.
        let floor = match engine.raft_durable_floor() {
            Ok(floor) => floor,
            Err(e) if e.is_out_of_room() => {
                put_off(log_id.index, &e);
                return Ok(None);
            }
            Err(e) => return Err(io::Error::other(format!("raft coverage floor: {e}"))),
        };
        let through = log_id.index + 1;
        let below = if held { floor.min(through) } else { through };
        // The purge point never moves back: a floor at or below it (a later
        // checkpoint can lower the floor) records nothing new.
        let purged_below = self.purged()?.map_or(0, |id| id.index + 1);
        if below > purged_below {
            let purged_to = if below == through {
                log_id
            } else {
                // The id of the last entry actually dropped, read before it
                // goes, with the log's writer let go meanwhile.
                read_log_segments(engine, &self.oplog, below - 1, below)?
                    .pop()
                    .ok_or_else(|| {
                        io::Error::other(format!("raft log entry {} missing", below - 1))
                    })?
                    .log_id
            };
            if !self.record(engine, purged_to)? {
                return Ok(None);
            }
        }

        // Segments the point already covered go too: a crash after it was
        // recorded leaves them behind.
        let mut oplog = self
            .oplog
            .lock()
            .map_err(|_| io::Error::other("oplog mutex poisoned"))?;
        if !held {
            // The entry past the gap starts a segment of its own: where a
            // segment ends is told by its first index and its entry count, so
            // one with a gap inside would be purged with entries still needed.
            oplog
                .rotate()
                .map_err(|e| io::Error::other(e.to_string()))?;
        }
        let segments_removed = oplog
            .purge_before(below)
            .map_err(|e| io::Error::other(e.to_string()))?;
        drop(oplog);
        tracing::debug!(
            requested = log_id.index,
            below,
            segments_removed,
            "raft log purged"
        );
        Ok(Some(segments_removed))
    }

    /// Record `purged_to` as the purge point; `false` when a full store has
    /// no room for it, and nothing may go then.
    ///
    /// Recorded durably before any segment goes: a crash between the two then
    /// leaves segments the record says are purged (skipped on read), never a
    /// record that promises entries already deleted. A synced append to the
    /// member-local journal makes it durable, in place of a flush of the
    /// whole Raft tree.
    ///
    /// Synced even when no segment goes: the point is also the only record of
    /// where the log starts, as after a snapshot installed into an empty log,
    /// and a member that loses its Raft tree takes it back from the second
    /// copy.
    fn record(&self, engine: &StorageEngine, purged_to: LogId) -> Result<bool, io::Error> {
        let value = rmp_serde::to_vec(&purged_to).map_err(|e| io::Error::other(e.to_string()))?;
        // The second copy holds it before any segment goes, as the tree does.
        let recorded = engine
            .commit_local(
                vec![LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_PURGED.to_vec(),
                    value,
                }],
                LocalSync::BeforeUse,
            )
            .and_then(|()| {
                engine.refresh_promise_copy(&self.incarnation, || live_promises(engine))
            });
        match recorded {
            Ok(()) => {}
            Err(e) if e.is_out_of_room() => {
                put_off(purged_to.index, &e);
                return Ok(false);
            }
            Err(e) => return Err(io::Error::other(format!("persist the purge point: {e}"))),
        }
        *self
            .purged
            .lock()
            .map_err(|_| io::Error::other("last_purged mutex poisoned"))? = Some(purged_to);
        Ok(true)
    }
}

/// A purge of the entries up to `index` that a full store has no room to
/// record: they stay in the log until [`LogPurge::finish`] or a later purge
/// takes them.
fn put_off(index: u64, refused: &StorageError) {
    tracing::warn!(index, %refused, "raft log purge put off for lack of room");
}
