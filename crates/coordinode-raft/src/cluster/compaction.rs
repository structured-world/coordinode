//! Compacting a group's log: the one place its member asks openraft for a
//! snapshot.
//!
//! The store is flushed first, and openraft is asked only once what it is to
//! hear is on disk. A store without room for the flush asks for nothing, so
//! no build ends without a snapshot.
//!
//! openraft drops a request for a snapshot while it counts a build as under
//! way, and tells nobody. Its snapshot moves for two reasons, a build of its
//! own and one the leader sent, so [`Publication`] lets one of them happen at
//! a time: a snapshot that then reaches the entry of a build says that this
//! build has ended for openraft.

use std::sync::Arc;

use tokio::sync::{Mutex, OwnedMutexGuard};

use super::RaftInstance;
use crate::storage::{CoordinodeStateMachine, Persisted, Save, SavedState, TypeConfig};

type Fatal = openraft::errors::Fatal<TypeConfig>;
type SnapshotResponse = openraft::raft::SnapshotResponse<TypeConfig>;

/// Whose turn it is to move the snapshot openraft holds for a group on this
/// member. Nothing slow is done under it: a transfer, a wait for room and a
/// flush all end before.
#[derive(Clone, Default)]
pub(crate) struct Publication(Arc<Mutex<()>>);

/// The turn itself, until dropped.
pub(crate) struct PublicationTurn(#[expect(dead_code, reason = "held")] OwnedMutexGuard<()>);

impl Publication {
    pub(super) async fn turn(&self) -> PublicationTurn {
        PublicationTurn(Arc::clone(&self.0).lock_owned().await)
    }
}

impl PublicationTurn {
    /// Hand openraft the snapshot the leader sent. The turn lasts until
    /// openraft is done with it, though the caller stops waiting: it cannot
    /// be taken back. `held` is let go then too.
    pub(super) async fn install(
        self,
        raft: &RaftInstance,
        vote: crate::storage::Vote,
        snapshot: crate::storage::Snapshot,
        held: impl Send + 'static,
    ) -> Result<SnapshotResponse, String> {
        let raft = raft.clone();
        tokio::spawn(async move {
            let _held = held;
            let _turn = self;
            raft.install_full_snapshot(vote, snapshot).await
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
    }
}

/// Compacts the log of one group on this member, for everybody there who
/// needs it.
#[derive(Clone)]
pub(super) struct Compaction {
    /// Held by the compaction running: two would flush the store at once.
    turn: Arc<Mutex<()>>,
    publication: Publication,
    /// Where the state machine's builder finds what is on disk.
    saved: SavedState,
}

/// How a compaction ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Compacted {
    /// openraft holds a snapshot through this entry, the one asked for or a
    /// later one.
    Through(u64),
    /// The store has no room to flush what it holds. openraft was asked for
    /// nothing, and the log keeps it all.
    NoRoom,
}

/// The Raft instance stopped, or what the compaction met stopped it.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(super) struct Stopped(String);

impl From<Fatal> for Stopped {
    fn from(fatal: Fatal) -> Self {
        Self(fatal.to_string())
    }
}

impl Compaction {
    /// Compacts the log `state_machine` applies.
    pub(super) fn of(state_machine: &CoordinodeStateMachine) -> Self {
        Self {
            turn: Arc::default(),
            publication: Publication::default(),
            saved: state_machine.saved_state(),
        }
    }

    /// The turn an install of a leader's snapshot shares with the snapshots
    /// published here.
    pub(super) fn publication(&self) -> Publication {
        self.publication.clone()
    }

    /// Have openraft hold a snapshot through the entry `target`, which was
    /// applied here. Nothing is flushed when it does already, as after
    /// waiting for a compaction that reached as far.
    ///
    /// A caller that stops waiting for its turn leaves nothing behind. Work
    /// begun goes on without its caller and ends with the Raft instance.
    pub(super) async fn cover(
        &self,
        raft: &RaftInstance,
        target: u64,
    ) -> Result<Compacted, Stopped> {
        let turn = Arc::clone(&self.turn).lock_owned().await;
        if let Some(through) = snapshot_through(raft).await?
            && through >= target
        {
            return reported(raft, through).await;
        }
        let (compaction, raft) = (self.clone(), raft.clone());
        tokio::spawn(async move {
            let _turn = turn;
            compaction.run(&raft).await
        })
        .await
        .map_err(|e| Stopped(format!("log compaction task: {e}")))?
    }

    async fn run(&self, raft: &RaftInstance) -> Result<Compacted, Stopped> {
        let applied = raft
            .with_state_machine(|state_machine| Box::pin(state_machine.applied_state_to_save()))
            .await?;
        let Some(last) = applied.last_log_id().map(|id| id.index) else {
            return Err(Stopped("nothing is applied yet".to_owned()));
        };
        let save = match applied.persist().await {
            Persisted::NoRoom => return Ok(Compacted::NoRoom),
            Persisted::Ended(save) => save,
        };

        let _turn = self.publication.turn().await;
        if let Save::Failed(why) = &save {
            // The build reports it, and it stops the member as every failure
            // of its storage does, whatever snapshot openraft holds. The turn
            // lasts until then: nothing may take the place of the failure.
            let failed = Stopped(why.clone());
            self.saved.put(save);
            raft.trigger().snapshot().await?;
            stopped(raft).await;
            return Err(failed);
        }
        // The leader's snapshot may have replaced what was flushed: openraft
        // then holds a later one, and the flushed state is of trees gone.
        if let Some(through) = snapshot_through(raft).await?
            && through >= last
        {
            return reported(raft, through).await;
        }
        self.saved.put(save);
        raft.trigger().snapshot().await?;
        reported(raft, last).await
    }
}

/// The entry through which openraft holds a snapshot, by its own state.
async fn snapshot_through(raft: &RaftInstance) -> Result<Option<u64>, Stopped> {
    let through = raft
        .with_raft_state(|state| state.snapshot_meta.last_log_id.map(|id| id.index))
        .await?;
    Ok(through)
}

/// Until the Raft instance has stopped.
async fn stopped(raft: &RaftInstance) {
    let ended = raft
        .wait(None)
        .metrics(|m| m.running_state.is_err(), "the instance stopped")
        .await;
    // Nothing is published any more: it stopped too.
    if let Err(e) = ended {
        tracing::debug!(%e, "log compaction: the Raft instance is gone");
    }
}

/// Until openraft reports a snapshot through `last`, which it does once it is
/// done with whatever brought it. An instance that stopped is an error,
/// whatever snapshot it holds.
async fn reported(raft: &RaftInstance, last: u64) -> Result<Compacted, Stopped> {
    let metrics = raft
        .wait(None)
        .metrics(
            |m| m.snapshot.is_some_and(|id| id.index >= last) || m.running_state.is_err(),
            "the snapshot is reported",
        )
        .await
        .map_err(|e| Stopped(e.to_string()))?;
    metrics.running_state?;
    metrics
        .snapshot
        .map(|id| Compacted::Through(id.index))
        .ok_or_else(|| Stopped("no snapshot is reported".to_owned()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
