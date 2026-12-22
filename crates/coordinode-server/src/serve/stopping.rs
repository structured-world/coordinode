//! How the member stops: what a stop request or a fatal consensus error sets
//! off while the server still serves.

use std::sync::{Arc, OnceLock};

use coordinode_raft::cluster::{RaftNode, RaftNodeError};
use coordinode_wire::peer::NodeConnections;
use tokio::sync::watch;
use tracing::info;

use super::stop_request::StopRequests;
use crate::ops::Readiness;

/// Watch the consensus of `node`: once it stops on a fatal error, `readiness`
/// goes down and the returned channel carries the error.
///
/// Consensus that stopped so commits nothing more, and the process does not
/// try to carry on: after a failed log sync the kernel may already have
/// dropped the unsynced pages, so nothing written since the last good sync
/// can be trusted. The node stops reporting ready and shuts down with an
/// error; its supervisor restarts it and recovery replays the durable state,
/// where every acknowledged write is.
pub(super) fn watch_consensus(
    node: Arc<RaftNode>,
    readiness: Readiness,
) -> watch::Receiver<Option<String>> {
    let (fatal_tx, fatal_rx) = watch::channel(None::<String>);
    tokio::spawn(async move {
        if let Some(fatal) = node.consensus_stopped().await {
            // Down before anything else, so no probe that follows the report
            // finds the node ready.
            readiness.consensus_failed();
            tracing::error!(
                %fatal,
                "consensus stopped on a fatal error; the process exits so it restarts \
                 from its durable state"
            );
            fatal_tx.send_replace(Some(fatal));
        }
    });
    fatal_rx
}

/// Stop the consensus of `node` once `asked` is set, close the node
/// connections of the shared port, and set `done`.
///
/// The node connections are there once the port accepts them: after the
/// consensus stops they carry nothing this member serves, and the peers, still
/// running, would hold them open through the drain.
pub(super) async fn stop_consensus_when_asked(
    node: Arc<RaftNode>,
    mut asked: watch::Receiver<bool>,
    node_connections: Arc<OnceLock<NodeConnections>>,
    done: watch::Sender<bool>,
) -> Result<(), RaftNodeError> {
    if asked.wait_for(|asked| *asked).await.is_err() {
        // The sender dropped with the serving: stop then too.
        tracing::debug!("the serving ended without a stop request");
    }
    info!("stopping consensus before closing connections");
    #[cfg(feature = "test-faults")]
    super::test_faults::consensus_stop(&node, "start");
    let stopped = node.shutdown().await;
    #[cfg(feature = "test-faults")]
    super::test_faults::consensus_stop(&node, "end");
    if let Some(connections) = node_connections.get() {
        connections.close();
    }
    done.send_replace(true);
    stopped
}

/// Keep the shared port's node `connections` where the consensus stop finds
/// them.
pub(super) fn hold_node_connections(
    held: &OnceLock<NodeConnections>,
    connections: NodeConnections,
) {
    if held.set(connections).is_err() {
        tracing::error!("the shared port's node connections were set twice");
    }
}

/// What ends the serving: it resolves once the member has stopped taking work
/// and left consensus, after a stop request or a fatal consensus error.
pub(super) struct Shutdown<F> {
    pub(super) requests: StopRequests,
    /// Carries the fatal error of [`watch_consensus`].
    pub(super) fatal: watch::Receiver<Option<String>>,
    pub(super) stop_taking_work: F,
    /// Set once the stop starts: the drain window counts from it.
    pub(super) stopping: Arc<watch::Sender<bool>>,
    /// Asks [`stop_consensus_when_asked`] to stop.
    pub(super) stop_consensus: watch::Sender<bool>,
    /// Set when that is done.
    pub(super) consensus_stopped: watch::Receiver<bool>,
}

impl<F: FnOnce()> Shutdown<F> {
    pub(super) async fn run(mut self) {
        tokio::select! {
            () = self.requests.received() => {}
            () = super::fatal_reported(&mut self.fatal) => {
                info!("shutting down after a fatal consensus error");
            }
        }
        (self.stop_taking_work)();
        self.stopping.send_replace(true);
        // Consensus stops while the server still serves: a leader hands its
        // leadership over through the peers' connections, which only close
        // after this. Waiting for them first would keep a member that no
        // longer takes connections in the group, leading, until they did.
        self.stop_consensus.send_replace(true);
        if self.consensus_stopped.wait_for(|done| *done).await.is_err() {
            // The stop task ended without reporting: it is over either way.
            tracing::debug!("the consensus stop task ended");
        }
    }
}
