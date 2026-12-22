//! Test builds only: faults a test drives through the running process.

use std::time::Duration;

use coordinode_raft::cluster::RaftNode;

/// The milliseconds the environment variable `name` holds, if any.
fn millis_from_env(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|ms| ms.parse().ok())
}

/// `COORDINODE_TEST_STARTUP_DELAY_MS` holds the start between binding and
/// opening the store, so a test drives a slow or hung start.
pub(super) async fn hold_start() {
    if let Some(ms) = millis_from_env("COORDINODE_TEST_STARTUP_DELAY_MS") {
        tracing::warn!(ms, "test fault: the start is held before the store opens");
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
}

/// Take the faults of the Raft log as signals.
///
/// SIGUSR1 makes every later write of the log fail, as a full disk does.
///
/// SIGUSR2 starts, and the next one stops, a stalling disk under the log. By
/// default each of its syncs first writes to the disk for a second, so the
/// node waits on real block I/O as a disk shared with other writers makes it,
/// and slows every process on that disk; a duration, not an amount, so a fast
/// disk stalls as long. A process started with
/// `COORDINODE_TEST_DISK_STALL_OWN_MS` instead holds each of its own syncs
/// that long, as its own slow disk does, and leaves the disk to the others.
///
/// # Errors
///
/// A handler cannot be installed.
#[cfg(unix)]
pub(super) fn listen(node: std::sync::Arc<RaftNode>) -> Result<(), String> {
    use tokio::signal::unix::{SignalKind, signal};

    let mut fault = signal(SignalKind::user_defined1())
        .map_err(|e| format!("failed to install SIGUSR1 handler: {e}"))?;
    tokio::spawn(async move {
        while fault.recv().await.is_some() {
            node.fail_log_writes();
            tracing::warn!("test fault: Raft log writes now fail");
        }
    });
    let own_ms = millis_from_env("COORDINODE_TEST_DISK_STALL_OWN_MS");
    let mut stall = signal(SignalKind::user_defined2())
        .map_err(|e| format!("failed to install SIGUSR2 handler: {e}"))?;
    tokio::spawn(async move {
        use coordinode_storage::oplog::segment::{SYNC_STALL_IO_MS, SYNC_STALL_MS};
        use std::sync::atomic::Ordering;
        let (switch, on) = match own_ms {
            Some(ms) => (&SYNC_STALL_MS, ms),
            None => (&SYNC_STALL_IO_MS, 1_000),
        };
        while stall.recv().await.is_some() {
            let stalled = switch.load(Ordering::Relaxed) == 0;
            switch.store(if stalled { on } else { 0 }, Ordering::Relaxed);
            tracing::warn!(
                stalled,
                own = own_ms.is_some(),
                "test fault: Raft log syncs stall"
            );
        }
    });
    Ok(())
}

/// `COORDINODE_TEST_CONSENSUS_STOP_MARKS` names a file that gets a line with
/// `mark` each time the member's consensus stop starts and ends, so a test
/// counts the stops; at the start, `COORDINODE_TEST_CONSENSUS_STOP_DELAY_MS`
/// holds the stop that long before the consensus goes down, so a test drives
/// it past the drain window.
pub(super) fn consensus_stop(node: &RaftNode, mark: &str) {
    use std::io::Write;

    if let Some(path) = std::env::var_os("COORDINODE_TEST_CONSENSUS_STOP_MARKS") {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut marks| writeln!(marks, "{mark}"));
        if let Err(e) = written {
            tracing::error!(%e, "test fault: writing a consensus stop mark");
        }
    }
    if mark == "start"
        && let Some(ms) = millis_from_env("COORDINODE_TEST_CONSENSUS_STOP_DELAY_MS")
    {
        tracing::warn!(ms, "test fault: the consensus stop is held");
        node.before_consensus_stop(tokio::time::sleep(Duration::from_millis(ms)));
    }
}
