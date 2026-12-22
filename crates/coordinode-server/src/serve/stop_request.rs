//! What asks the process to stop: SIGTERM (Docker, a supervisor) or Ctrl+C,
//! and on Windows the console control events.

use tracing::info;

/// The stop requests of this process, listened for from
/// [`listen`](Self::listen) on.
pub(super) struct StopRequests {
    #[cfg(unix)]
    sigterm: tokio::signal::unix::Signal,
}

impl StopRequests {
    /// # Errors
    ///
    /// The SIGTERM handler cannot be installed.
    pub(super) fn listen() -> Result<Self, String> {
        Ok(Self {
            #[cfg(unix)]
            sigterm: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(|e| format!("failed to install SIGTERM handler: {e}"))?,
        })
    }

    /// Resolves on the first stop request.
    #[cfg(unix)]
    pub(super) async fn received(mut self) {
        tokio::select! {
            _ = self.sigterm.recv() => {
                info!("SIGTERM received, initiating graceful shutdown");
            }
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl+C received, initiating graceful shutdown");
            }
        }
    }

    /// Resolves on the first stop request.
    ///
    /// A Windows console process is asked to stop by a console control event,
    /// not a signal: Ctrl+C at a terminal, CTRL_BREAK from a supervisor that
    /// started it in its own process group, CTRL_CLOSE when its console goes
    /// away (`docker stop` on a Windows container) and CTRL_SHUTDOWN when the
    /// system shuts down. Each one gets the same graceful shutdown as SIGTERM.
    #[cfg(windows)]
    pub(super) async fn received(self) {
        use tokio::signal::windows;
        match (
            windows::ctrl_c(),
            windows::ctrl_break(),
            windows::ctrl_close(),
            windows::ctrl_shutdown(),
        ) {
            (Ok(mut c), Ok(mut brk), Ok(mut close), Ok(mut shutdown)) => {
                let event = tokio::select! {
                    _ = c.recv() => "CTRL_C",
                    _ = brk.recv() => "CTRL_BREAK",
                    _ = close.recv() => "CTRL_CLOSE",
                    _ = shutdown.recv() => "CTRL_SHUTDOWN",
                };
                info!(
                    event,
                    "console control event received, initiating graceful shutdown"
                );
            }
            // Without the handlers the process would still end on these
            // events, only without draining; Ctrl+C alone is what is left.
            _ => {
                tracing::warn!(
                    "could not install the console control handlers; only Ctrl+C \
                     shuts down gracefully"
                );
                if let Err(e) = tokio::signal::ctrl_c().await {
                    tracing::warn!(%e, "Ctrl+C handler failed");
                }
            }
        }
    }

    /// Resolves on the first stop request.
    #[cfg(not(any(unix, windows)))]
    pub(super) async fn received(self) {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::warn!(%e, "Ctrl+C handler failed");
        }
        info!("Ctrl+C received, initiating graceful shutdown");
    }
}
