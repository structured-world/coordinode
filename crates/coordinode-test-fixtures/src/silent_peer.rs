//! A peer that takes connections and never answers one.

use std::net::SocketAddr;

use tokio::io::AsyncReadExt;
use tokio::sync::watch;

/// A peer that accepts connections, reads what arrives and never writes a
/// byte back, so whoever dials it stays in the TLS handshake until it gives
/// the dial up. It tells when the first bytes of a dial arrived: from then on
/// the dialer waits for an answer.
pub struct SilentPeer {
    addr: SocketAddr,
    dialed: watch::Receiver<bool>,
    accepting: tokio::task::JoinHandle<()>,
}

impl SilentPeer {
    /// Listen on a port of its own.
    ///
    /// # Panics
    ///
    /// No port can be bound.
    pub async fn listen() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the silent peer");
        let addr = listener.local_addr().expect("the silent peer's address");
        let (dialed_tx, dialed) = watch::channel(false);
        let accepting = tokio::spawn(async move {
            // Owned here, so aborting this task closes the connections too.
            let mut connections = tokio::task::JoinSet::new();
            while let Ok((mut conn, _)) = listener.accept().await {
                let dialed = dialed_tx.clone();
                connections.spawn(async move {
                    let mut heard = [0u8; 4096];
                    while conn.read(&mut heard).await.is_ok_and(|n| n > 0) {
                        dialed.send_replace(true);
                    }
                });
            }
        });
        Self {
            addr,
            dialed,
            accepting,
        }
    }

    /// Where it listens, as `host:port`.
    #[must_use]
    pub fn addr(&self) -> String {
        self.addr.to_string()
    }

    /// Once a dialer sent its first bytes.
    ///
    /// # Panics
    ///
    /// The peer stopped listening.
    pub async fn dialed(&self) {
        self.dialed
            .clone()
            .wait_for(|dialed| *dialed)
            .await
            .expect("the silent peer listens");
    }
}

impl Drop for SilentPeer {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}
