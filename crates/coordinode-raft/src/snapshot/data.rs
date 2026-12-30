//! What a Raft snapshot carries between openraft, the network and the store.

use std::io::{self, Read};

use coordinode_storage::engine::store_transfer::{ReceivedStore, StoreTransfer};

use crate::storage::EngineWorkGuard;

/// A Raft snapshot's data.
///
/// The log is compacted against the applied store, so a build carries only
/// its metadata; the data is the store itself, pinned when a follower needs
/// it sent and rebuilt beside the follower's store as it arrives.
pub enum SnapshotData {
    /// Metadata only: what a build hands openraft, which keeps nothing of a
    /// build but its metadata.
    Empty,
    /// The store pinned at the snapshot's position, to send. Counted as work
    /// holding the engine until it drops, so a shutdown waits for the pins
    /// to go.
    Pinned {
        /// The pinned trees as a stream; dropped before `_work`.
        transfer: StoreTransfer,
        _work: EngineWorkGuard,
    },
    /// The store stands at the snapshot's position but cannot be copied for
    /// now, a part of it being owed a repair: never sent, never installed.
    /// The next snapshot asked for may carry the data.
    Withheld {
        /// What keeps it from being copied.
        reason: String,
    },
    /// A store received from the leader, to install.
    Received(ReceivedStore),
}

impl std::fmt::Debug for SnapshotData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("Empty"),
            Self::Pinned { transfer, .. } => f.debug_tuple("Pinned").field(transfer).finish(),
            Self::Withheld { reason } => {
                f.debug_struct("Withheld").field("reason", reason).finish()
            }
            Self::Received(received) => f.debug_tuple("Received").field(received).finish(),
        }
    }
}

/// The bytes of a snapshot arriving as chunks on an async stream, read by a
/// blocking receiver: each read waits for the next chunk. The stream ends
/// after the bytes it was said to have; a sending side that goes before them
/// is an error, not an end.
pub(crate) struct ChunkReader {
    chunks: tokio::sync::mpsc::Receiver<Vec<u8>>,
    current: Vec<u8>,
    at: usize,
    /// The bytes of the stream not read yet.
    left: u64,
}

impl ChunkReader {
    /// The stream of `len` bytes arriving as `chunks`.
    pub(crate) fn new(chunks: tokio::sync::mpsc::Receiver<Vec<u8>>, len: u64) -> Self {
        Self {
            chunks,
            current: Vec::new(),
            at: 0,
            left: len,
        }
    }
}

impl Read for ChunkReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.left == 0 {
            return Ok(0);
        }
        while self.at == self.current.len() {
            match self.chunks.blocking_recv() {
                Some(chunk) => {
                    self.current = chunk;
                    self.at = 0;
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("the snapshot ended {} bytes short", self.left),
                    ));
                }
            }
        }
        let held = (self.current.len() - self.at) as u64;
        // At most the bytes held, a usize.
        let n = buf.len().min(held.min(self.left) as usize);
        buf[..n].copy_from_slice(&self.current[self.at..self.at + n]);
        self.at += n;
        self.left -= n as u64;
        Ok(n)
    }
}
