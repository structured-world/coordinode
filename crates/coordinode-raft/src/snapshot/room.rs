//! Waiting for the room a received snapshot takes to install.
//!
//! openraft takes a snapshot for installed before anything is written: its
//! log position and its membership move first, and an install that then fails
//! ends the member's state machine for good. So the room is waited for twice:
//! before openraft is handed the snapshot ([`InstallWait::until_it_fits`]),
//! while the member still serves what it has, against an estimate; and by an
//! install that met the limit all the same ([`InstallWait::until_over`]),
//! since nothing holds the room between the two, against what that attempt
//! really lacked.
//!
//! The first wait may count on the log for room: a refusal has the log
//! compacted into a snapshot of its own and purged. The second may not. The
//! state machine takes one command at a time, so a snapshot asked for then
//! waits behind the install, and openraft purges nothing before the install
//! is done. What comes back meanwhile comes from flushes, reclaimed journals
//! and segments purged earlier, from other work on the endpoint, or from its
//! operator.

use std::io;
use std::sync::{Arc, Weak};

use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::footprint::{Lack, RoomChange, RoomWatch};
use coordinode_storage::engine::install_room::InstallRoom;
use coordinode_storage::engine::scope::Scope;
use coordinode_storage::engine::store_transfer::ReceivedStore;
use coordinode_storage::error::StorageError;

use super::receiving::Staged;
use crate::cluster::network::{Closing, shutting_down};
use crate::storage::{EngineWork, EngineWorkGuard};

/// `e`, met while doing `what`, with a lack of room kept apart from every
/// other failure: it alone passes with time.
pub(crate) fn install_error(what: &str, e: &StorageError) -> io::Error {
    let kind = if e.is_out_of_room() {
        io::ErrorKind::StorageFull
    } else {
        io::ErrorKind::Other
    };
    io::Error::new(kind, format!("{what}: {e}"))
}

/// The room installing `received` takes, in the order the install replaces
/// the trees: the deployment's records, then each namespace's.
fn needed(engine: &StorageEngine, received: &ReceivedStore) -> io::Result<InstallRoom> {
    let of = |system: bool| {
        received
            .sizes()
            .iter()
            .copied()
            .filter(move |(tree, _)| matches!(tree.scope, Scope::System) == system)
    };
    engine
        .deployment()
        .room_to_replace(of(true).chain(of(false)), received.table_bytes())
        .map_err(|e| install_error("measure the store's trees", &e))
}

/// Why `received` does not fit the store now; `None` when it does. The rows
/// are read only when the bytes received do not fit.
fn shortage(engine: &StorageEngine, received: &mut ReceivedStore) -> io::Result<Option<String>> {
    if needed(engine, received)?.fits(engine.space()) {
        return Ok(None);
    }
    received
        .measure_rows()
        .map_err(|e| install_error("read the received snapshot", &e))?;
    let room = needed(engine, received)?;
    if room.fits(engine.space()) {
        return Ok(None);
    }
    Ok(Some(match room.tightest() {
        Some((endpoint, need, free)) if free < need => short_of(endpoint, need, free),
        _ => format!(
            "the disk has {} bytes free",
            engine.space().available_bytes()
        ),
    }))
}

fn short_of(endpoint: &str, need: u64, free: u64) -> String {
    format!("endpoint {endpoint} has {free} bytes free, the install needs {need}")
}

/// Test builds only: how many times a received snapshot began to wait for
/// room in this process: its store was found, or an attempt left, short of it.
#[cfg(any(test, feature = "test-faults"))]
pub static ROOM_WAITS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Where a received snapshot waits for the room it takes.
pub(crate) struct InstallWait {
    /// The member's store, not kept open by a wait.
    engine: Weak<StorageEngine>,
    /// Counts the reads of the store a shutdown waits for.
    work: EngineWork,
    /// Ends the wait; `None` for a state machine no node runs.
    closing: Option<Closing>,
}

impl InstallWait {
    pub(crate) fn new(
        engine: &Arc<StorageEngine>,
        work: EngineWork,
        closing: Option<Closing>,
    ) -> Self {
        Self {
            engine: Arc::downgrade(engine),
            work,
            closing,
        }
    }

    /// Wait until the store is taken to have room for `received`, which is
    /// handed back then. The wait asks the store once to give back what its
    /// log and memtables hold, looks again whenever room comes back, and
    /// holds neither the engine nor any lock meanwhile.
    ///
    /// # Errors
    ///
    /// The node shuts down ([`io::ErrorKind::Interrupted`]), or the store or
    /// the received copy cannot be read.
    pub(crate) async fn until_it_fits(&self, mut received: Staged) -> io::Result<Staged> {
        // Before the first look: room given back after it wakes the wait.
        // Admitted writes are no part of the estimate, and each look measures
        // the store's trees: none for a write that ends.
        let (changed, _watch) = self.watch(|change| change != RoomChange::Admission)?;
        let mut waiting = false;
        loop {
            let (engine, work) = (Weak::clone(&self.engine), self.work.start());
            let look = tokio::task::spawn_blocking(move || {
                // Locals drop in reverse: the engine before the guard.
                let _work = work;
                let engine = engine.upgrade().ok_or_else(shutting_down)?;
                let short = shortage(&engine, &mut received.store)?;
                Ok::<_, io::Error>((received, short))
            });
            let short;
            (received, short) = look
                .await
                .map_err(|e| io::Error::other(format!("snapshot room task: {e}")))??;
            let Some(short) = short else {
                if waiting {
                    tracing::info!("the store has room for the received snapshot");
                }
                return Ok(received);
            };
            if !waiting {
                waiting = true;
                self.waits(&short)?;
            }
            self.next(&changed).await?;
        }
    }

    /// Wait until what an attempt to install lacked is there: exactly that
    /// much on the endpoint that refused it, whoever gives it back, files or
    /// the admitted writes it was refused beside; or, when
    /// the disk itself was full, a reading of its free space made after the
    /// attempt. Holds what [`Self::until_it_fits`] holds: nothing.
    ///
    /// # Errors
    ///
    /// The node shuts down ([`io::ErrorKind::Interrupted`]).
    pub(crate) async fn until_over(&self, lack: &Lack) -> io::Result<()> {
        let disk = matches!(lack, Lack::Disk);
        let admissions = matches!(
            lack,
            Lack::Endpoint {
                beside: Some(_),
                ..
            }
        );
        let (changed, _watch) = self.watch(move |change| match change {
            RoomChange::DiskRead => true,
            RoomChange::Endpoint => !disk,
            RoomChange::Admission => admissions,
        })?;
        if disk {
            self.waits("the disk was full")?;
            self.next(&changed).await?;
        }
        let mut waiting = disk;
        loop {
            {
                let _work = self.work.start();
                let engine = self.engine.upgrade().ok_or_else(shutting_down)?;
                if lack.is_over(engine.space()) {
                    if waiting {
                        tracing::info!("the store has the room the install lacked");
                    }
                    return Ok(());
                }
            }
            if !waiting {
                waiting = true;
                self.waits(&match lack {
                    Lack::Endpoint {
                        footprint,
                        need,
                        beside,
                    } => short_of(footprint.id(), *need, Lack::room(footprint, *beside)),
                    Lack::Disk => "the disk is full".to_owned(),
                })?;
            }
            self.next(&changed).await?;
        }
    }

    /// Have each change of room `counts` names wake the wait while the watch
    /// is held.
    fn watch(
        &self,
        counts: impl Fn(RoomChange) -> bool + Send + Sync + 'static,
    ) -> io::Result<(Arc<tokio::sync::Notify>, RoomWatch)> {
        let _work = self.work.start();
        let engine = self.engine.upgrade().ok_or_else(shutting_down)?;
        let changed = Arc::new(tokio::sync::Notify::new());
        let watch = engine.footprints().watch_room({
            let changed = Arc::clone(&changed);
            move |change| {
                if counts(change) {
                    changed.notify_one();
                }
            }
        });
        Ok((changed, watch))
    }

    /// Say why the wait begins, and ask the store for what it can give back.
    fn waits(&self, short: &str) -> io::Result<()> {
        tracing::warn!(
            %short,
            "a received snapshot waits for room: \
             free space on the endpoint or raise its limit"
        );
        let _work = self.work.start();
        let engine = self.engine.upgrade().ok_or_else(shutting_down)?;
        engine.footprints().squeeze();
        #[cfg(any(test, feature = "test-faults"))]
        ROOM_WAITS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Until the room changes, or an error once the node shuts down.
    async fn next(&self, changed: &tokio::sync::Notify) -> io::Result<()> {
        tokio::select! {
            () = changed.notified() => Ok(()),
            () = self.closed() => Err(shutting_down()),
        }
    }

    /// Work a shutdown waits for: it writes beside the member's store.
    pub(crate) fn work(&self) -> EngineWorkGuard {
        self.work.start()
    }

    /// Until the node shuts down.
    pub(crate) async fn closed(&self) {
        match &self.closing {
            Some(closing) => closing.clone().closed().await,
            None => std::future::pending().await,
        }
    }
}
