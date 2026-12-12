//! The physical removal of dropped namespaces, on one thread of its own.
//!
//! A drop is done once the catalog says so; closing the namespace's trees
//! (which flushes and records a clean close) and removing its directories
//! follow behind it here. The drop's apply, a set's last holder and the
//! store's open only hand the work over: none of them waits for the files,
//! and a slow file system holds back neither compaction nor another
//! namespace's work. A removal still queued when the store closes is done
//! by the next open, which hands every dropped namespace's directories over
//! again.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lsm_tree::AnyTree;

use crate::engine::footprint::Footprints;
use crate::error::{StorageError, StorageResult};

/// A dropped namespace's work left to the reaper.
enum Job {
    /// Close `trees` and `tables`, then remove `dirs` once every one of
    /// them lets go.
    Close {
        trees: Vec<AnyTree>,
        #[cfg(feature = "columnar")]
        tables: Option<Arc<crate::columnar::ColumnarTableRegistry>>,
        dirs: Vec<PathBuf>,
    },
    /// Remove `dirs` once every one of `closing` lets go of them.
    Remove {
        closing: Vec<lsm_tree::TreeClose>,
        dirs: Vec<PathBuf>,
    },
    /// Stop: what is still queued is left for the next open.
    Stop,
}

/// What holds the reaper back while a test holds it, inside its work.
#[cfg(any(test, feature = "test-faults"))]
type Hold = Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>;

/// Set by a test to have the next reaper started begin held, so what a
/// store's open hands over stays until the test lets it go. Taken by that
/// reaper: later ones start free.
#[cfg(test)]
pub(crate) static START_HELD: AtomicBool = AtomicBool::new(false);

/// The thread removing dropped namespaces; dropping it stops the thread.
pub(crate) struct Reaper {
    sender: flume::Sender<Job>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    #[cfg(any(test, feature = "test-faults"))]
    hold: Hold,
    /// The jobs handed over so far, for tests of what is handed over.
    #[cfg(test)]
    handed: AtomicUsize,
}

impl Reaper {
    /// Start the thread; the files it removes are released from
    /// `footprints` once they are gone.
    ///
    /// # Errors
    ///
    /// The thread cannot be started.
    pub(crate) fn start(footprints: Footprints) -> StorageResult<Self> {
        // Unbounded: a drop never waits for room, and each namespace is
        // dropped once, so the queue holds at most one job per drop.
        let (sender, jobs) = flume::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        #[cfg(any(test, feature = "test-faults"))]
        let hold: Hold = Arc::default();
        #[cfg(test)]
        {
            *hold.0.lock() = START_HELD.swap(false, Ordering::AcqRel);
        }
        let thread = {
            let stop = Arc::clone(&stop);
            let sender = sender.clone();
            #[cfg(any(test, feature = "test-faults"))]
            let hold = Arc::clone(&hold);
            std::thread::Builder::new()
                .name("coord-namespace-reaper".into())
                .spawn(move || {
                    while let Ok(job) = jobs.recv() {
                        #[cfg(any(test, feature = "test-faults"))]
                        {
                            let (held, released) = &*hold;
                            let mut held = held.lock();
                            while *held && !stop.load(Ordering::Acquire) {
                                released.wait(&mut held);
                            }
                        }
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        match job {
                            Job::Stop => return,
                            Job::Close {
                                trees,
                                #[cfg(feature = "columnar")]
                                tables,
                                dirs,
                            } => {
                                #[cfg_attr(not(feature = "columnar"), expect(unused_mut))]
                                let mut closing: Vec<
                                    lsm_tree::TreeClose,
                                > = trees.into_iter().map(AnyTree::close).collect();
                                #[cfg(feature = "columnar")]
                                if let Some(tables) = tables {
                                    closing.extend(tables.close_all());
                                }
                                remove_once_closed(&sender, &footprints, closing, dirs);
                            }
                            Job::Remove { closing, dirs } => {
                                remove_once_closed(&sender, &footprints, closing, dirs);
                            }
                        }
                    }
                })
                .map_err(|e| StorageError::InvalidConfig(format!("namespace reaper spawn: {e}")))?
        };
        Ok(Self {
            sender,
            stop,
            thread: Some(thread),
            #[cfg(any(test, feature = "test-faults"))]
            hold,
            #[cfg(test)]
            handed: AtomicUsize::new(0),
        })
    }

    /// The jobs handed over so far.
    #[cfg(test)]
    pub(crate) fn handed(&self) -> usize {
        self.handed.load(Ordering::Acquire)
    }

    /// Close `trees` and `tables`, a dropped namespace's, and remove `dirs`
    /// once they let go, behind the caller.
    pub(crate) fn close(
        &self,
        trees: Vec<AnyTree>,
        #[cfg(feature = "columnar")] tables: Option<Arc<crate::columnar::ColumnarTableRegistry>>,
        dirs: Vec<PathBuf>,
    ) {
        self.hand_over(Job::Close {
            trees,
            #[cfg(feature = "columnar")]
            tables,
            dirs,
        });
    }

    /// Remove `dirs`, a dropped namespace's, once every one of `closing`
    /// lets go of them, behind the caller.
    pub(crate) fn remove_once_closed(&self, closing: Vec<lsm_tree::TreeClose>, dirs: Vec<PathBuf>) {
        self.hand_over(Job::Remove { closing, dirs });
    }

    fn hand_over(&self, job: Job) {
        #[cfg(test)]
        self.handed.fetch_add(1, Ordering::AcqRel);
        if self.sender.send(job).is_err() {
            // The thread is gone with the store: the next open removes it.
            tracing::warn!("a dropped namespace's removal is left for the next open");
        }
    }

    /// Hold the reaper inside its work while `held`.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn hold(&self, held: bool) {
        let (flag, released) = &*self.hold;
        *flag.lock() = held;
        released.notify_all();
    }
}

impl Drop for Reaper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Under the hold's own lock: a thread that saw it held and the
        // stop unset before this is already waiting, and is woken.
        #[cfg(any(test, feature = "test-faults"))]
        self.hold(false);
        // Wakes a thread waiting for its next job; one inside its work sees
        // the flag before the next.
        let _ = self.sender.send(Job::Stop);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the namespace reaper panicked");
        }
    }
}

/// Remove `dirs` now when nothing of `closing` is left, or once the last of
/// it lets go: the last tree to close hands the removal back to the reaper,
/// whose thread its callback may not be.
fn remove_once_closed(
    sender: &flume::Sender<Job>,
    footprints: &Footprints,
    closing: Vec<lsm_tree::TreeClose>,
    dirs: Vec<PathBuf>,
) {
    if closing.is_empty() {
        crate::engine::core::remove_namespace_dirs(&dirs, footprints);
        return;
    }
    let left = Arc::new(AtomicUsize::new(closing.len()));
    let removal = Arc::new(parking_lot::Mutex::new(Some(dirs)));
    for tree in closing {
        let (left, removal, sender) = (Arc::clone(&left), Arc::clone(&removal), sender.clone());
        tree.on_closed(move || {
            // AcqRel: the closing that brings the count to zero sees every
            // other tree's closing before it hands the directories over.
            if left.fetch_sub(1, Ordering::AcqRel) == 1
                && let Some(dirs) = removal.lock().take()
            {
                // Refused only once the store is closed: the next open
                // removes them.
                let _ = sender.send(Job::Remove {
                    closing: Vec::new(),
                    dirs,
                });
            }
        });
    }
}
