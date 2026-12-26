//! What catalog work one engine did while a test watched it: the catalog keys
//! it looked up, the ones its scans went over, and what its commits claimed.
//! Compiled for tests only.

use std::sync::Arc;

use coordinode_core::txn::invariant::Claim;
use parking_lot::Mutex;

use crate::engine::StorageIter;
use crate::engine::partition::Partition;

/// The catalog work done between [`StorageEngine::trace_catalog`] and
/// [`StorageEngine::take_catalog_trace`], by every thread of the engine.
///
/// [`StorageEngine::trace_catalog`]: crate::engine::core::StorageEngine::trace_catalog
/// [`StorageEngine::take_catalog_trace`]: crate::engine::core::StorageEngine::take_catalog_trace
#[derive(Debug, Default, Clone)]
pub struct CatalogWork {
    /// Each catalog key looked up, as often as it was. A definition is
    /// decoded from each lookup of its body.
    pub lookups: Vec<Vec<u8>>,
    /// The prefix of each catalog scan, with how many records it gave.
    pub scans: Vec<(Vec<u8>, usize)>,
    /// The claims of each commit that stated any, one entry per attempt
    /// whose claims were evaluated.
    pub commits: Vec<Vec<Claim>>,
}

/// Where an engine records its [`CatalogWork`], while it is asked to.
#[derive(Default)]
pub(crate) struct CatalogTrace(Arc<Mutex<Option<CatalogWork>>>);

impl CatalogTrace {
    pub(crate) fn start(&self) {
        *self.0.lock() = Some(CatalogWork::default());
    }

    pub(crate) fn take(&self) -> CatalogWork {
        self.0.lock().take().unwrap_or_default()
    }

    pub(crate) fn looked_up(&self, part: Partition, key: &[u8]) {
        if part == Partition::Schema
            && let Some(work) = self.0.lock().as_mut()
        {
            work.lookups.push(key.to_vec());
        }
    }

    pub(crate) fn claimed(&self, claims: &[Claim]) {
        if let Some(work) = self.0.lock().as_mut() {
            work.commits.push(claims.to_vec());
        }
    }

    /// `iter` over `prefix`, counting what it gives.
    pub(crate) fn scanned(&self, part: Partition, prefix: &[u8], iter: StorageIter) -> StorageIter {
        if part != Partition::Schema {
            return iter;
        }
        let at = {
            let mut work = self.0.lock();
            let Some(work) = work.as_mut() else {
                return iter;
            };
            work.scans.push((prefix.to_vec(), 0));
            work.scans.len() - 1
        };
        let trace = Arc::clone(&self.0);
        Box::new(iter.inspect(move |_| {
            // Taken meanwhile: the rest of the scan is outside the trace.
            if let Some(work) = trace.lock().as_mut()
                && let Some((_, given)) = work.scans.get_mut(at)
            {
                *given += 1;
            }
        }))
    }
}
