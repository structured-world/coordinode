//! The build environment of an embedded database: index builds commit
//! through the database's write pipeline, so their pages and catalog moves
//! replicate like any other write, and read the field dictionary as it
//! stands when they run.

use std::sync::Arc;

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::txn::proposal::{ProposalIdGenerator, ProposalPipeline};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_query::index::{
    BuildEnvironment, IndexRegistry, TextIndexRegistry, VectorIndexRegistry,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};

use super::fields::FieldDictionary;

/// While a test sets it, no build can move its record or its index in the
/// catalog, for a reason another attempt meets too; statements commit as ever.
#[cfg(any(test, feature = "test-hooks"))]
pub static REFUSE_CATALOG_MOVES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// What a build of this database runs over.
pub(super) struct DatabaseBuilds {
    pub(super) engine: Arc<StorageEngine>,
    pub(super) oracle: Arc<TimestampOracle>,
    pub(super) pipeline: Arc<dyn ProposalPipeline>,
    pub(super) proposal_id_gen: Arc<ProposalIdGenerator>,
    pub(super) fields: Arc<FieldDictionary>,
    pub(super) registry: Arc<IndexRegistry>,
    pub(super) text_registry: Arc<TextIndexRegistry>,
    pub(super) vector_registry: Arc<VectorIndexRegistry>,
    pub(super) shard_id: u16,
}

impl DatabaseBuilds {
    /// Commit `txn` through the pipeline at the store's bookkeeping concern,
    /// whatever concern a session writes its own data at: no answer depends
    /// on one build step, and a step a crash takes is redone when the build
    /// resumes.
    fn commit(&self, txn: &mut Transaction<'_>) -> Result<(), CommitError> {
        let wc = self.engine.bookkeeping_concern();
        txn.commit(&CommitContext {
            write_concern: &wc,
            pipeline: Some(self.pipeline.as_ref()),
            id_gen: Some(&self.proposal_id_gen),
        })
        .map(|_| ())
    }
}

impl BuildEnvironment for DatabaseBuilds {
    fn engine(&self) -> &StorageEngine {
        &self.engine
    }

    fn oracle(&self) -> Option<&TimestampOracle> {
        Some(&self.oracle)
    }

    fn fields(&self) -> Result<FieldInterner, String> {
        self.fields.current().map_err(|e| e.to_string())
    }

    fn shard_id(&self) -> u16 {
        self.shard_id
    }

    fn registry(&self) -> &IndexRegistry {
        &self.registry
    }

    fn text_registry(&self) -> Option<&TextIndexRegistry> {
        Some(&self.text_registry)
    }

    fn vector_registry(&self) -> Option<&VectorIndexRegistry> {
        Some(&self.vector_registry)
    }

    fn commit_page(&self, txn: &mut Transaction<'_>) -> Result<(), CommitError> {
        self.commit(txn)
    }

    fn commit_catalog(&self, txn: &mut Transaction<'_>) -> Result<(), CommitError> {
        #[cfg(any(test, feature = "test-hooks"))]
        if REFUSE_CATALOG_MOVES.load(core::sync::atomic::Ordering::Acquire) {
            return Err(CommitError::InvariantRefused {
                reason: "the catalog takes no move of a build under test".into(),
            });
        }
        self.commit(txn)
    }

    fn statement_log(&self) -> Option<(&dyn ProposalPipeline, &ProposalIdGenerator)> {
        Some((self.pipeline.as_ref(), &self.proposal_id_gen))
    }
}
