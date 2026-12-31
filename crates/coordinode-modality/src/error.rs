//! Store-layer error type.
//!
//! [`StoreError`] is the unified error returned by every Layer 4 store
//! method. It wraps the underlying [`coordinode_storage::error::StorageError`]
//! verbatim so typed engine errors (capacity-exhausted, checksum
//! mismatch, …) propagate intact through the layers above. The
//! gRPC-layer mapping in `coordinode-server` drills into the wrapped
//! variant to surface the correct status code.
//!
//! Non-storage variants cover decode failures (a corrupted MessagePack
//! value, a stale key encoding from a pre-migration era, …) and
//! invariant violations the store layer enforces above the engine
//! (e.g. a `put_label` whose `Label::name` does not match the key).

use coordinode_storage::error::StorageError;
use thiserror::Error;

/// Errors returned by Layer 4 store operations.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Underlying storage engine error. Preserved verbatim — capacity
    /// exhaustion, page checksum mismatch, and other typed variants
    /// flow through without lossy stringification.
    #[error(transparent)]
    Storage(#[from] StorageError),

    /// Stored bytes do not decode into the expected typed value
    /// (corruption, format-version skew, or a write that bypassed the
    /// typed store API).
    #[error("decode failure for {kind}: {message}")]
    Decode {
        /// Kind of value being decoded (e.g. `"label schema"`,
        /// `"blob chunk"`, `"index entry"`).
        kind: &'static str,
        /// Underlying decode-error description.
        message: String,
    },

    /// Caller violated a store-level invariant (e.g. mismatched name
    /// fields, attempt to overwrite an immutable revision). These are
    /// programmer errors, not storage failures.
    #[error("invariant violation: {0}")]
    Invariant(String),

    /// An earlier change of what a type implies moved the carriers of this
    /// label and is concluded, and what it kept apart in the indexes is not
    /// folded back yet: a change moving them again waits for that.
    #[error("an earlier change moving the carriers of :{name} is not folded yet; retry once it is")]
    PartsNotFolded {
        /// The label.
        label: coordinode_core::schema::label_id::LabelId,
        /// Its name.
        name: String,
    },

    /// A value that cannot be a table key was given as one.
    #[error(
        "{0} cannot be a table key: a key is a boolean, integer, float, string, \
         timestamp or binary value"
    )]
    UnsupportedKey(&'static str),

    /// An index name another live index holds.
    #[error("an index named `{0}` already exists")]
    IndexNameTaken(String),

    /// The index catalog has no identity left to allocate.
    #[error(transparent)]
    IdentityExhausted(#[from] coordinode_core::index::identity::IdentityExhausted),

    /// The query reading the store spent its budget: memory, deadline or
    /// cancellation.
    #[error(transparent)]
    Budget(#[from] coordinode_core::budget::BudgetStop),

    /// Values an index cannot hold: an entry key longer than a key may be,
    /// or lists making too many entries. Nothing of the write was staged.
    #[error(transparent)]
    IndexEntry(#[from] coordinode_core::index::derive::EntryError),

    /// A vector index refused a vector its metric cannot evaluate; nothing
    /// was indexed.
    #[error(transparent)]
    VectorAdmission(#[from] coordinode_vector::hnsw::AdmissionError),

    /// A vector search could not evaluate its query or a candidate.
    #[error(transparent)]
    VectorSearch(#[from] coordinode_vector::hnsw::VectorSearchError),

    /// A blob could not be uploaded, published, released or read.
    #[error(transparent)]
    Blob(#[from] coordinode_storage::blob::BlobError),

    /// A retained system time asked for history that was never kept: what
    /// held then is unknown here, and is not answered from what holds now.
    #[error("history not retained: {what}")]
    HistoryUncovered {
        /// What was asked for, with the system time.
        what: String,
    },
}

// Convenience: `iter_guard.into_inner()?` inside store scan loops
// produces `lsm_tree::Error`. Route through [`StorageError`] so the
// rest of the chain (capacity-exhausted, checksum, …) still drills
// through correctly.
impl From<coordinode_core::index::derive::KeyTooLong> for StoreError {
    fn from(e: coordinode_core::index::derive::KeyTooLong) -> Self {
        Self::IndexEntry(e.into())
    }
}

impl From<coordinode_core::index::derive::FanOut> for StoreError {
    fn from(e: coordinode_core::index::derive::FanOut) -> Self {
        Self::IndexEntry(e.into())
    }
}

// A refused name keeps the storage layer's variant, whoever refuses it.
impl From<coordinode_core::graph::intern::DictionaryError> for StoreError {
    fn from(e: coordinode_core::graph::intern::DictionaryError) -> Self {
        Self::Storage(e.into())
    }
}

impl From<lsm_tree::Error> for StoreError {
    fn from(e: lsm_tree::Error) -> Self {
        StoreError::Storage(StorageError::from(e))
    }
}

/// Convenient alias for the common store-method return type.
pub type StoreResult<T> = Result<T, StoreError>;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
