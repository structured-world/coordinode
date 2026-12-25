//! Unified `read_consistency` knob.
//!
//! `read_consistency` governs **cross-modality snapshot alignment** — whether
//! graph, vector, full-text, document, and time-series reads inside a single
//! query resolve against the same HLC timestamp. Orthogonal to `read_concern`
//! (durability visibility, see `read_concern.rs`).
//!
//! Default selection rule:
//! - Query touches >1 modality → auto-promoted to `Snapshot`
//! - Single-modality query → stays `Current` (perf-first default)
//! - User hint `/*+ read_consistency('snapshot') */` or `/*+ read_consistency('exact') */`
//!   always overrides the auto-promotion.
//!
//! The per-modality `vector_consistency` flag remains as a narrower override:
//! if the user explicitly sets `vector_consistency`, the vector modality
//! follows that flag even when `read_consistency` says otherwise — all other
//! modalities still follow `read_consistency`.

/// Cross-modality read-consistency mode.
///
/// Maps 1:1 to the `read_consistency` session variable and the
/// `/*+ read_consistency('mode') */` per-query hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadConsistencyMode {
    /// The statement reads one view, the latest one nothing still landing can
    /// change under it, taken with no wait; also on a replicated member that
    /// knows no closed bound yet, where the aligned modes are not ready.
    /// Lowest latency.
    /// Default for single-modality reads (e.g. pure vector KNN, pure graph
    /// traversal).
    #[default]
    Current,

    /// All modalities resolve against the same HLC timestamp `T`, one every
    /// commit below is applied at (on a replicated member, its closed bound),
    /// chosen from what is published rather than waited for; HNSW search is
    /// post-filtered, tantivy reader is segment-filtered by `commit_ts ≤ T`.
    /// Auto-selected by the planner when a query touches >1 modality;
    /// user-selectable for any query.
    Snapshot,

    /// `Snapshot` semantics plus HNSW bypassed — vector search runs a
    /// brute-force scan with MVCC filter (100% recall, 10-100× slower).
    /// FTS and graph behave as in `Snapshot`. Use for audit /
    /// correctness-critical workloads.
    Exact,
}

impl ReadConsistencyMode {
    /// Parse from the string form used in `SET read_consistency = '...'`
    /// and `/*+ read_consistency('...') */`. Case-insensitive.
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "current" => Some(Self::Current),
            "snapshot" => Some(Self::Snapshot),
            "exact" => Some(Self::Exact),
            _ => None,
        }
    }

    /// Canonical string form for EXPLAIN output and error messages.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Snapshot => "snapshot",
            Self::Exact => "exact",
        }
    }

    /// Whether this mode needs the read's timestamp to be one every commit
    /// below is applied at, so every modality reads the same complete state.
    pub fn requires_aligned_view(&self) -> bool {
        matches!(self, Self::Snapshot | Self::Exact)
    }
}

impl std::fmt::Display for ReadConsistencyMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests;
