//! TextService gRPC implementation.
//!
//! Provides full-text search over tantivy-indexed text properties.
//! Searches all text-indexed properties for the requested label, merges
//! results by node_id (keeping the highest BM25 score across properties),
//! and returns scored results with optional HTML-highlighted snippets.
//!
//! # Cluster notes
//! TextIndex is per-shard/per-node in both CE and EE. In CE 3-node HA,
//! each node has an independent tantivy index for its local data.
//! In EE, scatter-gather across shards is handled by the EE coordinator.
//! This service operates on the local node's index only — correct for CE.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use tonic::{Request, Response, Status};

use coordinode_embed::Database;
use coordinode_search::tantivy::HighlightedResult;
use coordinode_search::tantivy::multi_lang::TextRequest;
use coordinode_search::tantivy::pending::Matches;
use coordinode_search::tantivy::ranked::best_first;

use crate::proto::query;

/// Default result limit when the request specifies `limit = 0`.
const DEFAULT_TEXT_LIMIT: usize = 10;
/// Hard cap to prevent runaway queries regardless of request limit.
const MAX_TEXT_LIMIT: usize = 1000;

pub struct TextServiceImpl {
    /// The database of the namespace each call names.
    databases: super::namespace::Databases,
}

impl TextServiceImpl {
    /// A service answering from `database`'s deployment, each call in the
    /// namespace it names.
    pub fn new(database: Arc<RwLock<Database>>) -> Self {
        Self::serving(super::namespace::Databases::of(database))
    }

    /// A service answering from `databases`, each call in the namespace it
    /// names.
    pub fn serving(databases: super::namespace::Databases) -> Self {
        Self { databases }
    }

    /// The database a test's calls reach, for the test to read and write
    /// beside the service.
    #[cfg(test)]
    pub(crate) fn database(&self) -> &Arc<RwLock<Database>> {
        self.databases.served_primary()
    }
}

/// Prepare a tantivy query string.
///
/// Currently a pass-through: fuzzy expansion is handled at the QueryParser level
/// via `set_field_fuzzy` in `search_with_highlights_fuzzy`, NOT by appending `~1`
/// to query terms. tantivy's `term~N` syntax is PHRASE SLOP (for `"phrase"~N`),
/// not term fuzzy — appending `~1` to bare terms would be silently misinterpreted.
fn prepare_query(query: &str, _fuzzy: bool) -> String {
    query.to_string()
}

#[tonic::async_trait]
impl query::text_service_server::TextService for TextServiceImpl {
    async fn text_search(
        &self,
        request: Request<query::TextSearchRequest>,
    ) -> Result<Response<query::TextSearchResponse>, Status> {
        // The registry's search reads the namespace's indexes and returns
        // what they hold: the caller is admitted to read it first.
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let req = request.into_inner();

        if req.label.is_empty() {
            return Err(Status::invalid_argument("label is required"));
        }
        if req.query.is_empty() {
            return Err(Status::invalid_argument("query is required"));
        }

        let limit = match req.limit as usize {
            0 => DEFAULT_TEXT_LIMIT,
            n if n > MAX_TEXT_LIMIT => MAX_TEXT_LIMIT,
            n => n,
        };

        super::blocking(|| Self::search(&database, &req, limit))
    }
}

impl TextServiceImpl {
    /// Search the label's text indexes in `database` for `req`, keeping
    /// `limit` results.
    fn search(
        database: &RwLock<Database>,
        req: &query::TextSearchRequest,
        limit: usize,
    ) -> Result<Response<query::TextSearchResponse>, Status> {
        let db = database.read();

        let registry = db.text_index_registry();

        // Collect all text-indexed properties for the label.
        // Each IndexDefinition covers one canonical (label, property) entry.
        let indexed_properties: Vec<String> = registry
            .definitions()
            .into_iter()
            .filter(|d| d.label == req.label)
            .flat_map(|d| d.descriptor.properties)
            .collect();

        if indexed_properties.is_empty() {
            // No text index for this label — return empty results.
            // Mirrors graceful degradation of text_match() in the Cypher executor.
            tracing::debug!(
                label = %req.label,
                "text_search: no text index registered for label"
            );
            return Ok(Response::new(query::TextSearchResponse { results: vec![] }));
        }

        let effective_query = prepare_query(&req.query, req.fuzzy);

        // node_id → its best match across the searched properties. `limit`
        // of each property are enough: a node missing from the list of the
        // property it scores best in has `limit` nodes before it there, and
        // those rank before it in the merged list as well.
        let mut best: HashMap<u64, HighlightedResult> = HashMap::new();

        // Search path selection:
        //
        // A. Non-fuzzy + default language → the index's language pipeline
        //    (stemming at query time matches index time), with snippets.
        //
        // B. Fuzzy → QueryParser with Levenshtein-1 expansion of every term
        //    (`set_field_fuzzy`, not `~1`, which is phrase slop). The parser
        //    uses the schema-level "none" tokenizer, so for stemmed languages
        //    the typo must be within edit-1 of the stemmed term.
        //
        // C. Explicit language (non-fuzzy) → that language's pipeline; no
        //    snippets for an explicit-language search.
        let request = if req.fuzzy {
            TextRequest::Fuzzy {
                query: &effective_query,
                snippets: true,
            }
        } else if req.language.is_empty() {
            TextRequest::Terms {
                query: &effective_query,
                language: None,
                snippets: true,
            }
        } else {
            TextRequest::Terms {
                query: &effective_query,
                language: Some(&req.language),
                snippets: false,
            }
        };

        // Each index together with the committed writes it has not folded yet,
        // which are read from the store: nothing waits on the index. A node is
        // read once for all of them, so one whose word moves from one property
        // to another meanwhile is in the answer as one record of it stands.
        let found = db
            .text_search_properties(
                &req.label,
                &indexed_properties,
                request,
                Matches::Top(limit),
            )
            // One mapping for every service: an index not ready is a
            // transient refusal with its reason and retry advice.
            .map_err(super::cypher::db_error_to_status)?;
        // A property whose index was dropped meanwhile answers with nothing.
        for r in found.into_iter().flatten().flatten() {
            match best.entry(r.node_id) {
                Entry::Occupied(mut held) if r.score > held.get().score => {
                    held.insert(r);
                }
                Entry::Occupied(_) => {}
                Entry::Vacant(free) => {
                    free.insert(r);
                }
            }
        }

        let mut results: Vec<HighlightedResult> = best.into_values().collect();
        results.sort_by(|a, b| best_first((a.score, a.node_id), (b.score, b.node_id)));
        results.truncate(limit);

        let proto_results = results
            .into_iter()
            .map(|r| query::TextResult {
                node_id: r.node_id,
                score: r.score,
                snippet: r.snippet_html,
            })
            .collect();

        Ok(Response::new(query::TextSearchResponse {
            results: proto_results,
        }))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
