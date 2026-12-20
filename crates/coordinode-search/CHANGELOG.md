# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(index)* answer a text search with its view's interpretation
- *(search)* keep both interpretations of a change in one text index
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(search)* run encrypted index searches within the statement budget
- *(search)* run text index searches against the statement budget
- *(storage)* R156 + R157 — multi-endpoint storage placement
- *(temporal)* bitemporal edge types with valid-time semantics
- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search
- *(search)* external CJK dictionary loading from filesystem (G014)
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- *(search)* state what settling a scope costs
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(license)* apache-2.0 for driver and proto
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting

### Fixed

- *(search)* never score what a text search leaves out
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(search)* keep a landed text commit when the reader lags
- *(search)* commit the scope epoch with the documents
- *(index)* bind text settling to one revision and one catalog state
- *(index)* bind a text read to the interpretation its index holds
- *(search)* keep text statistics to what readers see after a failed write
- *(search)* parse the documented text query language
- *(search)* highlight the words a fuzzy search matched
- *(search)* run a text prefix as a term range
- *(search)* refuse writes after a lost text-index writer
- *(search)* match every word a text prefix starts
- *(search)* carry no fictitious birth time in text documents
- *(query)* search temporal labels at their valid state
- *(search)* score full-text against the live documents only
- *(search)* answer unfolded writes exactly instead of waiting
- *(search)* maintain text indexes from committed writes
- *(storage)* never let the watermark pass a snapshot just handed out
- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(ci)* replace cargo test with nextest, fix CJK env var race
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(storage)* defer the log sync of volatile writes, not the write

### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(search)* thread Transaction through the SSE token index

### Testing

- *(search)* keep final statistics through segment merge and reopen
- *(search)* cover refused and zero birth-time reads
- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage

## v0.15.0 - 2026-12-18

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(index)* answer a text search with its view's interpretation
- *(search)* keep both interpretations of a change in one text index
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(search)* run encrypted index searches within the statement budget
- *(search)* run text index searches against the statement budget
- *(storage)* R156 + R157 — multi-endpoint storage placement
- *(temporal)* bitemporal edge types with valid-time semantics
- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search
- *(search)* external CJK dictionary loading from filesystem (G014)
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- *(search)* state what settling a scope costs
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(license)* apache-2.0 for driver and proto
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting

### Fixed

- *(search)* never score what a text search leaves out
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(search)* keep a landed text commit when the reader lags
- *(search)* commit the scope epoch with the documents
- *(index)* bind text settling to one revision and one catalog state
- *(index)* bind a text read to the interpretation its index holds
- *(search)* keep text statistics to what readers see after a failed write
- *(search)* parse the documented text query language
- *(search)* highlight the words a fuzzy search matched
- *(search)* run a text prefix as a term range
- *(search)* refuse writes after a lost text-index writer
- *(search)* match every word a text prefix starts
- *(search)* carry no fictitious birth time in text documents
- *(query)* search temporal labels at their valid state
- *(search)* score full-text against the live documents only
- *(search)* answer unfolded writes exactly instead of waiting
- *(search)* maintain text indexes from committed writes
- *(storage)* never let the watermark pass a snapshot just handed out
- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(ci)* replace cargo test with nextest, fix CJK env var race
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(storage)* defer the log sync of volatile writes, not the write

### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(search)* thread Transaction through the SSE token index

### Testing

- *(search)* keep final statistics through segment merge and reopen
- *(search)* cover refused and zero birth-time reads
- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage

## v0.11.0 - 2026-12-03

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

## v0.10.0 - 2026-11-19

### Added

- *(index)* answer a text search with its view's interpretation
- *(search)* keep both interpretations of a change in one text index
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK
- *(search)* state what settling a scope costs

### Fixed

- *(search)* never score what a text search leaves out
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(search)* keep a landed text commit when the reader lags
- *(search)* commit the scope epoch with the documents
- *(index)* bind text settling to one revision and one catalog state
- *(index)* bind a text read to the interpretation its index holds

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))

## v0.7.3 - 2026-10-18

### Performance

- *(storage)* defer the log sync of volatile writes, not the write

## v0.7.1 - 2026-10-13

### Added

- *(search)* run encrypted index searches within the statement budget
- *(search)* run text index searches against the statement budget

### Fixed

- *(search)* keep text statistics to what readers see after a failed write
- *(search)* parse the documented text query language
- *(search)* highlight the words a fuzzy search matched
- *(search)* run a text prefix as a term range
- *(search)* refuse writes after a lost text-index writer
- *(search)* match every word a text prefix starts
- *(search)* carry no fictitious birth time in text documents
- *(query)* search temporal labels at their valid state

### Testing

- *(search)* keep final statistics through segment merge and reopen
- *(search)* cover refused and zero birth-time reads

## v0.7.0 - 2026-10-06

### Documentation

- drop internal ids from search, replicate, swarm, wire and timeseries

### Fixed

- *(search)* score full-text against the live documents only
- *(search)* answer unfolded writes exactly instead of waiting
- *(search)* maintain text indexes from committed writes

## v0.6.0 - 2026-09-23

### Fixed

- *(storage)* never let the watermark pass a snapshot just handed out
- *(search)* index compound words in chinese text

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search
- *(search)* external CJK dictionary loading from filesystem (G014)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(ci)* replace cargo test with nextest, fix CJK env var race

#### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(search)* thread Transaction through the SSE token index

#### Testing

- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage

---

## 0.5.0 - 2026-06-27

#### Added

- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search
- *(search)* external CJK dictionary loading from filesystem (G014)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(ci)* replace cargo test with nextest, fix CJK env var race

#### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(search)* thread Transaction through the SSE token index

#### Testing

- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage

---

## 0.4.1 - 2026-04-18

#### Added

- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry

---

## 0.3.9 - 2026-04-13

#### Added

- *(text-search)* implement TextService gRPC with fuzzy + language-aware search

#### Testing

- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage
