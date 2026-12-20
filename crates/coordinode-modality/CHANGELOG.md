# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(storage)* hold node copies to a bounded working set
- *(modality)* apply a supplied temporal timeline plan atomically
- *(query)* move a temporal type's history on a layout change
- *(query)* ALTER LABEL SET history.layout
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(modality)* read a temporal node's timeline and the end of its state
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(query)* repair duplicates in the name of the build's issuer
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(storage)* project committed units into logical change events
- *(storage)* seal the change-feed context at the writers
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(modality)* assert temporal node versions in their history
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background
- *(embed)* replicated embedded database behind a feature
- *(index)* maintain and provision the built-in label lookup
- *(index)* label posting codec and lookup catalog record
- *(index)* carry index copy proofs through transfers
- *(index)* guard each local index copy before it serves
- *(storage)* store index generations under local installations
- *(index)* check B-tree indexes against their records and repair them
- *(storage)* keep exact edge cardinality counts at commit
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build
- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- *(vector)* remove nodes and reuse their slots beside live search
- *(modality)* insert vectors under the shared index lock
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(query)* let the caller bound the wait for a building vector index
- *(txn)* protect a MERGE that acted on an absence it observed
- *(txn)* writers state what their result depends on
- *(vector)* drain writes into an index while it builds
- *(query)* DROP TABLE for the relational TABLE modality
- *(session)* keyset-resumable server-side cursor
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(storage)* batched multi_get for known-key sets
- *(modality)* DROP INDEX clears the index keyspace with one range tombstone
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(modality)* add snapshot-aware EdgeStore::get_props_snapshot
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(spatial)* S2 geometry for WGS-84, Hilbert for Cartesian-2D
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(modality)* VectorStore::knn_search_with_mode for exact path
- *(modality,timeseries)* G103 sub-system #3 — bitemporal __ingestion_ts__ axis
- *(modality,timeseries)* G103 sub-system #4 — overflow compactor primitives
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality/timeseries)* reopen_bucket + late-write flow test
- *(modality)* temporal edge methods (ADR-027)
- *(modality)* add SpatialStore + LocalSpatialStore
- *(modality)* add TimeSeriesStore + LocalTimeSeriesStore
- *(modality)* add VectorStore + LocalVectorStore
- *(modality)* add DocumentStore + LocalDocumentStore (ADR-015)
- *(modality)* add EdgeStore + LocalEdgeStore (non-temporal)
- *(modality)* add NodeStore + LocalNodeStore (temporal-aware)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(storage)* resolve intra-doc links to their owning type
- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- *(modality)* fix a broken link in the blob store docs
- point contributors at the organisation CLA
- drop internal ids from core, modality, site theme and examples
- *(modality)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
- *(license)* apache-2.0 for driver and proto
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(modality)* 100% method doctest coverage + remaining bench groups
- *(modality)* # Examples doctest on every non-trivial public method
- *(modality)* README + doctests + concurrency tests + benches
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting

### Fixed

- *(ci)* bring the side lockfiles along and wait for a held copy book
- *(query)* move an index build on the records as read
- *(modality)* build an allocation on the allocator as read
- *(modality)* serve a temporal node copy for its own revision
- *(storage)* run a copy count without timers or tree passes
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them
- *(storage)* scope label schema claims by namespace
- *(document)* refuse a nested write its path cannot take
- *(storage)* keep the published conditions to a caller's version
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* date a definition of unknown commit once per group
- *(storage)* keep each record's revision through rewrites
- *(storage)* bind every node change's labels and type interpretation
- *(storage)* route a node's later change by the labels its earlier left
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* hold a table operation whole against a checkpoint
- *(query)* charge evaluator memory before it is held
- *(query)* charge every tuple expansion of index checks and conflicts
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* read a check's reason stored as bytes as the record does
- *(index)* check every field of an integrity record read for its state
- *(index)* charge unique claims and checks for as long as they live
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(index)* keep a value's ownership revision while it is held
- *(index)* claim a unique value across the parts of a change
- *(index)* place every changed label and conclude the record read
- *(index)* bind a text read to the interpretation its index holds
- *(index)* reap expired members kept in selection parts
- *(schema)* bind a label's first use through the ordered log
- *(storage)* answer a blob write only once it is durable
- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(storage)* fold node deltas into a whole write of the same node
- *(reads)* reuse the statement schema view
- *(query)* search temporal labels at their valid state
- *(storage)* hide rows a transaction deleted from its scans
- *(modality)* refuse an unresolved temporal edge type on every write
- refuse to open over unreadable index and consensus state
- *(index)* refuse to open over an index catalog record it cannot read
- *(schema)* read a schema's pointer and body from one snapshot
- *(restore)* [**breaking**] keep every NodeId, refuse issued ones, restore schema and indexes
- *(query)* finish a vector build under writes that never pause
- *(vector)* build indexes from a tap of applied writes
- *(deps)* require the lsm-tree release the code needs
- *(storage)* never let the watermark pass a snapshot just handed out
- *(storage)* keep adjacency operands in the order they were staged
- *(ci)* teach the changelog splitter the current heading layout
- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(modality/spatial)* real curve windowing in scan_within_bbox
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(storage)* probe an empty write buffer without a key copy
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor
- *(cdc)* select each unit once for every reader of an interest
- *(cdc)* decode each log entry once for every change-feed reader
- *(index)* refresh the integrity view without reading the evidence
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* look the keys of a correlated index join up in batches
- *(index)* check every generation in one sorted pass
- *(schema)* prove a package's labels in one certification
- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write
- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(query)* write a top-level SET as a property delta
- *(storage)* borrow node bytes during decode
- *(txn)* decide a live endpoint without reading its record
- *(storage)* let a counter chain fold before its base is known
- *(txn)* coalesce counter deltas per key in the transaction buffer
- *(stats)* incremental node/label counters replace the statistics scan
- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix
- *(modality/spatial)* G101 infrastructure — adaptive bailout disabled pending upstream lsm-tree seek primitive
- *(modality/spatial)* Z-curve subrange decomposition (G101)

### Refactored

- *(modality)* pass a temporal version's record and bounds together
- *(storage)* keep history block bounds internal
- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine
- *(txn)* install a commit's protections in one place
- extract unit tests into sibling test files
- *(modality)* split blob data plane from metadata plane
- *(modality)* thread Transaction through spatial, blob, time-series stores
- *(query)* own encrypted-index metadata in a typed store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(modality)* own index definitions in the index store
- thread storage transaction through stores
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)

### Testing

- *(modality)* look at the copy count and ask for it under one hold
- *(modality)* wait for the copy count without asking for another
- *(modality)* history reads from cold and refuses damaged bases
- *(modality)* a history move survives a stop around its commit
- *(modality)* a plan refused for memory publishes nothing
- *(modality)* read the change feed's memory where its units are built
- *(index)* pass over a catalog of unrelated definitions in a small budget
- *(index)* state what the shape agreement test catches
- *(index)* fail the shape agreement test on a variant it lacks
- *(index)* leaving a unique value too long to hold writes nothing
- *(index)* a fold never brings back a posting a writer removed
- *(storage,modality)* G101 audit close — range_scan API + CRS dispatch + stronger exclusion
- *(modality,storage)* reduce proptest cases for faster regression runs
- *(modality)* proptest harness + remaining edge cases + docs hygiene
- *(modality)* contract clarifications + cross-store integration
- *(modality/edge)* concurrency stress on adjacency merge operators
- *(modality)* edge-case coverage for Blob/Index/Vector stores
- *(modality/document)* edge-case coverage for all 7 DocDelta variants

### Revert

- move per-label vector shard routing out of CE
- *(modality/spatial)* G101 reverted — naive decomposition regressed bench

### Wip

- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.15.0 - 2026-12-17

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool

## v0.14.0 - 2026-12-13

### Added

- *(storage)* hold node copies to a bounded working set
- *(modality)* apply a supplied temporal timeline plan atomically
- *(query)* move a temporal type's history on a layout change
- *(query)* ALTER LABEL SET history.layout
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(modality)* read a temporal node's timeline and the end of its state
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks

### Fixed

- *(ci)* bring the side lockfiles along and wait for a held copy book
- *(query)* move an index build on the records as read
- *(modality)* build an allocation on the allocator as read
- *(modality)* serve a temporal node copy for its own revision
- *(storage)* run a copy count without timers or tree passes
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them

### Performance

- *(storage)* probe an empty write buffer without a key copy
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor

### Refactored

- *(modality)* pass a temporal version's record and bounds together
- *(storage)* keep history block bounds internal

### Testing

- *(modality)* look at the copy count and ask for it under one hold
- *(modality)* wait for the copy count without asking for another
- *(modality)* history reads from cold and refuses damaged bases
- *(modality)* a history move survives a stop around its commit
- *(modality)* a plan refused for memory publishes nothing

## v0.13.0 - 2026-12-09

### Fixed

- *(storage)* scope label schema claims by namespace

## v0.11.0 - 2026-12-03

### Added

- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(query)* repair duplicates in the name of the build's issuer
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set

### Documentation

- *(storage)* resolve intra-doc links to their owning type
- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(document)* refuse a nested write its path cannot take
- *(storage)* keep the published conditions to a caller's version
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* date a definition of unknown commit once per group
- *(storage)* keep each record's revision through rewrites

### Performance

- *(cdc)* select each unit once for every reader of an interest
- *(cdc)* decode each log entry once for every change-feed reader

## v0.10.0 - 2026-11-19

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(storage)* project committed units into logical change events
- *(storage)* seal the change-feed context at the writers
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(modality)* assert temporal node versions in their history
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK

### Fixed

- *(storage)* bind every node change's labels and type interpretation
- *(storage)* route a node's later change by the labels its earlier left
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* hold a table operation whole against a checkpoint
- *(query)* charge evaluator memory before it is held
- *(query)* charge every tuple expansion of index checks and conflicts
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* read a check's reason stored as bytes as the record does
- *(index)* check every field of an integrity record read for its state
- *(index)* charge unique claims and checks for as long as they live
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(index)* keep a value's ownership revision while it is held
- *(index)* claim a unique value across the parts of a change
- *(index)* place every changed label and conclude the record read
- *(index)* bind a text read to the interpretation its index holds
- *(index)* reap expired members kept in selection parts
- *(schema)* bind a label's first use through the ordered log

### Performance

- *(index)* refresh the integrity view without reading the evidence
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* look the keys of a correlated index join up in batches

### Testing

- *(modality)* read the change feed's memory where its units are built
- *(index)* pass over a catalog of unrelated definitions in a small budget
- *(index)* state what the shape agreement test catches
- *(index)* fail the shape agreement test on a variant it lacks
- *(index)* leaving a unique value too long to hold writes nothing
- *(index)* a fold never brings back a posting a writer removed

### Wip

- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background

### Documentation

- *(modality)* fix a broken link in the blob store docs

### Fixed

- *(storage)* answer a blob write only once it is durable

### Performance

- *(index)* check every generation in one sorted pass
- *(schema)* prove a package's labels in one certification

## v0.7.3 - 2026-10-18

### Added

- *(embed)* replicated embedded database behind a feature

### Performance

- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write

## v0.7.1 - 2026-10-13

### Added

- *(index)* maintain and provision the built-in label lookup
- *(index)* label posting codec and lookup catalog record
- *(index)* carry index copy proofs through transfers
- *(index)* guard each local index copy before it serves
- *(storage)* store index generations under local installations
- *(index)* check B-tree indexes against their records and repair them
- *(storage)* keep exact edge cardinality counts at commit
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build

### Fixed

- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(storage)* fold node deltas into a whole write of the same node
- *(reads)* reuse the statement schema view
- *(query)* search temporal labels at their valid state
- *(storage)* hide rows a transaction deleted from its scans
- *(modality)* refuse an unresolved temporal edge type on every write
- refuse to open over unreadable index and consensus state
- *(index)* refuse to open over an index catalog record it cannot read

### Performance

- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(query)* write a top-level SET as a property delta
- *(storage)* borrow node bytes during decode

## v0.7.0 - 2026-10-06

### Added

- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- *(vector)* remove nodes and reuse their slots beside live search
- *(modality)* insert vectors under the shared index lock
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(query)* let the caller bound the wait for a building vector index

### Documentation

- drop internal ids from core, modality, site theme and examples
- *(modality)* drop internal ids and document paths

### Fixed

- *(schema)* read a schema's pointer and body from one snapshot
- *(restore)* [**breaking**] keep every NodeId, refuse issued ones, restore schema and indexes
- *(query)* finish a vector build under writes that never pause
- *(vector)* build indexes from a tap of applied writes
- *(deps)* require the lsm-tree release the code needs

### Refactored

- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine

## v0.6.0 - 2026-09-23

### Added

- *(txn)* protect a MERGE that acted on an absence it observed
- *(txn)* writers state what their result depends on

### Documentation

- fix broken links and stray tags in the API docs

### Fixed

- *(storage)* never let the watermark pass a snapshot just handed out
- *(storage)* keep adjacency operands in the order they were staged

### Performance

- *(txn)* decide a live endpoint without reading its record
- *(storage)* let a counter chain fold before its base is known

### Refactored

- *(txn)* install a commit's protections in one place

## 0.5.7 - 2026-09-01

#### Added

- *(vector)* drain writes into an index while it builds

---

## 0.5.6 - 2026-09-01

#### Performance

- *(txn)* coalesce counter deltas per key in the transaction buffer
- *(stats)* incremental node/label counters replace the statistics scan

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(query)* DROP TABLE for the relational TABLE modality
- *(session)* keyset-resumable server-side cursor
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(storage)* batched multi_get for known-key sets
- *(modality)* DROP INDEX clears the index keyspace with one range tombstone
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(modality)* add snapshot-aware EdgeStore::get_props_snapshot
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(spatial)* S2 geometry for WGS-84, Hilbert for Cartesian-2D
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(modality)* VectorStore::knn_search_with_mode for exact path
- *(modality,timeseries)* G103 sub-system #3 - bitemporal __ingestion_ts__ axis
- *(modality,timeseries)* G103 sub-system #4 - overflow compactor primitives
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality/timeseries)* reopen_bucket + late-write flow test
- *(modality)* temporal edge methods (ADR-027)
- *(modality)* add SpatialStore + LocalSpatialStore
- *(modality)* add TimeSeriesStore + LocalTimeSeriesStore
- *(modality)* add VectorStore + LocalVectorStore
- *(modality)* add DocumentStore + LocalDocumentStore (ADR-015)
- *(modality)* add EdgeStore + LocalEdgeStore (non-temporal)
- *(modality)* add NodeStore + LocalNodeStore (temporal-aware)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores

#### Documentation

- *(modality)* 100% method doctest coverage + remaining bench groups
- *(modality)* # Examples doctest on every non-trivial public method
- *(modality)* README + doctests + concurrency tests + benches

#### Fixed

- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(modality/spatial)* real curve windowing in scan_within_bbox

#### Performance

- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix
- *(modality/spatial)* G101 infrastructure - adaptive bailout disabled pending upstream lsm-tree seek primitive
- *(modality/spatial)* Z-curve subrange decomposition (G101)

#### Refactored

- extract unit tests into sibling test files
- *(modality)* split blob data plane from metadata plane
- *(modality)* thread Transaction through spatial, blob, time-series stores
- *(query)* own encrypted-index metadata in a typed store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(modality)* own index definitions in the index store
- thread storage transaction through stores
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)

#### Testing

- *(storage,modality)* G101 audit close - range_scan API + CRS dispatch + stronger exclusion
- *(modality,storage)* reduce proptest cases for faster regression runs
- *(modality)* proptest harness + remaining edge cases + docs hygiene
- *(modality)* contract clarifications + cross-store integration
- *(modality/edge)* concurrency stress on adjacency merge operators
- *(modality)* edge-case coverage for Blob/Index/Vector stores
- *(modality/document)* edge-case coverage for all 7 DocDelta variants

#### Revert

- move per-label vector shard routing out of CE
- *(modality/spatial)* G101 reverted - naive decomposition regressed bench

---

## 0.5.0 - 2026-06-27

#### Added

- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(storage)* batched multi_get for known-key sets
- *(modality)* DROP INDEX clears the index keyspace with one range tombstone
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(modality)* add snapshot-aware EdgeStore::get_props_snapshot
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(spatial)* S2 geometry for WGS-84, Hilbert for Cartesian-2D
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(modality)* VectorStore::knn_search_with_mode for exact path
- *(modality,timeseries)* G103 sub-system #3 - bitemporal __ingestion_ts__ axis
- *(modality,timeseries)* G103 sub-system #4 - overflow compactor primitives
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality/timeseries)* reopen_bucket + late-write flow test
- *(modality)* temporal edge methods (ADR-027)
- *(modality)* add SpatialStore + LocalSpatialStore
- *(modality)* add TimeSeriesStore + LocalTimeSeriesStore
- *(modality)* add VectorStore + LocalVectorStore
- *(modality)* add DocumentStore + LocalDocumentStore (ADR-015)
- *(modality)* add EdgeStore + LocalEdgeStore (non-temporal)
- *(modality)* add NodeStore + LocalNodeStore (temporal-aware)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores

#### Documentation

- *(modality)* 100% method doctest coverage + remaining bench groups
- *(modality)* # Examples doctest on every non-trivial public method
- *(modality)* README + doctests + concurrency tests + benches

#### Fixed

- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(modality/spatial)* real curve windowing in scan_within_bbox

#### Performance

- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix
- *(modality/spatial)* G101 infrastructure - adaptive bailout disabled pending upstream lsm-tree seek primitive
- *(modality/spatial)* Z-curve subrange decomposition (G101)

#### Refactored

- extract unit tests into sibling test files
- *(modality)* split blob data plane from metadata plane
- *(modality)* thread Transaction through spatial, blob, time-series stores
- *(query)* own encrypted-index metadata in a typed store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(modality)* own index definitions in the index store
- thread storage transaction through stores
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)

#### Testing

- *(storage,modality)* G101 audit close - range_scan API + CRS dispatch + stronger exclusion
- *(modality,storage)* reduce proptest cases for faster regression runs
- *(modality)* proptest harness + remaining edge cases + docs hygiene
- *(modality)* contract clarifications + cross-store integration
- *(modality/edge)* concurrency stress on adjacency merge operators
- *(modality)* edge-case coverage for Blob/Index/Vector stores
- *(modality/document)* edge-case coverage for all 7 DocDelta variants

#### Revert

- move per-label vector shard routing out of CE
- *(modality/spatial)* G101 reverted - naive decomposition regressed bench
