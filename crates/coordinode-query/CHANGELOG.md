# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Testing

- *(query)* look at the copy count and ask for it under one hold

## v0.16.0 - 2026-12-20

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(storage)* hold node copies to a bounded working set
- *(query)* move a temporal type's history on a layout change
- *(query)* ALTER LABEL SET history.layout
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline
- *(schema)* compare documents by content, declare unordered members
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(query)* native ACL statements
- *(embed)* principal sessions and grant changes, decided at apply
- *(namespace)* per-namespace data-block compression
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bind every client session to a named namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(replication)* route change events by implied labels
- *(storage)* seal the change-feed context at the writers
- *(storage)* bounded material fold in commit order
- *(replication)* typed causal bounds and receipts
- *(storage)* hold a temporal unique value per instant of valid time
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(index)* configure the pages of an implication change
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(query)* change a node's type with RETYPE NODE
- *(schema)* declare type, implied and auxiliary labels
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* judge, repair and drop columnar tables as partitions
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(raft)* send snapshots from pinned trees, compact on flush
- *(query)* log when an index check starts and how it ends
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background
- *(embed)* publish schema packages in one catalog commit
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature
- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* carry the peer's proof with a generation's history
- *(index)* carry index copy proofs through transfers
- *(index)* show this member's index copies
- *(index)* guard each local index copy before it serves
- *(storage)* store index generations under local installations
- *(query)* account procedure calls and node and document rewrites
- *(query)* account rank fusion and document scores
- *(search)* run encrypted index searches within the statement budget
- *(search)* run text index searches against the statement budget
- *(vector)* run index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* run per-row subqueries under a part of the budget
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge write operators to the statement budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(query)* refuse an unproved index read that would leave the budget
- *(query)* add a per-statement memory and time budget
- *(server)* serve index checks and rebuilds over gRPC
- *(cypher)* add REINDEX and index check procedures
- *(index)* check B-tree indexes against their records and repair them
- *(query)* count a label's nodes from its counter
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build
- *(schema)* admit index builds as inspectable operations
- *(index)* enforce unique values while an index builds
- *(index)* inspectable, tunable and fault-safe index builds
- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(cluster)* match group members by version and move a group by majority
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- *(query)* [**breaking**] procedure catalog with typed signatures
- *(embed)* run a TTL reap pass on demand
- *(vector)* remove nodes and reuse their slots beside live search
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(query)* let the caller bound the wait for a building vector index
- *(query)* a write reports the version it produced
- *(txn)* write a record only at the version it was read at
- *(txn)* decide the remaining condition classes and measure the guard
- *(txn)* protect a MERGE that acted on an absence it observed
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds
- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(txn+server)* write-set conflicts by default; machine-readable error reasons
- *(query)* SQL CREATE TABLE and DROP TABLE in the frontend
- *(storage)* journal STORAGE COLUMNAR writes to the retained oplog
- *(query)* SQL UPDATE and DELETE complete the CRUD surface
- *(query)* SQL frontend lowering SELECT and INSERT to the neutral IR
- *(query)* columnar table row writes and scan-back
- *(query)* primary-key identity and row inserts for relational tables
- *(query)* DROP TABLE for the relational TABLE modality
- *(query)* CREATE TABLE DDL for the relational TABLE modality
- *(query)* add QueryFrontend trait and route execution through it
- *(query)* parameter substitution on the neutral expression IR
- *(query)* neutral expression evaluator
- *(query)* lower Cypher expressions into the neutral IR
- *(query)* introduce language-neutral expression IR kernel
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* keyset-resumable server-side cursor
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* COUNT and COLLECT subquery expressions
- *(query)* emit push-down decision in EXPLAIN
- *(query)* support CALL { subquery }
- *(query)* support FOREACH update loop
- *(query)* support UNION and UNION ALL
- *(query)* add IS :: TYPE type predicate
- *(query)* =~ regex match operator
- *(query)* pattern comprehension with ctx-aware projection
- *(query)* list comprehension
- *(query)* route non-trivial pattern predicates through EXISTS
- *(query)* EXISTS { MATCH … } correlated subquery
- *(query)* list quantifier predicates all/any/none/single
- *(query)* reduce() list fold expression
- *(query)* Cypher list functions head, last, tail, range, isEmpty, keys
- *(query)* Cypher scalar functions
- *(query)* batch HNSW result hydration via multi_get
- *(storage)* batched multi_get for known-key sets
- *(query)* Cypher trigonometric functions
- *(query)* Cypher math functions
- *(query)* Cypher string functions
- *(query)* expose a vector-index-definition builder for extensions
- *(query)* capture a trailing extension clause on CREATE VECTOR INDEX
- *(query)* extension-op seam for engine extensions
- *(query)* route filtered vector search through the sharded layout
- *(query)* similarity-partitioned vector index layout in the registry
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(vector)* serving health + HLC freshness watermark for indexes
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(cypher)* bind a path for named single-relationship traversals
- *(cypher)* wire shortestPath() through grammar and planner
- *(query)* shortestPath returns a Path instead of a hop count
- *(query)* add Path value type and nodes/relationships/length
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(query)* HnswScan index access path executor
- *(planner)* maxsim_score top-k as a dedicated operator
- *(query)* maxsim_score scalar in cypher evaluator
- *(vector-index)* numeric range predicates in pushdown
- *(planner)* parse cc_score and dbsf_score
- *(executor)* convex-combination and dbsf score fusion
- *(planner)* fusion strategy enum on rank-fuse op
- *(planner)* build predicate from match+where for vector top-k
- *(vector-index)* dispatch to filtered hnsw search on acorn strategy
- *(executor)* predicate evaluator for vector top-k
- *(planner)* predicate descriptor on vector top-k
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(vector-index)* add IndexState enum with persisted state-only updates
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(vector)* C1 day 6 — HnswConfig::max_elements drives pre-allocation
- *(query/index)* list_index_definitions helper + registry::load_all migration
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* R156 + R157 — multi-endpoint storage placement
- *(temporal)* R172d — pattern predicate into temporal target
- *(temporal)* R172d initial slice — traversal into temporal target
- *(temporal)* R172c Phase 3c — DETACH/ATTACH on temporal nodes (partial)
- *(temporal)* R172c Phase 3b — nested PropertyPath / doc_* fns on temporal
- *(temporal)* R172c Phase 3 — REMOVE on temporal as close+open new version
- *(temporal)* R172c Phase 3 — DELETE on temporal as positive bitemporal fact
- *(storage)* R172c Phase 2 — temporal node SET close-current + open-new
- *(storage)* R172c Phase 1 — temporal node SET valid_to + valid_from immutability
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* expand BEFORE COMMIT firing to edge SET/MERGE/DELETE
- *(triggers)* BEFORE COMMIT firing on SET / DELETE / CREATE-edge
- *(triggers)* BEFORE COMMIT firing on node CREATE (R191 first cut)
- *(triggers)* validate body source at DDL time + WITH-passthrough coverage
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(cypher)* trigger DDL grammar + AST + parser + L1/L2 cycle tracking (R190 part 1)
- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext
- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(query)* hybrid_score() scoring helper (R-HYB2 part 1/3)
- *(query)* text_score() composition + guard against silent-0 on missing FT index
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* add MERGE ALL — Cartesian-product relationship upsert
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* implement pattern predicates in WHERE clause
- *(query)* implement type(r) and labels(n) scalar functions
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- *(query)* drop the type-keyed index reason from relabel
- point contributors at the organisation CLA
- state design reasons instead of citing other codebases
- *(query)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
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

- *(index)* register the definition stored now with its own version
- *(replication)* bind writes to definitions in force when the follower starts
- *(query)* look a table row up by its key on a cursor's first page
- *(query)* read a node by id on a cursor's first page
- *(query)* answer member introspection on the member asked
- *(storage)* keep a namespace's views clear of others' commits
- *(query)* move an index build on the records as read
- *(storage)* tell namespaces apart in commits in flight
- *(query)* protect only nodes a read for update read
- *(query)* protect every node a read for update yields
- *(query)* end a dropped namespace's builds as cancelled
- *(storage)* bind catalog changes to the namespaces they resolved
- *(query)* answer a dropped namespace's statements as unknown
- *(storage)* decide a dropped namespace's skip at its command
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them
- *(storage)* a commit without writes answers with what its view saw
- *(consistency)* a write's acknowledgement spends its statement time
- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it
- *(storage)* keep the published conditions to a caller's version
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* date a definition of unknown commit once per group
- *(storage)* keep each record's revision through rewrites
- *(embed)* refuse a readiness wait the clock cannot end
- *(embed)* decide a catalog statement by its own right
- *(query)* refuse AS OF times before the epoch or not yet reached
- *(storage)* bind every node change's labels and type interpretation
- *(query)* remove a relationship property on REMOVE
- *(storage)* keep the stamp a table creation got
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* end a checkpoint's journal copy at its pins
- *(storage)* hold a table operation whole against a checkpoint
- *(storage)* hold the table set still at a checkpoint's cut
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(query)* stop a build's owner under the table lock
- *(query)* a vector index is its build's from registration
- *(embed)* rebuild an index a build is filling instead of following a change
- *(query)* a cancelled vector build folds nothing further
- *(query)* tell carried columns from an aggregate named like one
- *(query)* bound a grouped entity's copy by its charge, unallocated
- *(query)* carry an entity grouped under two aliases once
- *(query)* charge a grouped entity's columns before copying them
- *(query)* keep a grouped node's properties through aggregation
- *(raft)* let an entry close the commits it carries
- *(query)* read only views every commit below is applied at
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(storage)* report a write of unknown outcome as such
- *(query)* charge every tuple expansion of index checks and conflicts
- *(query)* count deleted implied labels and allow redundant implications
- *(query)* refuse readers of an index still following a change
- *(query)* activate an implication change once search follows it
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* bound held memory in claim restating and the report queue
- *(index)* reserve room only for claims not held yet
- *(index)* keep a claim's charge only on what is kept
- *(index)* charge unique claims and checks for as long as they live
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* read a reconciliation page at one snapshot in every mode
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(index)* bind text interpretations to their installation
- *(index)* bind text settling to one revision and one catalog state
- *(index)* write text documents under the interpretation held
- *(index)* judge a label's carriers by the view's own catalog
- *(index)* bind a text read to the interpretation its index holds
- *(index)* refuse a change until the previous one is folded
- *(index)* reap expired members kept in selection parts
- *(schema)* bind a label's first use through the ordered log
- *(query)* defer only the retyped nodes' index entries in RETYPE
- *(query)* plan subqueries with the index access paths
- *(query)* keep rows without a vector in a vector ordering
- *(query)* order by variables the projection drops
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(query)* charge exact dedup memory before allocating it
- *(query)* [**breaking**] bound SQL without native helpers ([#72](https://github.com/structured-world/coordinode/pull/72))
- *(vector)* rank distances in a total order, ties by id
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(query)* drop an index report of damage that is already repaired
- *(query)* rescan when the history under a build's snapshot is released
- *(query)* rescan a vector build whose partition was replaced before its scan
- *(embed)* send a write to the leader before it runs elsewhere
- *(index)* never register an index dropped since its publication
- *(query)* answer that an object exists from durable records
- *(storage)* apply each recovered cache write once
- *(query)* report the outcome an index check recorded
- *(query)* register a vector index generation once
- *(query)* register a text index generation once
- *(query)* a label scan arms no use guard on the lookup's copy
- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(index)* stop a check whose generation the index left
- *(query)* refuse a duplicate trigger name as an existing object
- *(server)* carry a session cancel to the leader and charge merges
- *(index)* bind writes to a definition compaction has settled
- *(query)* never lift a failed index mark by touching the disk again
- *(query)* treat an index mark whose removal failed as unknown
- *(query)* decide index mark durability in the order of its removal
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(index)* check a unique entry's holder against its record
- *(query)* leave a build the member cannot take to the leader
- *(storage)* fold node deltas into a whole write of the same node
- *(reads)* reuse the statement schema view
- *(raft)* fence follower cuts with a closed bound
- *(query)* search temporal labels at their valid state
- *(embed)* fence the vector freshness watermark at a cut
- *(query)* end a vector build at its ready mark
- *(query)* mark a built vector index ready after its tail fold
- *(storage)* let a catalog change wait for admitted writers
- *(query)* keep the edge discriminator in the query fingerprint
- *(query)* stop and join index build executors when a database closes
- *(storage)* wait for every older transaction in an index build
- *(index)* refuse to open over an index catalog record it cannot read
- *(vector)* mark an index ready only at a build's handover
- *(index)* release the build config lock before backfilling
- *(search)* search a transaction's own uncommitted writes
- *(search)* answer unfolded writes exactly instead of waiting
- *(vector)* maintain vector indexes from committed writes
- *(search)* maintain text indexes from committed writes
- *(schema)* hold every uniqueness as a constraint owning its index
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(schema)* hold a strict temporal label's schema on every version
- *(query)* keep undeclared properties where reads find them
- *(query)* match and write every label of a node pattern
- *(query)* find an unlabelled temporal traversal target
- *(raft)* settle membership and shutdown under load
- *(query)* filter anonymous edges on inline properties
- *(query)* bind the TRANSFER EDGES edge variable during analysis
- *(query)* say why a temporal write is refused, without internal ids
- *(vector)* maintain replica indexes from applied entries
- *(query)* finish a vector build under writes that never pause
- *(vector)* offline an index whose build cannot start
- *(vector)* build indexes from a tap of applied writes
- *(query)* treat Windows and Unix source paths as one call site
- *(query)* answer a past timestamp only from history
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(storage)* keep adjacency operands in the order they were staged
- *(search)* index compound words in chinese text
- *(query)* create the edge of a path with anonymous nodes
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly
- *(vector)* give the index ownership of its background build
- *(query+server)* query faults answer INVALID_ARGUMENT; sort keys go flat
- *(query)* report a call to an unknown function
- *(query)* fail arithmetic that has no answer instead of guessing
- *(query)* persist SET on a relationship bound by MERGE
- *(query)* stop a path element borrowing the previous one's properties
- *(query)* search every relationship type in an untyped shortestPath
- *(query)* give path elements their properties in comprehensions
- *(query)* keep a computed grouping key through the projection
- *(query)* write relationship properties on SET r += and SET r =
- *(ci)* teach the changelog splitter the current heading layout
- *(query)* preserve edge whitespace in string literals
- *(query)* continue a later MATCH from an already-bound node
- *(query)* resolve inline node-property filters against outer bindings
- *(query)* default new HnswConfig fields in vector_registry
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(query/server)* preserve CapacityExhausted type through Cypher pipeline → gRPC
- *(storage)* R172b safe-reject for B-tree index scan + log HNSW snapshot gap
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(clippy)* resolve 11 warnings on Rust 1.95
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* implement percentileCont/percentileDisc with correct percentile arg
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops
- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(query)* skip Subtree removal when target_field already absent
- *(query)* short-circuit reap_label when Subtree target_field_id unresolved
- *(query)* log error when Subtree target_field_id unresolved
- *(query)* skip Subtree deletion when target_field_id unresolved
- *(query)* TTL scope=Subtree now deletes target_field, not anchor
- *(query)* store and check edge properties in MERGE relationship (G075)
- *(executor)* support MERGE relationship patterns (G069, G070, G072)
- *(query)* track OCC read-set in parallel traversal path (G067)
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker
- *(query)* classify keyset paging from the borrowed plan
- *(embed)* give a point slot only to one-equality reads
- *(embed)* reuse the optimized form of a cached point read
- *(query)* name projected columns once per statement
- *(query)* rewrite plan operators in place
- *(query)* pick an index and keep a lookup without copies
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor
- record each statement once, in the database's advisor
- *(storage)* keep a transaction's writes in key order
- *(index)* refresh the integrity view without reading the evidence
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* build only the node properties a statement reads
- *(query)* read a property column without allocating
- *(query)* read a node's schemas once per write
- *(query)* look the keys of a correlated index join up in batches
- *(query)* look a correlated index key up once per distinct key
- index partition trees by discriminant, share index definitions
- *(query)* hashed exact DISTINCT, grouping and UNION
- *(index)* project, checksum and bind index check passes
- *(storage)* flush columnar tables in the background
- *(index)* check every generation in one sorted pass
- *(schema)* prove a package's labels in one certification
- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write
- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(query)* pass over other labels' records by their labels
- *(query)* write a change carrying most of a record whole
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(query)* reap every TTL target in one read of the shard
- *(query)* write a top-level SET as a property delta
- *(storage)* borrow node bytes during decode
- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard
- *(stats)* incremental node/label counters replace the statistics scan
- *(query)* demote per-super-node traversal log to debug
- *(query)* dedup variable-length traversal target emission
- *(query)* index-scan a lifted correlated endpoint lookup
- *(traverse)* avoid per-edge row clone at the source frontier
- *(traverse)* skip write-buffer probe key when buffer is empty
- *(traverse)* drop per-read copy and pre-size fan-out buffer
- *(query)* expand each node once in variable-length traversal
- *(query)* faster hashing and frontier dedup on graph traversal
- *(query)* index point-lookup for correlated equality keys
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(query)* reuse adjacency key buffer in graph traversal hot path
- *(executor)* cache schema label per node per statement (R-API6)

### Refactored

- *(modality)* pass a temporal version's record and bounds together
- replace chrono with jiff
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(index)* open a reconciliation page by holding what it carries
- *(schema)* store canonical labels and judge RETYPE by its result
- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine
- *(query)* route remaining plan-build and tracking paths through the frontend
- *(query)* remove the cypher expression evaluator
- *(query)* neutralize graph-pattern AST in the logical layer
- *(query)* neutralize DDL clause descriptors
- *(query)* neutralize graph-mutation clause descriptors
- *(query)* neutralize SET/REMOVE items and MERGE NODES strategy
- *(query)* neutralize Sort items and remove dead cypher rewrite passes
- *(query)* neutralize the entire LogicalOp expression surface
- *(query)* predicate and inline-filter expressions use the neutral IR
- *(query)* UNWIND expression uses the neutral expression IR
- *(query)* LIMIT/SKIP counts use the neutral expression IR
- *(query)* extract scalar-function dispatch from arg evaluation
- *(query)* evaluate binary/unary ops on the neutral operator IR
- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(search)* thread Transaction through the SSE token index
- *(query)* split execute into commit and no-commit entry points
- *(query)* own encrypted-index metadata in a typed store
- *(query)* scan index backfill through the node store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(storage)* apply proposal mutations through the engine
- *(query)* read nodes through the node store in vector predicate
- *(modality)* own index definitions in the index store
- *(query)* type the parallel OCC read-set accumulator
- thread storage transaction through stores
- *(query)* route adjacency + schema access through typed Layer-5 helpers
- *(traverse)* batch frontier expansion behind one step
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(query/tests)* R166 migration — 4 query test files on dual-FS fixture
- *(core,query)* R165 last raw encoder — Mutation::delete_edge_props typed constructor
- *(query/tests)* migrate integration-test fixtures to LocalNodeStore
- *(query/tests)* R166 finish — ttl_reaper fixtures migrated to LocalNodeStore
- *(query/tests)* R166 test fixture migration to LocalNodeStore
- *(query/index/ops)* route through LocalIndexStore (R165 slice 12)
- *(query/runner)* typed edge-property delete + transfer/update migration (R165 slice 11)
- *(query/runner)* typed temporal edge-property helpers + 3 more sites (R165 slice 10)
- *(query/runner)* typed edge-property helpers + first EdgeStore sites (R165 slice 9)
- *(query/runner)* SET / REMOVE / schema-peek migration (R165 slice 8)
- *(query/runner)* delete redundant byte-CAS in execute_merge (R165 slice 6)
- *(query/runner)* DELETE + DETACH/ATTACH branching migration (R165 slice 7)
- *(query/runner)* temporal-node typed helpers + 4-block migration (R165 slice 5)
- *(query/runner)* typed node helpers + 7-site migration (R165 slice 4)
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(query/runner)* migrate label-index node-fetch loop to LocalNodeStore (R165 slice 3)
- *(query/ttl)* migrate ttl.rs node ops to LocalNodeStore (R165 slice)

### Testing

- *(query)* fold one past a whole chunk in the common gate's build case
- keep a small vector build and reinsert case in the common gate
- *(query)* give node copy tests a snapshot per read
- *(query)* a read-only flush answers with what its view saw
- *(query)* cancel a build only once it runs in the double-cancel test
- *(embed)* a stale certification executor changes nothing
- *(index)* measure the report queue's memory apart from its accounting
- *(index)* stop a fold at an exact step
- *(query)* tell a woken snapshot read from a timed-out one by margin
- *(query)* measure the distributed top-k merge
- *(index)* report the slowest recovery lookup
- *(query)* let the maintainer take a write after a rescanned build
- *(query)* wait for the build's snapshot, not a fixed sleep
- *(query)* run the N+1 window tests on given instants
- *(index)* exclude a copy a dead run left guarded from a capture
- *(index)* cover compound checks, deletes and check takeover
- *(index)* cover the edges of index copy transfer
- *(query)* fail every flush in the index mark fault tests
- *(storage)* prove a persist after a failed one keeps its write
- *(query)* bound the repairs a backfill page may make
- *(schema)* cover type definitions and repair outcomes
- *(query)* cover a suffix collision and suffix exhaustion in duplicate repair
- *(query)* cover temporal reads after a correction and at signed instants
- time the watermark advance from the read it unblocks
- *(query)* cover every expression variant in neutral-IR lowering
- *(query)* freeze push-down EXPLAIN contract and plan invariant
- *(query)* register edge-type schema via store in fixtures
- *(query)* SET map merge and replace semantics
- *(query)* xor truth table and null propagation
- *(query)* simple and nested CASE expression tests
- *(query)* seed fixtures through Layer-4 stores, not raw key encoders
- *(traverse)* distributed frontier-exchange matches single engine
- *(query)* pin index access path plan for pure vector top-k
- *(query)* R165 audit close — EdgeStore OCC invariants + lockdown coverage gate
- *(query)* R165 encoder lockdown regression gate (slice 13)
- *(query)* R165 slice 4 second audit — OCC invariant + doc fix
- *(query)* R165 slice 4 audit — edge cases + 2 more SET sites
- *(query)* mvcc_flush idempotency + read-only short-circuit
- *(query)* RYOW + legacy-mode OCC invariants, scrub task IDs
- *(storage,query)* edge cases + dyn dispatch for G104/G105
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(query)* R-SNAP1 exact mode + AS OF target + hint docs
- *(query)* freeze hybrid scoring API surface with contract tests
- *(query)* cover R-HYB2c edge cases missed in the initial PR
- *(query)* cover R-HYB1b empty-input shortcut and document text_match guard
- *(query)* add regression tests for text_match hard-fail on missing FT-index
- *(query)* cover rrf_score edge cases missed in the initial PR
- *(query)* verify is_write() classifies all DDL clause variants
- *(query)* add unit tests for Query::is_write() AST predicate
- *(semantic)* add WITH * regression tests for analyze_with fix
- *(executor)* add two-MERGE, self-loop, G069+G072 integration tests
- *(executor)* add ON MATCH SET, incoming direction, edge-property tests (G072/G075)
- *(executor)* add G072 edge-case tests + document G074 gap

### Revert

- move per-label vector shard routing out of CE

### Wip

- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.15.0 - 2026-12-17

### Fixed

- *(index)* register the definition stored now with its own version
- *(replication)* bind writes to definitions in force when the follower starts
- *(query)* look a table row up by its key on a cursor's first page
- *(query)* read a node by id on a cursor's first page

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker

## v0.14.0 - 2026-12-13

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(storage)* hold node copies to a bounded working set
- *(query)* move a temporal type's history on a layout change
- *(query)* ALTER LABEL SET history.layout
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline

### Fixed

- *(query)* answer member introspection on the member asked
- *(storage)* keep a namespace's views clear of others' commits
- *(query)* move an index build on the records as read
- *(storage)* tell namespaces apart in commits in flight
- *(query)* protect only nodes a read for update read
- *(query)* protect every node a read for update yields
- *(query)* end a dropped namespace's builds as cancelled
- *(storage)* bind catalog changes to the namespaces they resolved
- *(query)* answer a dropped namespace's statements as unknown
- *(storage)* decide a dropped namespace's skip at its command
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them

### Performance

- *(query)* classify keyset paging from the borrowed plan
- *(embed)* give a point slot only to one-equality reads
- *(embed)* reuse the optimized form of a cached point read
- *(query)* name projected columns once per statement
- *(query)* rewrite plan operators in place
- *(query)* pick an index and keep a lookup without copies
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor

### Refactored

- *(modality)* pass a temporal version's record and bounds together

### Testing

- *(query)* fold one past a whole chunk in the common gate's build case
- keep a small vector build and reinsert case in the common gate
- *(query)* give node copy tests a snapshot per read

## v0.13.0 - 2026-12-09

### Fixed

- *(storage)* a commit without writes answers with what its view saw

### Testing

- *(query)* a read-only flush answers with what its view saw

## v0.12.0 - 2026-12-07

### Fixed

- *(consistency)* a write's acknowledgement spends its statement time

## v0.11.0 - 2026-12-03

### Added

- *(schema)* compare documents by content, declare unordered members
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(query)* native ACL statements
- *(embed)* principal sessions and grant changes, decided at apply
- *(namespace)* per-namespace data-block compression
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bind every client session to a named namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it
- *(storage)* keep the published conditions to a caller's version
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* date a definition of unknown commit once per group
- *(storage)* keep each record's revision through rewrites
- *(embed)* refuse a readiness wait the clock cannot end
- *(embed)* decide a catalog statement by its own right
- *(query)* refuse AS OF times before the epoch or not yet reached

## v0.10.0 - 2026-11-19

### Added

- *(replication)* route change events by implied labels
- *(storage)* seal the change-feed context at the writers
- *(storage)* bounded material fold in commit order
- *(replication)* typed causal bounds and receipts
- *(storage)* hold a temporal unique value per instant of valid time
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(index)* configure the pages of an implication change
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(query)* change a node's type with RETYPE NODE
- *(schema)* declare type, implied and auxiliary labels
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* judge, repair and drop columnar tables as partitions
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK
- *(query)* drop the type-keyed index reason from relabel

### Fixed

- *(storage)* bind every node change's labels and type interpretation
- *(query)* remove a relationship property on REMOVE
- *(storage)* keep the stamp a table creation got
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* end a checkpoint's journal copy at its pins
- *(storage)* hold a table operation whole against a checkpoint
- *(storage)* hold the table set still at a checkpoint's cut
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(query)* stop a build's owner under the table lock
- *(query)* a vector index is its build's from registration
- *(embed)* rebuild an index a build is filling instead of following a change
- *(query)* a cancelled vector build folds nothing further
- *(query)* tell carried columns from an aggregate named like one
- *(query)* bound a grouped entity's copy by its charge, unallocated
- *(query)* carry an entity grouped under two aliases once
- *(query)* charge a grouped entity's columns before copying them
- *(query)* keep a grouped node's properties through aggregation
- *(raft)* let an entry close the commits it carries
- *(query)* read only views every commit below is applied at
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(storage)* report a write of unknown outcome as such
- *(query)* charge every tuple expansion of index checks and conflicts
- *(query)* count deleted implied labels and allow redundant implications
- *(query)* refuse readers of an index still following a change
- *(query)* activate an implication change once search follows it
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* bound held memory in claim restating and the report queue
- *(index)* reserve room only for claims not held yet
- *(index)* keep a claim's charge only on what is kept
- *(index)* charge unique claims and checks for as long as they live
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* read a reconciliation page at one snapshot in every mode
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(index)* bind text interpretations to their installation
- *(index)* bind text settling to one revision and one catalog state
- *(index)* write text documents under the interpretation held
- *(index)* judge a label's carriers by the view's own catalog
- *(index)* bind a text read to the interpretation its index holds
- *(index)* refuse a change until the previous one is folded
- *(index)* reap expired members kept in selection parts
- *(schema)* bind a label's first use through the ordered log
- *(query)* defer only the retyped nodes' index entries in RETYPE
- *(query)* plan subqueries with the index access paths
- *(query)* keep rows without a vector in a vector ordering
- *(query)* order by variables the projection drops
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(query)* charge exact dedup memory before allocating it

### Performance

- record each statement once, in the database's advisor
- *(storage)* keep a transaction's writes in key order
- *(index)* refresh the integrity view without reading the evidence
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* build only the node properties a statement reads
- *(query)* read a property column without allocating
- *(query)* read a node's schemas once per write
- *(query)* look the keys of a correlated index join up in batches
- *(query)* look a correlated index key up once per distinct key
- index partition trees by discriminant, share index definitions
- *(query)* hashed exact DISTINCT, grouping and UNION

### Refactored

- replace chrono with jiff
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(index)* open a reconciliation page by holding what it carries
- *(schema)* store canonical labels and judge RETYPE by its result

### Testing

- *(query)* cancel a build only once it runs in the double-cancel test
- *(embed)* a stale certification executor changes nothing
- *(index)* measure the report queue's memory apart from its accounting
- *(index)* stop a fold at an exact step
- *(query)* tell a woken snapshot read from a timed-out one by margin
- *(query)* measure the distributed top-k merge

### Wip

- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(raft)* send snapshots from pinned trees, compact on flush
- *(query)* log when an index check starts and how it ends
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background
- *(embed)* publish schema packages in one catalog commit

### Fixed

- *(query)* [**breaking**] bound SQL without native helpers ([#72](https://github.com/structured-world/coordinode/pull/72))
- *(vector)* rank distances in a total order, ties by id
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(query)* drop an index report of damage that is already repaired
- *(query)* rescan when the history under a build's snapshot is released
- *(query)* rescan a vector build whose partition was replaced before its scan
- *(embed)* send a write to the leader before it runs elsewhere

### Performance

- *(index)* project, checksum and bind index check passes
- *(storage)* flush columnar tables in the background
- *(index)* check every generation in one sorted pass
- *(schema)* prove a package's labels in one certification

### Testing

- *(index)* report the slowest recovery lookup
- *(query)* let the maintainer take a write after a rescanned build
- *(query)* wait for the build's snapshot, not a fixed sleep

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature

### Fixed

- *(index)* never register an index dropped since its publication
- *(query)* answer that an object exists from durable records
- *(storage)* apply each recovered cache write once
- *(query)* report the outcome an index check recorded
- *(query)* register a vector index generation once
- *(query)* register a text index generation once

### Performance

- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write

### Testing

- *(query)* run the N+1 window tests on given instants

## v0.7.1 - 2026-10-13

### Added

- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* carry the peer's proof with a generation's history
- *(index)* carry index copy proofs through transfers
- *(index)* show this member's index copies
- *(index)* guard each local index copy before it serves
- *(storage)* store index generations under local installations
- *(query)* account procedure calls and node and document rewrites
- *(query)* account rank fusion and document scores
- *(search)* run encrypted index searches within the statement budget
- *(search)* run text index searches against the statement budget
- *(vector)* run index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* run per-row subqueries under a part of the budget
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge write operators to the statement budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(query)* refuse an unproved index read that would leave the budget
- *(query)* add a per-statement memory and time budget
- *(server)* serve index checks and rebuilds over gRPC
- *(cypher)* add REINDEX and index check procedures
- *(index)* check B-tree indexes against their records and repair them
- *(query)* count a label's nodes from its counter
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build
- *(schema)* admit index builds as inspectable operations

### Fixed

- *(query)* a label scan arms no use guard on the lookup's copy
- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(index)* stop a check whose generation the index left
- *(query)* refuse a duplicate trigger name as an existing object
- *(server)* carry a session cancel to the leader and charge merges
- *(index)* bind writes to a definition compaction has settled
- *(query)* never lift a failed index mark by touching the disk again
- *(query)* treat an index mark whose removal failed as unknown
- *(query)* decide index mark durability in the order of its removal
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(index)* check a unique entry's holder against its record
- *(query)* leave a build the member cannot take to the leader
- *(storage)* fold node deltas into a whole write of the same node
- *(reads)* reuse the statement schema view
- *(raft)* fence follower cuts with a closed bound
- *(query)* search temporal labels at their valid state
- *(embed)* fence the vector freshness watermark at a cut
- *(query)* end a vector build at its ready mark
- *(query)* mark a built vector index ready after its tail fold
- *(storage)* let a catalog change wait for admitted writers
- *(query)* keep the edge discriminator in the query fingerprint
- *(query)* stop and join index build executors when a database closes
- *(storage)* wait for every older transaction in an index build
- *(index)* refuse to open over an index catalog record it cannot read
- *(vector)* mark an index ready only at a build's handover

### Performance

- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(query)* pass over other labels' records by their labels
- *(query)* write a change carrying most of a record whole
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(query)* reap every TTL target in one read of the shard
- *(query)* write a top-level SET as a property delta
- *(storage)* borrow node bytes during decode

### Testing

- *(index)* exclude a copy a dead run left guarded from a capture
- *(index)* cover compound checks, deletes and check takeover
- *(index)* cover the edges of index copy transfer
- *(query)* fail every flush in the index mark fault tests
- *(storage)* prove a persist after a failed one keeps its write
- *(query)* bound the repairs a backfill page may make
- *(schema)* cover type definitions and repair outcomes
- *(query)* cover a suffix collision and suffix exhaustion in duplicate repair

## v0.7.0 - 2026-10-06

### Added

- *(index)* enforce unique values while an index builds
- *(index)* inspectable, tunable and fault-safe index builds
- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(cluster)* match group members by version and move a group by majority
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- *(query)* [**breaking**] procedure catalog with typed signatures
- *(embed)* run a TTL reap pass on demand
- *(vector)* remove nodes and reuse their slots beside live search
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(query)* let the caller bound the wait for a building vector index

### Documentation

- state design reasons instead of citing other codebases
- *(query)* drop internal ids and document paths

### Fixed

- *(index)* release the build config lock before backfilling
- *(search)* search a transaction's own uncommitted writes
- *(search)* answer unfolded writes exactly instead of waiting
- *(vector)* maintain vector indexes from committed writes
- *(search)* maintain text indexes from committed writes
- *(schema)* hold every uniqueness as a constraint owning its index
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(schema)* hold a strict temporal label's schema on every version
- *(query)* keep undeclared properties where reads find them
- *(query)* match and write every label of a node pattern
- *(query)* find an unlabelled temporal traversal target
- *(raft)* settle membership and shutdown under load
- *(query)* filter anonymous edges on inline properties
- *(query)* bind the TRANSFER EDGES edge variable during analysis
- *(query)* say why a temporal write is refused, without internal ids
- *(vector)* maintain replica indexes from applied entries
- *(query)* finish a vector build under writes that never pause
- *(vector)* offline an index whose build cannot start
- *(vector)* build indexes from a tap of applied writes
- *(query)* treat Windows and Unix source paths as one call site

### Performance

- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard

### Refactored

- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine

### Testing

- *(query)* cover temporal reads after a correction and at signed instants
- time the watermark advance from the read it unblocks

## v0.6.0 - 2026-09-23

### Added

- *(query)* a write reports the version it produced
- *(txn)* write a record only at the version it was read at
- *(txn)* decide the remaining condition classes and measure the guard
- *(txn)* protect a MERGE that acted on an absence it observed
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal

### Documentation

- fix broken links and stray tags in the API docs

### Fixed

- *(query)* answer a past timestamp only from history
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(storage)* keep adjacency operands in the order they were staged
- *(search)* index compound words in chinese text
- *(query)* create the edge of a path with anonymous nodes
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly

## 0.5.7 - 2026-09-01

#### Added

- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds

#### Fixed

- *(vector)* give the index ownership of its background build

---

## 0.5.6 - 2026-09-01

#### Added

- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(txn+server)* write-set conflicts by default; machine-readable error reasons

#### Fixed

- *(query+server)* query faults answer INVALID_ARGUMENT; sort keys go flat
- *(query)* report a call to an unknown function
- *(query)* fail arithmetic that has no answer instead of guessing

#### Performance

- *(stats)* incremental node/label counters replace the statistics scan

---

## 0.5.5 - 2026-08-31

#### Fixed

- *(query)* persist SET on a relationship bound by MERGE
- *(query)* stop a path element borrowing the previous one's properties

---

## 0.5.4 - 2026-08-30

#### Fixed

- *(query)* search every relationship type in an untyped shortestPath
- *(query)* give path elements their properties in comprehensions
- *(query)* keep a computed grouping key through the projection
- *(query)* write relationship properties on SET r += and SET r =

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(query)* SQL CREATE TABLE and DROP TABLE in the frontend
- *(storage)* journal STORAGE COLUMNAR writes to the retained oplog
- *(query)* SQL UPDATE and DELETE complete the CRUD surface
- *(query)* SQL frontend lowering SELECT and INSERT to the neutral IR
- *(query)* columnar table row writes and scan-back
- *(query)* primary-key identity and row inserts for relational tables
- *(query)* DROP TABLE for the relational TABLE modality
- *(query)* CREATE TABLE DDL for the relational TABLE modality
- *(query)* add QueryFrontend trait and route execution through it
- *(query)* parameter substitution on the neutral expression IR
- *(query)* neutral expression evaluator
- *(query)* lower Cypher expressions into the neutral IR
- *(query)* introduce language-neutral expression IR kernel
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* keyset-resumable server-side cursor
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* COUNT and COLLECT subquery expressions
- *(query)* emit push-down decision in EXPLAIN
- *(query)* support CALL { subquery }
- *(query)* support FOREACH update loop
- *(query)* support UNION and UNION ALL
- *(query)* add IS :: TYPE type predicate
- *(query)* =~ regex match operator
- *(query)* pattern comprehension with ctx-aware projection
- *(query)* list comprehension
- *(query)* route non-trivial pattern predicates through EXISTS
- *(query)* EXISTS { MATCH … } correlated subquery
- *(query)* list quantifier predicates all/any/none/single
- *(query)* reduce() list fold expression
- *(query)* Cypher list functions head, last, tail, range, isEmpty, keys
- *(query)* Cypher scalar functions
- *(query)* batch HNSW result hydration via multi_get
- *(storage)* batched multi_get for known-key sets
- *(query)* Cypher trigonometric functions
- *(query)* Cypher math functions
- *(query)* Cypher string functions
- *(query)* expose a vector-index-definition builder for extensions
- *(query)* capture a trailing extension clause on CREATE VECTOR INDEX
- *(query)* extension-op seam for engine extensions
- *(query)* route filtered vector search through the sharded layout
- *(query)* similarity-partitioned vector index layout in the registry
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(vector)* serving health + HLC freshness watermark for indexes
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(cypher)* bind a path for named single-relationship traversals
- *(cypher)* wire shortestPath() through grammar and planner
- *(query)* shortestPath returns a Path instead of a hop count
- *(query)* add Path value type and nodes/relationships/length
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(query)* HnswScan index access path executor
- *(planner)* maxsim_score top-k as a dedicated operator
- *(query)* maxsim_score scalar in cypher evaluator
- *(vector-index)* numeric range predicates in pushdown
- *(planner)* parse cc_score and dbsf_score
- *(executor)* convex-combination and dbsf score fusion
- *(planner)* fusion strategy enum on rank-fuse op
- *(planner)* build predicate from match+where for vector top-k
- *(vector-index)* dispatch to filtered hnsw search on acorn strategy
- *(executor)* predicate evaluator for vector top-k
- *(planner)* predicate descriptor on vector top-k
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(vector-index)* add IndexState enum with persisted state-only updates
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(vector)* C1 day 6 - HnswConfig::max_elements drives pre-allocation
- *(query/index)* list_index_definitions helper + registry::load_all migration
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(temporal)* R172d - pattern predicate into temporal target
- *(temporal)* R172d initial slice - traversal into temporal target
- *(temporal)* R172c Phase 3c - DETACH/ATTACH on temporal nodes (partial)
- *(temporal)* R172c Phase 3b - nested PropertyPath / doc_* fns on temporal
- *(temporal)* R172c Phase 3 - REMOVE on temporal as close+open new version
- *(temporal)* R172c Phase 3 - DELETE on temporal as positive bitemporal fact
- *(storage)* R172c Phase 2 - temporal node SET close-current + open-new
- *(storage)* R172c Phase 1 - temporal node SET valid_to + valid_from immutability
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* expand BEFORE COMMIT firing to edge SET/MERGE/DELETE
- *(triggers)* BEFORE COMMIT firing on SET / DELETE / CREATE-edge
- *(triggers)* BEFORE COMMIT firing on node CREATE (R191 first cut)
- *(triggers)* validate body source at DDL time + WITH-passthrough coverage
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(cypher)* trigger DDL grammar + AST + parser + L1/L2 cycle tracking (R190 part 1)
- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext
- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(query)* hybrid_score() scoring helper (R-HYB2 part 1/3)
- *(query)* text_score() composition + guard against silent-0 on missing FT index
- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT - promote nested property to graph node + edge
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* add MERGE ALL - Cartesian-product relationship upsert
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* implement pattern predicates in WHERE clause
- *(query)* implement type(r) and labels(n) scalar functions
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix

#### Fixed

- *(query)* preserve edge whitespace in string literals
- *(query)* continue a later MATCH from an already-bound node
- *(query)* resolve inline node-property filters against outer bindings
- *(query)* default new HnswConfig fields in vector_registry
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(query/server)* preserve CapacityExhausted type through Cypher pipeline → gRPC
- *(storage)* R172b safe-reject for B-tree index scan + log HNSW snapshot gap
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(clippy)* resolve 11 warnings on Rust 1.95
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* implement percentileCont/percentileDisc with correct percentile arg
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops
- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(query)* skip Subtree removal when target_field already absent
- *(query)* short-circuit reap_label when Subtree target_field_id unresolved
- *(query)* log error when Subtree target_field_id unresolved
- *(query)* skip Subtree deletion when target_field_id unresolved
- *(query)* TTL scope=Subtree now deletes target_field, not anchor
- *(query)* store and check edge properties in MERGE relationship (G075)
- *(executor)* support MERGE relationship patterns (G069, G070, G072)
- *(query)* track OCC read-set in parallel traversal path (G067)

#### Performance

- *(query)* demote per-super-node traversal log to debug
- *(query)* dedup variable-length traversal target emission
- *(query)* index-scan a lifted correlated endpoint lookup
- *(traverse)* avoid per-edge row clone at the source frontier
- *(traverse)* skip write-buffer probe key when buffer is empty
- *(traverse)* drop per-read copy and pre-size fan-out buffer
- *(query)* expand each node once in variable-length traversal
- *(query)* faster hashing and frontier dedup on graph traversal
- *(query)* index point-lookup for correlated equality keys
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(query)* reuse adjacency key buffer in graph traversal hot path
- *(executor)* cache schema label per node per statement (R-API6)

#### Refactored

- *(query)* route remaining plan-build and tracking paths through the frontend
- *(query)* remove the cypher expression evaluator
- *(query)* neutralize graph-pattern AST in the logical layer
- *(query)* neutralize DDL clause descriptors
- *(query)* neutralize graph-mutation clause descriptors
- *(query)* neutralize SET/REMOVE items and MERGE NODES strategy
- *(query)* neutralize Sort items and remove dead cypher rewrite passes
- *(query)* neutralize the entire LogicalOp expression surface
- *(query)* predicate and inline-filter expressions use the neutral IR
- *(query)* UNWIND expression uses the neutral expression IR
- *(query)* LIMIT/SKIP counts use the neutral expression IR
- *(query)* extract scalar-function dispatch from arg evaluation
- *(query)* evaluate binary/unary ops on the neutral operator IR
- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(search)* thread Transaction through the SSE token index
- *(query)* split execute into commit and no-commit entry points
- *(query)* own encrypted-index metadata in a typed store
- *(query)* scan index backfill through the node store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(storage)* apply proposal mutations through the engine
- *(query)* read nodes through the node store in vector predicate
- *(modality)* own index definitions in the index store
- *(query)* type the parallel OCC read-set accumulator
- thread storage transaction through stores
- *(query)* route adjacency + schema access through typed Layer-5 helpers
- *(traverse)* batch frontier expansion behind one step
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture
- *(core,query)* R165 last raw encoder - Mutation::delete_edge_props typed constructor
- *(query/tests)* migrate integration-test fixtures to LocalNodeStore
- *(query/tests)* R166 finish - ttl_reaper fixtures migrated to LocalNodeStore
- *(query/tests)* R166 test fixture migration to LocalNodeStore
- *(query/index/ops)* route through LocalIndexStore (R165 slice 12)
- *(query/runner)* typed edge-property delete + transfer/update migration (R165 slice 11)
- *(query/runner)* typed temporal edge-property helpers + 3 more sites (R165 slice 10)
- *(query/runner)* typed edge-property helpers + first EdgeStore sites (R165 slice 9)
- *(query/runner)* SET / REMOVE / schema-peek migration (R165 slice 8)
- *(query/runner)* delete redundant byte-CAS in execute_merge (R165 slice 6)
- *(query/runner)* DELETE + DETACH/ATTACH branching migration (R165 slice 7)
- *(query/runner)* temporal-node typed helpers + 4-block migration (R165 slice 5)
- *(query/runner)* typed node helpers + 7-site migration (R165 slice 4)
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(query/runner)* migrate label-index node-fetch loop to LocalNodeStore (R165 slice 3)
- *(query/ttl)* migrate ttl.rs node ops to LocalNodeStore (R165 slice)

#### Testing

- *(query)* cover every expression variant in neutral-IR lowering
- *(query)* freeze push-down EXPLAIN contract and plan invariant
- *(query)* register edge-type schema via store in fixtures
- *(query)* SET map merge and replace semantics
- *(query)* xor truth table and null propagation
- *(query)* simple and nested CASE expression tests
- *(query)* seed fixtures through Layer-4 stores, not raw key encoders
- *(traverse)* distributed frontier-exchange matches single engine
- *(query)* pin index access path plan for pure vector top-k
- *(query)* R165 audit close - EdgeStore OCC invariants + lockdown coverage gate
- *(query)* R165 encoder lockdown regression gate (slice 13)
- *(query)* R165 slice 4 second audit - OCC invariant + doc fix
- *(query)* R165 slice 4 audit - edge cases + 2 more SET sites
- *(query)* mvcc_flush idempotency + read-only short-circuit
- *(query)* RYOW + legacy-mode OCC invariants, scrub task IDs
- *(storage,query)* edge cases + dyn dispatch for G104/G105
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(query)* R-SNAP1 exact mode + AS OF target + hint docs
- *(query)* freeze hybrid scoring API surface with contract tests
- *(query)* cover R-HYB2c edge cases missed in the initial PR
- *(query)* cover R-HYB1b empty-input shortcut and document text_match guard
- *(query)* add regression tests for text_match hard-fail on missing FT-index
- *(query)* cover rrf_score edge cases missed in the initial PR
- *(query)* verify is_write() classifies all DDL clause variants
- *(query)* add unit tests for Query::is_write() AST predicate
- *(semantic)* add WITH * regression tests for analyze_with fix
- *(executor)* add two-MERGE, self-loop, G069+G072 integration tests
- *(executor)* add ON MATCH SET, incoming direction, edge-property tests (G072/G075)
- *(executor)* add G072 edge-case tests + document G074 gap

#### Revert

- move per-label vector shard routing out of CE

---

## 0.5.0 - 2026-06-27

#### Added

- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* COUNT and COLLECT subquery expressions
- *(query)* emit push-down decision in EXPLAIN
- *(query)* support CALL { subquery }
- *(query)* support FOREACH update loop
- *(query)* support UNION and UNION ALL
- *(query)* add IS :: TYPE type predicate
- *(query)* =~ regex match operator
- *(query)* pattern comprehension with ctx-aware projection
- *(query)* list comprehension
- *(query)* route non-trivial pattern predicates through EXISTS
- *(query)* EXISTS { MATCH … } correlated subquery
- *(query)* list quantifier predicates all/any/none/single
- *(query)* reduce() list fold expression
- *(query)* Cypher list functions head, last, tail, range, isEmpty, keys
- *(query)* Cypher scalar functions
- *(query)* batch HNSW result hydration via multi_get
- *(storage)* batched multi_get for known-key sets
- *(query)* Cypher trigonometric functions
- *(query)* Cypher math functions
- *(query)* Cypher string functions
- *(query)* expose a vector-index-definition builder for extensions
- *(query)* capture a trailing extension clause on CREATE VECTOR INDEX
- *(query)* extension-op seam for engine extensions
- *(query)* route filtered vector search through the sharded layout
- *(query)* similarity-partitioned vector index layout in the registry
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(vector)* serving health + HLC freshness watermark for indexes
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(modality)* add IndexStore clear + delete_raw, route index maintenance through the store
- *(cypher)* bind a path for named single-relationship traversals
- *(cypher)* wire shortestPath() through grammar and planner
- *(query)* shortestPath returns a Path instead of a hop count
- *(query)* add Path value type and nodes/relationships/length
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(query)* HnswScan index access path executor
- *(planner)* maxsim_score top-k as a dedicated operator
- *(query)* maxsim_score scalar in cypher evaluator
- *(vector-index)* numeric range predicates in pushdown
- *(planner)* parse cc_score and dbsf_score
- *(executor)* convex-combination and dbsf score fusion
- *(planner)* fusion strategy enum on rank-fuse op
- *(planner)* build predicate from match+where for vector top-k
- *(vector-index)* dispatch to filtered hnsw search on acorn strategy
- *(executor)* predicate evaluator for vector top-k
- *(planner)* predicate descriptor on vector top-k
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(vector-index)* add IndexState enum with persisted state-only updates
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(vector)* C1 day 6 - HnswConfig::max_elements drives pre-allocation
- *(query/index)* list_index_definitions helper + registry::load_all migration
- *(modality,query)* SchemaStore::list_labels / list_edge_types + ttl_reaper migration
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(modality/node)* add get_at_seqno + scan_shard + migrate build.rs (R165 slice 2)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(temporal)* R172d - pattern predicate into temporal target
- *(temporal)* R172d initial slice - traversal into temporal target
- *(temporal)* R172c Phase 3c - DETACH/ATTACH on temporal nodes (partial)
- *(temporal)* R172c Phase 3b - nested PropertyPath / doc_* fns on temporal
- *(temporal)* R172c Phase 3 - REMOVE on temporal as close+open new version
- *(temporal)* R172c Phase 3 - DELETE on temporal as positive bitemporal fact
- *(storage)* R172c Phase 2 - temporal node SET close-current + open-new
- *(storage)* R172c Phase 1 - temporal node SET valid_to + valid_from immutability
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* expand BEFORE COMMIT firing to edge SET/MERGE/DELETE
- *(triggers)* BEFORE COMMIT firing on SET / DELETE / CREATE-edge
- *(triggers)* BEFORE COMMIT firing on node CREATE (R191 first cut)
- *(triggers)* validate body source at DDL time + WITH-passthrough coverage
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(cypher)* trigger DDL grammar + AST + parser + L1/L2 cycle tracking (R190 part 1)
- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext
- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(query)* hybrid_score() scoring helper (R-HYB2 part 1/3)
- *(query)* text_score() composition + guard against silent-0 on missing FT index
- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT - promote nested property to graph node + edge
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* add MERGE ALL - Cartesian-product relationship upsert
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* implement pattern predicates in WHERE clause
- *(query)* implement type(r) and labels(n) scalar functions
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix

#### Fixed

- *(query)* preserve edge whitespace in string literals
- *(query)* continue a later MATCH from an already-bound node
- *(query)* resolve inline node-property filters against outer bindings
- *(query)* default new HnswConfig fields in vector_registry
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(query/server)* preserve CapacityExhausted type through Cypher pipeline → gRPC
- *(storage)* R172b safe-reject for B-tree index scan + log HNSW snapshot gap
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(clippy)* resolve 11 warnings on Rust 1.95
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* implement percentileCont/percentileDisc with correct percentile arg
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops
- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(query)* skip Subtree removal when target_field already absent
- *(query)* short-circuit reap_label when Subtree target_field_id unresolved
- *(query)* log error when Subtree target_field_id unresolved
- *(query)* skip Subtree deletion when target_field_id unresolved
- *(query)* TTL scope=Subtree now deletes target_field, not anchor
- *(query)* store and check edge properties in MERGE relationship (G075)
- *(executor)* support MERGE relationship patterns (G069, G070, G072)
- *(query)* track OCC read-set in parallel traversal path (G067)

#### Performance

- *(query)* demote per-super-node traversal log to debug
- *(query)* dedup variable-length traversal target emission
- *(query)* index-scan a lifted correlated endpoint lookup
- *(traverse)* avoid per-edge row clone at the source frontier
- *(traverse)* skip write-buffer probe key when buffer is empty
- *(traverse)* drop per-read copy and pre-size fan-out buffer
- *(query)* expand each node once in variable-length traversal
- *(query)* faster hashing and frontier dedup on graph traversal
- *(query)* index point-lookup for correlated equality keys
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(query)* reuse adjacency key buffer in graph traversal hot path
- *(executor)* cache schema label per node per statement (R-API6)

#### Refactored

- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(search)* thread Transaction through the SSE token index
- *(query)* split execute into commit and no-commit entry points
- *(query)* own encrypted-index metadata in a typed store
- *(query)* scan index backfill through the node store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(storage)* apply proposal mutations through the engine
- *(query)* read nodes through the node store in vector predicate
- *(modality)* own index definitions in the index store
- *(query)* type the parallel OCC read-set accumulator
- thread storage transaction through stores
- *(query)* route adjacency + schema access through typed Layer-5 helpers
- *(traverse)* batch frontier expansion behind one step
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture
- *(core,query)* R165 last raw encoder - Mutation::delete_edge_props typed constructor
- *(query/tests)* migrate integration-test fixtures to LocalNodeStore
- *(query/tests)* R166 finish - ttl_reaper fixtures migrated to LocalNodeStore
- *(query/tests)* R166 test fixture migration to LocalNodeStore
- *(query/index/ops)* route through LocalIndexStore (R165 slice 12)
- *(query/runner)* typed edge-property delete + transfer/update migration (R165 slice 11)
- *(query/runner)* typed temporal edge-property helpers + 3 more sites (R165 slice 10)
- *(query/runner)* typed edge-property helpers + first EdgeStore sites (R165 slice 9)
- *(query/runner)* SET / REMOVE / schema-peek migration (R165 slice 8)
- *(query/runner)* delete redundant byte-CAS in execute_merge (R165 slice 6)
- *(query/runner)* DELETE + DETACH/ATTACH branching migration (R165 slice 7)
- *(query/runner)* temporal-node typed helpers + 4-block migration (R165 slice 5)
- *(query/runner)* typed node helpers + 7-site migration (R165 slice 4)
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(query/runner)* migrate label-index node-fetch loop to LocalNodeStore (R165 slice 3)
- *(query/ttl)* migrate ttl.rs node ops to LocalNodeStore (R165 slice)

#### Testing

- *(query)* freeze push-down EXPLAIN contract and plan invariant
- *(query)* register edge-type schema via store in fixtures
- *(query)* SET map merge and replace semantics
- *(query)* xor truth table and null propagation
- *(query)* simple and nested CASE expression tests
- *(query)* seed fixtures through Layer-4 stores, not raw key encoders
- *(traverse)* distributed frontier-exchange matches single engine
- *(query)* pin index access path plan for pure vector top-k
- *(query)* R165 audit close - EdgeStore OCC invariants + lockdown coverage gate
- *(query)* R165 encoder lockdown regression gate (slice 13)
- *(query)* R165 slice 4 second audit - OCC invariant + doc fix
- *(query)* R165 slice 4 audit - edge cases + 2 more SET sites
- *(query)* mvcc_flush idempotency + read-only short-circuit
- *(query)* RYOW + legacy-mode OCC invariants, scrub task IDs
- *(storage,query)* edge cases + dyn dispatch for G104/G105
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(query)* R-SNAP1 exact mode + AS OF target + hint docs
- *(query)* freeze hybrid scoring API surface with contract tests
- *(query)* cover R-HYB2c edge cases missed in the initial PR
- *(query)* cover R-HYB1b empty-input shortcut and document text_match guard
- *(query)* add regression tests for text_match hard-fail on missing FT-index
- *(query)* cover rrf_score edge cases missed in the initial PR
- *(query)* verify is_write() classifies all DDL clause variants
- *(query)* add unit tests for Query::is_write() AST predicate
- *(semantic)* add WITH * regression tests for analyze_with fix
- *(executor)* add two-MERGE, self-loop, G069+G072 integration tests
- *(executor)* add ON MATCH SET, incoming direction, edge-property tests (G072/G075)
- *(executor)* add G072 edge-case tests + document G074 gap

#### Revert

- move per-label vector shard routing out of CE

---

## 0.4.3 - 2026-05-17

#### Added

- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics

#### Fixed

- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit

#### Testing

- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage

---

## 0.4.1 - 2026-04-18

#### Added

- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext

#### Testing

- *(query)* R-SNAP1 exact mode + AS OF target + hint docs

---

## 0.4.0 - 2026-04-17

#### Added

- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(query)* hybrid_score() scoring helper (R-HYB2 part 1/3)
- *(query)* text_score() composition + guard against silent-0 on missing FT index

#### Fixed

- *(query)* text_match() hard-fails on missing FT-index

#### Testing

- *(query)* freeze hybrid scoring API surface with contract tests
- *(query)* cover R-HYB2c edge cases missed in the initial PR
- *(query)* cover R-HYB1b empty-input shortcut and document text_match guard
- *(query)* add regression tests for text_match hard-fail on missing FT-index
- *(query)* cover rrf_score edge cases missed in the initial PR

#### Notes

- *(query)* `rrf_score([method_exprs…], {vector: …, text: …})` - Reciprocal Rank Fusion Cypher function. N-method rank fusion with competition ranks, `k=60` (IR standard, non-tunable), per-method direction from HNSW metric config. Supports node vectors, edge vectors (brute-force), and BM25 text methods.

---

## 0.3.20 - 2026-04-17

#### Added

- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT - promote nested property to graph node + edge

---

## 0.3.19 - 2026-04-17

#### Fixed

- *(clippy)* resolve 11 warnings on Rust 1.95

---

## 0.3.17 - 2026-04-15

#### Added

- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)

#### Fixed

- *(executor)* RETURN must not expose SET value when write was not applied

#### Testing

- *(query)* verify is_write() classifies all DDL clause variants
- *(query)* add unit tests for Query::is_write() AST predicate

---

## 0.3.15 - 2026-04-15

#### Fixed

- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* implement percentileCont/percentileDisc with correct percentile arg

#### Performance

- *(query)* reuse adjacency key buffer in graph traversal hot path

---

## 0.3.13 - 2026-04-14

#### Fixed

- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE

---

## 0.3.9 - 2026-04-13

#### Performance

- *(executor)* cache schema label per node per statement (R-API6)

---

## 0.3.8 - 2026-04-13

#### Added

- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)

#### Fixed

- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops

---

## 0.3.6 - 2026-04-13

#### Added

- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL

---

## 0.3.5 - 2026-04-13

#### Added

- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer

---

## 0.3.4 - 2026-04-12

#### Added

- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* add MERGE ALL - Cartesian-product relationship upsert

#### Fixed

- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(query)* skip Subtree removal when target_field already absent
- *(query)* short-circuit reap_label when Subtree target_field_id unresolved
- *(query)* log error when Subtree target_field_id unresolved
- *(query)* skip Subtree deletion when target_field_id unresolved
- *(query)* TTL scope=Subtree now deletes target_field, not anchor

#### Testing

- *(semantic)* add WITH * regression tests for analyze_with fix
