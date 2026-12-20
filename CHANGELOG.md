# Changelog

## v0.17.0 - 2026-12-20

### Added

- *(server)* report the call's start in diagnostic builds
- *(raft)* survey a stopped member's log and records offline

### Fixed

- *(read)* judge a read by its own namespace's commits
- *(server)* fill a reset backup's directory before its mode is set
- *(server)* create a reset backup's copies with their source's mode
- *(server)* refuse a reset backup inside its endpoint by any path
- *(raft)* sync a reset's removals and backup on Windows too
- *(session)* take a rest out of its place before it runs
- *(server)* keep cancel and worker handover for reads in place
- *(server)* reuse a given-up unary statement's pool place
- *(server)* cancel a unary statement whose client leaves
- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
- *(raft)* refuse a member alone that lost entries, reset it offline
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(server)* run a cursor's pages under its statement's budget
- *(query)* look a table row up by its key on a cursor's first page
- *(query)* read a node by id on a cursor's first page
- *(invariant)* keep writers of one label apart from the generation

### Performance

- *(admission)* bind a namespace's scope where its name is resolved
- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker

### Refactored

- *(server)* drop the worker handover after a read's portion
- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement
- *(invariant)* judge writers' schema reads only past a generation gap

### Testing

- *(server)* establish that a cut write ran before cutting its answer
- *(client)* lose the leader's route before it ever connected
- *(server)* order the lost direct route before the next read
- *(server)* hold a transaction's answer back with small routed batches
- *(server)* record the first node's metadata before A's time
- *(server)* fail on the statement's own end before its first rows
- *(server)* state the capacity fixture's margin as it is
- *(server)* fill the capped endpoint with a held file charge
- wait on the queue once and time the statements in memory
- *(server)* give each simple-query statement room to run its write
- *(server)* a hot key read's rest leaves its worker free
- *(client)* lose a direct route only after its port refuses
- *(server)* a transaction's write through a follower runs once
- *(server)* remove the paged read tests' database directory
- *(cdc)* reach the lagging member alone in the ordinary copy test
- *(cdc)* keep an ordinary copy through a lagging member
- *(cdc)* resume a session watch on another member from its start cursor
- *(embed)* set up the bound admitter without tenancy
- *(embed)* set up scoped reads without tenancy
- *(query)* look at the copy count and ask for it under one hold

## v0.16.0 - 2026-12-20

### Added

- *(server)* report the call's start in diagnostic builds
- *(raft)* survey a stopped member's log and records offline
- *(client)* [**breaking**] name the endpoint and cause of a failed connection
- *(cdc)* open an ordinary watch without registering a consumer
- *(client)* read for update within a transaction
- *(client)* keep a DOCUMENT a document across a read and a write
- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once
- *(client)* publish the Rust client on crates.io
- *(client)* one causal session per client, ready schema in one call
- *(client)* complete the Rust client for application use
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need
- *(client)* read from the nearest member of a group
- *(server)* bind every client session to a named namespace
- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replication)* typed causal bounds and receipts
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner
- *(operation)* apply each client write once
- *(query)* add a per-statement memory and time budget
- *(session)* per-statement settings and source; driver on the session
- *(client)* subscribe to change streams over a persistent session
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(server)* gRPC RPCs for interactive transactions
- *(client)* expose read preference for cypher reads
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(client)* causal session API — CausalToken, execute_causal_write/read (G089)
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(consistency)* implement R142 causal consistency sessions
- *(client)* add coordinode-client crate with source location tracking
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(embed)* replicated embedded database behind a feature
- schema claims, event-driven background work
- *(cluster)* chunk-assignment table for shard routing
- *(cluster)* crash-recovery replay for LocalStateMachine
- *(cluster)* CE LocalStateMachine state-machine backend
- *(cluster)* node state-machine backend trait + operation types
- *(cluster)* add VectorShardRouter trait + single-partition default
- *(cluster)* migration plan explain string
- *(cluster)* plumbed online-during-rebuild policy in planner
- *(cluster)* online-during-rebuild policy enum
- *(cluster)* local migration planner picks lowest-cost target
- *(cluster)* migration cost model with hnsw rebuild line
- *(cluster)* migration plan and cost types
- *(cluster)* Layer 6 ClusterTopology + ShardRouting traits + CE impls
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine
- *(storage)* mark the reads that may block a statement's thread
- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks
- *(core)* let one commit write several history blocks of a node
- *(core)* codec of temporal node history blocks and layouts
- *(schema)* compare documents by content, declare unordered members
- *(embed)* an issuer belongs to the principal that enrolled it
- *(query)* native ACL statements
- *(embed)* principal sessions and grant changes, decided at apply
- *(storage)* grant-catalog changes decided in log order
- *(storage)* check a unit's principal where the unit applies
- *(core)* carry the acting principal in a log unit
- *(namespace)* per-namespace data-block compression
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* namespace catalog with create and drop
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(embed)* keep a projection's effects and progress in one commit
- *(embed)* read committed changes as events from a cursor
- *(core)* name coalesced delete runs in the effect context
- *(core)* carry the logical effect context in the unit frame
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(storage)* hold a temporal unique value per instant of valid time
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(modality)* assert temporal node versions in their history
- *(storage)* keep node history and write records keyed by their commit
- *(index)* key unique entries by their owner
- *(index)* keep label counts exact across an implication change
- *(schema)* give labels a catalog identity records store
- *(schema)* declare type, implied and auxiliary labels
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background
- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity
- *(index)* label posting codec and lookup catalog record
- *(storage)* store index generations under local installations
- *(vector)* run index searches against the statement budget
- *(query)* run per-row subqueries under a part of the budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(index)* check B-tree indexes against their records and repair them
- *(storage)* keep exact edge cardinality counts at commit
- *(core)* count edge cardinality over logical identities
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* admit index builds as inspectable operations
- *(index)* enforce unique values while an index builds
- *(raft)* name the consensus group in every raft message
- *(storage)* pause writes when the disk runs low, keep serving reads
- *(cluster)* match group members by version and move a group by majority
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- journal index writes, speed up the Raft path
- *(server)* configure the planner statistics lifetime
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* typed invariant claims and their compatibility
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
- *(query)* primary-key identity and row inserts for relational tables
- *(core)* table label schema — primary key and storage layout
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(core)* coalesce delete runs at the proposal producer
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(core)* unify edge-property value on one canonical sorted-array codec
- *(query)* add Path value type and nodes/relationships/length
- *(core)* add MultiVector value variant
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive
- *(core)* implement HybridLogicalClock for CE timestamps (R143)
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- *(query)* move a temporal type's history on a layout change
- *(txn)* a host commit can wait its turn on its keys
- *(pg)* statement_timeout and a timer for each statement
- *(consistency)* wait for a closed bound before an aligned view
- *(query)* a command waits for a slot within its time
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(replication)* forward a read its member is behind for, once
- *(embed)* namespaces, principals and access control behind `tenancy`
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(embed)* deployment-catalog scope for a principal
- *(embed)* read the grants that bear on a principal
- *(embed)* admit a principal's statements only while it holds a right
- *(embed)* reopen a store of several namespaces on its first
- *(server)* back up and restore one namespace
- *(storage)* close the trees of idle namespaces
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bound open namespace sessions from the config file
- *(server)* bind every typed call and pg connection to a namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* lay trees out in a system set and namespace sets
- *(storage)* give a cut's continuation its logical events
- *(embed)* time auto-commit attempts in diagnostic builds
- *(server)* time a statement's stages in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* ordinary consumer registrations hold no history
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(embed)* consumer registrations with retention in the database
- *(embed)* admit a routed command before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(storage)* use the io_uring backend by default
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* bind history to the store's deployment before it lands
- *(index)* bound the bytes of implication placement and folding
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(query)* change a node's type with RETYPE NODE
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(vector)* exact scores and domain errors end to end
- *(embed)* send an unsent command again within its deadline
- *(routing)* read a routed answer as its rows are asked for
- *(embed)* say where an ingress command ran
- *(embed)* run a host's commands through any member
- *(embed)* one error contract for local and routed calls
- *(cluster)* route operation calls to the leader between members
- *(cluster)* serve clients through any member
- *(server)* serve PublishSchema and AwaitSchema
- *(embed)* publish a schema package as a client operation
- *(embed)* publish schema packages in one catalog commit
- *(operation)* configurable admission window
- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* carry index copy proofs through transfers
- *(index)* show this member's index copies
- *(index)* guard each local index copy before it serves
- *(server)* configure the auto-commit re-execution budget
- *(query)* account procedure calls and node and document rewrites
- *(search)* run text index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(query)* refuse an unproved index read that would leave the budget
- *(server)* serve index checks and rebuilds over gRPC
- *(cypher)* add REINDEX and index check procedures
- *(config)* make the index feed capacity a setting
- *(query)* count a label's nodes from its counter
- *(schema)* repair stored duplicates during a unique build
- *(index)* inspectable, tunable and fault-safe index builds
- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(cluster)* bring replicated text indexes live on every member
- *(query)* [**breaking**] procedure catalog with typed signatures
- *(embed)* run a TTL reap pass on demand
- *(vector)* remove nodes and reuse their slots beside live search
- *(query)* let the caller bound the wait for a building vector index
- *(query)* a write reports the version it produced
- *(embed)* expected-revision writes on the embedded handle
- *(txn)* write a record only at the version it was read at
- *(txn)* make a read at a named timestamp wait for what it covers
- *(txn)* writers state what their result depends on
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds
- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(storage)* range-scoped WAL-replay-repair for scopable salvage losses
- *(storage)* structural self-repair of partition trees at engine open
- *(txn+server)* write-set conflicts by default; machine-readable error reasons
- *(storage)* journal STORAGE COLUMNAR writes to the retained oplog
- *(query)* SQL UPDATE and DELETE complete the CRUD surface
- *(embed)* execute SQL through the shared dialect-agnostic path
- *(query)* SQL frontend lowering SELECT and INSERT to the neutral IR
- *(query)* columnar table row writes and scan-back
- *(query)* DROP TABLE for the relational TABLE modality
- *(query)* CREATE TABLE DDL for the relational TABLE modality
- *(query)* add QueryFrontend trait and route execution through it
- *(session)* keyset-resumable server-side cursor
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(storage)* retained oplog journal + single-node repair for embedded
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* support FOREACH update loop
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(embed)* thread an extension-op registry through Database
- *(query)* extension-op seam for engine extensions
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(embed)* bound interactive transaction buffered writes
- *(embed)* interactive multi-statement transactions
- *(vector)* serving health + HLC freshness watermark for indexes
- *(backup)* validate binary dump compatibility on restore
- *(restore)* selective restore via --only-labels filter
- *(restore)* transparent decompression and Hetionet hetnet-JSON import
- *(backup)* raft-snapshot backup and restore via the CLI
- *(backup)* restore Neo4j APOC json and cypher dumps
- *(backup)* implement cypher restore + align edge-prop wire format
- *(embed)* wire the vector oplog worker into Database
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(planner)* maxsim_score top-k as a dedicated operator
- *(vector-index)* recover stale build state on engine reopen
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* cascade also fires at Full + metric/concurrency tests
- *(storage)* background capacity scanner + hard-limit-strategy edges
- *(storage)* per-endpoint capacity tracking + hard-limit enforcement
- *(storage)* page-checksum wire-through + ECC policy config surface
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 — multi-endpoint storage placement
- *(temporal)* R172d — pattern predicate into temporal target
- *(temporal)* R172d initial slice — traversal into temporal target
- *(temporal)* R172c Phase 3c — DETACH/ATTACH on temporal nodes (partial)
- *(temporal)* R172c Phase 3b — nested PropertyPath / doc_* fns on temporal
- *(temporal)* R172c Phase 3 — REMOVE on temporal as close+open new version
- *(temporal)* R172c Phase 3 — DELETE on temporal as positive bitemporal fact
- *(storage)* R172c Phase 2 — temporal node SET close-current + open-new
- *(storage)* R172c Phase 1 — temporal node SET valid_to + valid_from immutability
- *(triggers)* expand BEFORE COMMIT firing to edge SET/MERGE/DELETE
- *(triggers)* BEFORE COMMIT firing on SET / DELETE / CREATE-edge
- *(triggers)* BEFORE COMMIT firing on node CREATE (R191 first cut)
- *(triggers)* validate body source at DDL time + WITH-passthrough coverage
- *(cypher)* trigger DDL grammar + AST + parser + L1/L2 cycle tracking (R190 part 1)
- *(cypher)* native MERGE NODES (a, b) INTO target
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* expose applied_watermark handle on ExecutionContext
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(server)* wire DrainBuffer with RaftProposalPipeline in cluster mode (G063)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- *(storage)* hold node copies to a bounded working set
- *(modality)* apply a supplied temporal timeline plan atomically
- *(query)* ALTER LABEL SET history.layout
- *(modality)* read a temporal node's timeline and the end of its state
- *(storage)* project committed units into logical change events
- *(storage)* seal the change-feed context at the writers
- *(modality)* insert vectors under the shared index lock
- *(txn)* protect a MERGE that acted on an absence it observed
- *(storage)* batched multi_get for known-key sets
- *(modality)* DROP INDEX clears the index keyspace with one range tombstone
- *(modality)* add snapshot-aware EdgeStore::get_props_snapshot
- *(spatial)* S2 geometry for WGS-84, Hilbert for Cartesian-2D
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
- *(raft)* send snapshots from pinned trees, compact on flush
- *(query)* log when an index check starts and how it ends
- *(index)* carry the peer's proof with a generation's history
- *(query)* account rank fusion and document scores
- *(search)* run encrypted index searches within the statement budget
- *(query)* charge write operators to the statement budget
- *(txn)* decide the remaining condition classes and measure the guard
- *(query)* SQL CREATE TABLE and DROP TABLE in the frontend
- *(query)* parameter substitution on the neutral expression IR
- *(query)* neutral expression evaluator
- *(query)* lower Cypher expressions into the neutral IR
- *(query)* introduce language-neutral expression IR kernel
- *(query)* COUNT and COLLECT subquery expressions
- *(query)* emit push-down decision in EXPLAIN
- *(query)* support CALL { subquery }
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
- *(query)* Cypher trigonometric functions
- *(query)* Cypher math functions
- *(query)* Cypher string functions
- *(query)* expose a vector-index-definition builder for extensions
- *(query)* capture a trailing extension clause on CREATE VECTOR INDEX
- *(query)* route filtered vector search through the sharded layout
- *(query)* similarity-partitioned vector index layout in the registry
- *(cypher)* bind a path for named single-relationship traversals
- *(cypher)* wire shortestPath() through grammar and planner
- *(query)* shortestPath returns a Path instead of a hop count
- *(query)* HnswScan index access path executor
- *(query)* maxsim_score scalar in cypher evaluator
- *(vector-index)* numeric range predicates in pushdown
- *(planner)* parse cc_score and dbsf_score
- *(executor)* convex-combination and dbsf score fusion
- *(planner)* fusion strategy enum on rank-fuse op
- *(planner)* build predicate from match+where for vector top-k
- *(vector-index)* dispatch to filtered hnsw search on acorn strategy
- *(executor)* predicate evaluator for vector top-k
- *(planner)* predicate descriptor on vector top-k
- *(vector-index)* add IndexState enum with persisted state-only updates
- *(vector)* C1 day 6 — HnswConfig::max_elements drives pre-allocation
- *(query/index)* list_index_definitions helper + registry::load_all migration
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* hybrid_score() scoring helper (R-HYB2 part 1/3)
- *(query)* text_score() composition + guard against silent-0 on missing FT index
- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* implement SchemaMode enforcement in executor (R-API5)
- *(query)* add MERGE ALL — Cartesian-product relationship upsert
- *(query)* implement pattern predicates in WHERE clause
- *(query)* implement type(r) and labels(n) scalar functions
- *(raft)* mark the core's commit in a slow write's trace
- *(raft)* trace a slow write's way in diagnostic builds
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* fixed cut of a group member
- *(raft)* measure log syncs and entry applies
- *(raft)* carry the history domain with every database image
- *(raft)* share one connection per peer across groups
- *(cluster)* serve a read-only member's reads as of its last commit
- *(cluster)* report each member's version and the group's write pause
- *(server)* [**breaking**] drop seqno-bounded incremental backups
- *(cluster)* [**breaking**] refuse a join from a node that holds data
- *(server)* name the field in a refused write concern
- *(session)* tell a client what its connection can do, and let it configure one
- *(server)* carry a write to the leader instead of refusing it
- *(wire)* let the TLS crypto provider be chosen at startup
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(server)* R150 — monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(raft)* R141 follower reads — ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(replicate)* record where history started when a consumer ends
- *(storage)* keep a store's own journal for its log consumers
- *(replicate)* fill a generation's replacement from a peer
- *(cdc)* [**breaking**] explicit retention policy and acknowledged progress per consumer
- *(replicate)* rebuild a partition from checkpoint plus oplog replay
- *(server)* repair corrupt partitions from peers on scrub detection
- *(replicate)* repair a partition from healthy peers via swarm pull
- *(replicate)* gRPC piece source for the swarm pull
- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(replicate)* add segment drain client for peer push
- *(server)* register segment-transfer service in cluster mode
- *(replicate)* self-describing segment blob and dispatching installer
- *(replicate)* storage-backed segment export and install
- *(replicate)* source-side frame gather for segment transfer
- *(replicate)* segment-transfer gRPC receive handler
- *(replicate)* wire SegmentTransferService gRPC codegen
- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(search)* keep both interpretations of a change in one text index
- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search
- *(search)* external CJK dictionary loading from filesystem (G014)
- *(session)* a session commit can wait its turn on its keys
- *(session)* admit a statement before it takes a thread
- *(session)* ORDERED transactions with nonce reorder and commit-drain timeout
- *(session)* abort an interactive transaction on its first failed statement
- *(session)* real interactive transactions over the session stream
- *(session)* multiplexed bidi session protocol with server-side cursors
- *(server)* trace slow calls in stage-timing builds
- *(storage)* let a point write end its value with its commit
- *(storage)* read back and withdraw a transaction's stamped writes
- *(migrate)* bring a 0.10.1 data directory to this build
- *(storage)* name a fixed cut's history by its deployment
- *(storage)* fixed-cut source handoff for a standalone store
- *(storage)* count compactions by what they did
- *(storage)* trace what a footprint refusal was judged on
- *(storage)* per-table pressure series that go with the table
- *(storage)* wire the remaining lsm-tree 6.0 controls
- *(storage)* one I/O budget for compaction and scrub
- *(storage)* replace a generation's local installation
- *(server)* configure storage block compression from the config file
- *(storage)* report local commits on the applied feed
- *(txn)* make the snapshot wait an operator setting
- *(txn)* bound the commits a node admits at once
- *(storage)* reserve and decide invariant claims
- *(storage)* compress cold levels with zstd by default
- *(storage)* measure retained MVCC history per partition
- *(storage)* wire the columnar table registry into the engine
- *(storage)* per-table columnar tree registry
- *(storage)* native columnar block seam for STORAGE COLUMNAR tables
- *(storage)* keyset-resumable paged prefix scan
- *(storage)* placement-segment descriptor and per-partition map
- *(storage)* descending range and prefix scans
- *(storage)* coalesce delete runs on the durable commit path
- *(storage)* OplogOp::RemoveRange wire type + CDC mapping
- *(storage)* run-length coalesce delete sets into point + range deletes
- *(storage)* park and resume transaction state across statements
- *(storage)* GC watermark driver from live snapshot pins
- *(storage)* hard-link checkpoint of the whole database
- *(storage)* oplog tailer reads the active segment [skip bench]
- *(storage)* time-based memtable flush trigger to bound oplog retention
- *(storage)* add MemFs in-memory test backend support
- *(vector)* score vectors exactly in binary64 with one reduction
- *(vector)* insert through a shared borrow, concurrently with search
- *(vector)* track whether each node is live
- *(vector)* opt-in cache-locality reorder on bulk build
- *(vector)* apply BFS reorder permutation across HNSW stores
- *(vector)* BFS visit-order permutation for HNSW cache-locality reorder
- *(vector)* add the centroid shard router (closure replication + adaptive fan-out)
- *(vector)* distance-kernel call counter behind a feature
- *(vector)* brute-force cluster assignment for bulk_build
- *(vector)* seed leader sample in bulk_build
- *(vector)* bulk_build skeleton with insert_batch fallback
- *(vector)* maxsim scoring kernel for late-interaction
- *(vector)* add SearchMode::Exact for recall=1.0 brute-force kNN
- *(vector)* add f32-only contiguous layer-0 block
- *(vector)* add reusable SearchScratch buffers + pool
- *(vector)* mirror RaBitQ code and scalars to InlineLayer0
- *(vector)* InlineLayer0 reserves RaBitQ scalars + bit-aware code
- *(vector)* mirror layer-0 neighbours to InlineLayer0 on every write
- *(vector)* mirror f32 vector and label to InlineLayer0 on insert
- *(vector)* InlineLayer0 store for HNSW layer-0 contiguous payload
- *(vector)* RaBitQ EndOfSearch oversampling knob
- *(vector)* RerankMode knob (Inline | EndOfSearch | None) for RaBitQ
- *(vector)* R863 RobustPrune α-pruning neighbour selector
- *(vector)* K-cluster IVF via K-means Lloyd, default K=16 for RaBitQ
- *(vector)* K=1 IVF centering for RaBitQ cosine reconstruction
- *(vector)* RaBitQ paper Equation 20 asymmetric kernel (4-bit query)
- *(vector)* RaBitQ supports any dim via internal padding to next mult of 64
- *(vector)* wire Extended-RaBitQ 2/3/4-bit through HnswIndex
- *(vector)* Extended-RaBitQ 2/3/4-bit codec primitive
- *(vector)* LsmVectorTier — production binding of VectorTierStorage
- *(vector)* VectorTierStorage trait + write hooks in HnswIndex (ADR-033)
- *(vector)* set_rabitq_params for segment reload + serde round-trip tests
- *(vector)* wire RaBitQ codec into HNSW search hot path
- *(vector)* RaBitQ codec foundation + popcount distance kernel
- *(vector)* AtomicU64-packed entry-point + CAS-loop promotion
- *(vector)* C3 day 4 — prune-pass restores recall, insert_batch wired to parallel apply
- *(vector)* C3 day 3 — apply_insert_plans_parallel (opt-in, lossy)
- *(vector)* C3 day 2 — &self write helpers + cas_add_neighbour_to
- *(vector)* C3 day 1 — cas_append + replace primitives
- *(vector)* C2 day 3 — insert_batch vs serial criterion bench
- *(vector)* C2 day 2 — insert_batch with rayon parallel planning
- *(vector)* C2 day 1 — split insert into compute_insert_plan + apply
- *(vector)* C1 day 7 — parallel-search QPS bench
- *(vector)* C1 day 5 — atomic mirror is the sole storage
- *(vector)* C1 day 4 — granular dual-write helpers for atomic mirror
- *(vector)* C1 day 3b — search read path now lock-free
- *(vector)* C1 day 3a — auto-sync atomic mirror after every insert/update
- *(vector)* C1 day 2 — atomic-mirror field + manual sync helper
- *(vector)* IndexHealthState + HnswBuildScheduler (rebalance prereqs)
- *(vector)* C1 day 1 — AtomicNeighbourList<N> scaffold for lock-free HNSW
- *(bench)* R700+R704 — coordinode-bench harness + ann-benchmarks SIFT1M adapter (Stage 1)
- *(swarm)* multi-source rarest-first segment download driver
- *(swarm)* source-selection scoring for swarm transfer
- *(swarm)* single-source segment transfer driver
- *(swarm)* streaming piece decode + zstd transfer encoding
- *(swarm)* rarest-first piece scheduling state
- *(swarm)* segment piece model for swarm transfer
- *(wire)* per-database inter-node security context
- *(wire)* establish inter-node peer identities
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider

### Documentation

- *(client)* scope what an unreachable endpoint ends a call with
- *(client)* describe the error of a client that cannot connect
- *(client)* an unsent cancel leaves the outcome unknown
- *(client)* say which transaction errors end it
- *(client)* publish only the touched accounts, after the race is seen
- ordinary commands wait within their statement time
- *(license)* apache-2.0 for driver and proto
- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- *(cluster)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(cluster)* document online-during-rebuild policy
- *(cluster)* document the migration planner
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting
- state design reasons instead of citing other codebases
- drop internal ids from core, modality, site theme and examples
- *(core,embed)* replace leftover document stand-ins in comments
- *(core)* drop internal ids and document paths
- *(embed)* describe the watermark's debt and the published prefix
- *(embed)* keep the routed test's timeout comment to what is known
- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group
- *(cypher)* describe label scans over the label lookup
- *(cypher)* describe temporal reads and unique scope in the reference
- *(embed)* resolve the RestoreError links in Database::restore
- *(server)* drop internal ids and document paths
- *(embed)* drop internal ids and document paths
- state the rules in source comments instead of pointing at a local file
- fix broken and private intra-doc links
- *(test)* stop the vector-filter test claiming an acceleration it lost
- *(test)* correct what the forced-offload end-to-end test covers
- *(temporal)* R172c/R172d temporal-node mutation surface + NOT predicate test
- *(storage)* resolve intra-doc links to their owning type
- *(modality)* fix a broken link in the blob store docs
- *(modality)* drop internal ids and document paths
- *(modality)* 100% method doctest coverage + remaining bench groups
- *(modality)* # Examples doctest on every non-trivial public method
- *(modality)* README + doctests + concurrency tests + benches
- *(query)* drop the type-keyed index reason from relabel
- *(query)* drop internal ids and document paths
- *(raft)* drop the closure docs' link to a crate-private type
- *(raft)* name the feature-gated holder listing without a link
- *(raft)* drop internal ids and document paths
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(replicate)* stop linking a private constant from public docs
- *(search)* state what settling a scope costs
- *(storage)* say what an endpoint's reported usage counts
- *(storage)* state what the held-namespace timeout showed
- *(storage)* name no private item in persist_at_stop's documentation
- *(storage)* say which compactions a stop still waits for and what still writes
- *(storage)* say a barrier's panic is a failure only where panics unwind
- *(storage)* point intra-doc links at the methods' owners
- *(storage)* link a table's creation stamp to where it comes from
- *(storage)* drop links to private items and stray table text
- *(storage)* describe the node history partition without a dash
- *(storage)* name a private helper without linking it
- *(storage)* describe a lost frame without linking a private item
- *(storage)* drop a public link to a private constant
- *(storage)* state the durability invariants instead of their ids
- *(storage)* drop internal ids and document paths
- *(vector)* drop internal ids and document paths
- drop internal task and decision ids from four modules
- *(vector)* bulk_build path and follow-up boundary
- *(vector)* C3 day 6 — record measured 14.6× speedup in bench doc

### Fixed

- *(server)* fill a reset backup's directory before its mode is set
- *(server)* create a reset backup's copies with their source's mode
- *(server)* refuse a reset backup inside its endpoint by any path
- *(raft)* sync a reset's removals and backup on Windows too
- *(session)* take a rest out of its place before it runs
- *(server)* keep cancel and worker handover for reads in place
- *(server)* reuse a given-up unary statement's pool place
- *(server)* cancel a unary statement whose client leaves
- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
- *(raft)* refuse a member alone that lost entries, reset it offline
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(server)* run a cursor's pages under its statement's budget
- *(query)* look a table row up by its key on a cursor's first page
- *(query)* read a node by id on a cursor's first page
- *(client)* end a request whose body fails before it is sent
- *(client)* keep every ready request frame and write each request once
- *(client)* pass on a read the dead connection never took
- *(client)* keep the rollback of a commit never queued
- *(client)* refuse a commit after an interrupted statement
- *(query)* let a linearizable read wait for its view to hold its barrier
- *(client)* name every reason the server sends
- *(storage)* a commit without writes answers with what its view saw
- *(client)* refuse a passed-on read whose time already ran out
- *(client)* keep the statement time and readiness on every path
- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel
- *(server)* hold one change batch per stream and name labels by identity
- *(storage)* deliver blob owner changes and refuse unknown components
- *(server)* send timestamps as timestamps, signed
- *(session)* a Cypher SET changes its own session, not the database
- *(server)* default the write concern to majority
- *(server)* give paths and multi-vectors their own wire type
- *(ci)* teach the changelog splitter the current heading layout
- *(client)* generate proto bindings at build time, drop stale proto_gen
- *(build)* strip \\?\ UNC prefix from canonicalize() on Windows
- *(ci)* resolve release-plz cargo package failures for coordinode-client
- *(client)* add replication proto module and new ExecuteCypherRequest fields
- *(client)* use publish.workspace = true (consistent with other crates)
- *(client)* add tokio-test dev-dep; remove stale execute_cypher_annotated reference
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(core)* take a node value for a copy only when its header reads
- *(core)* read every label schema field in the implication views
- *(storage)* run a copy count without timers or tree passes
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* scope label schema claims by namespace
- *(embed)* wait on events, within the statement's own time
- *(consistency)* a write's acknowledgement spends its statement time
- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* never apply a nested write of release 0.10
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(document)* a path through a list names an element by its position
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it
- *(storage)* take a change read's working memory before allocating it
- *(storage)* charge a cut's clipped bounds and real scan state
- *(storage)* bound a cut entry's memory as a whole
- one-cut admin backup, exclusive bounded restore
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(query)* read only views every commit below is applied at
- *(storage)* report a write of unknown outcome as such
- *(index)* bound held memory in claim restating and the report queue
- *(index)* reserve room only for claims not held yet
- *(index)* keep a claim's charge only on what is kept
- *(index)* charge unique claims and checks for as long as they live
- *(index)* count a unit's derived fan-out before expanding it
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* charge an element's encoding room before it grows
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(schema)* bind a label's first use through the ordered log
- *(query)* charge exact dedup memory before allocating it
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(embed)* move a constraint kind's fields into the wire
- *(embed)* carry a constraint kind as typed bounded fields
- *(raft)* answer writes a leader can no longer commit
- *(storage)* apply each recovered cache write once
- *(storage)* land a volatile write once, through the log
- *(storage)* mark a partition capture with the engine format
- *(server)* carry a session cancel to the leader and charge merges
- *(raft)* fence follower cuts with a closed bound
- *(query)* search temporal labels at their valid state
- *(core)* key an edge discriminator by its complete value
- *(cluster)* a member at an older version than its group is behind
- *(schema)* hold a strict temporal label's schema on every version
- *(query)* keep undeclared properties where reads find them
- *(core)* draw proposal ids from a fresh range per process
- *(core)* encode node records canonically
- *(embed)* rebuild the planner's counters after a restore
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* gate every write path + typed propagation to gRPC client
- *(query)* TTL scope=Subtree now deletes target_field, not anchor
- *(storage)* stop sealing a small memtable for a sealed backlog
- *(session)* observe waiting places without taking one
- *(embed)* build the follower test helpers only with replication
- *(replication)* bind writes to definitions in force when the follower starts
- *(replication)* take up index definitions applied before the follower subscribed
- *(embed)* keep the vector watermark's debt until a fold proves it
- *(embed)* bring the vector watermark up when a folded commit withdraws
- *(routing)* end a settlement wait with its stream, decide it once
- *(session)* end a read at its time while its answer waits
- *(embed)* tell a racing upload attempt the outcome of its operation
- *(query)* answer member introspection on the member asked
- *(query)* refuse a paged read whose view is below its causal bound
- *(server)* a change stream writes nothing to the log
- *(replicate)* drop change stream heartbeats once a member stops
- *(storage)* close and remove dropped namespaces on a reaper thread
- *(storage)* remove dropped namespaces' files off the apply
- *(raft)* let an applied commit stop holding later ones back
- *(storage)* keep a namespace's views clear of others' commits
- *(query)* move an index build on the records as read
- *(storage)* tell namespaces apart in commits in flight
- *(query)* protect only nodes a read for update read
- *(query)* protect every node a read for update yields
- *(query)* answer a dropped namespace's statements as unknown
- *(embed)* classify keyset paging after index selection
- *(embed)* classify keyset paging on the plan that runs
- *(embed)* give a namespace its label lookup before it serves
- *(embed)* a start decides to open where it publishes its transaction
- *(routing)* a routed begin keeps its deadline and cancel to the open
- *(embed)* admit a durable causal read once its bound is synced
- *(embed)* wait for a durable causal bound to sync
- *(storage)* auto-commit waits for its own holder, in turn
- *(routing)* hand the member's fixed end to its executor
- *(routing)* end a routed statement by one deadline on its member
- *(schema)* cover an activation above a commit in flight
- *(text)* each namespace keeps its text indexes apart
- *(server)* read a node's version on the read's snapshot, not its receipt
- *(server)* keep a read's own snapshot until its versions are read
- *(embed)* wait out a bound's commit in flight on a member
- *(embed)* a group member reopens with its consumer registrations
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* date a definition of unknown commit once per group
- *(storage)* keep each record's revision through rewrites
- *(replication)* serve a read here when its target has no room
- *(embed)* refuse a readiness wait the clock cannot end
- *(embed)* decide a catalog statement by its own right
- *(query)* refuse AS OF times before the epoch or not yet reached
- *(storage)* remove a dropped namespace's directories once its trees close
- *(storage)* keep each namespace's cache, taps and feed apart
- *(storage)* repair every namespace's trees by tree, not by partition
- *(storage)* copy kept labels and label names only within their room
- *(storage)* bound a change read's memory where it is held
- *(storage)* bind every node change's labels and type interpretation
- *(embed)* refuse a projection batch that does not continue it
- *(embed)* report a storage memory stop as a budget refusal
- *(query)* remove a relationship property on REMOVE
- *(storage)* keep the stamp a table creation got
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* end a checkpoint's journal copy at its pins
- *(storage)* hold a table operation whole against a checkpoint
- *(storage)* take a checkpoint from pinned trees, without a flush
- *(embed)* record a cursor with the plan its pages ran with
- *(embed)* build the transaction-end probe only for replication tests
- *(storage)* bound a cut's reads by the caller's budget
- *(storage)* qualify a group member's cut by its scope's tree
- *(storage)* bound a state cut by scope, settled entries and bytes
- *(storage)* refuse a cut whose view the store does not hold
- *(storage)* rerun journal reclamation on real grounds only
- *(storage)* keep charging what a failed checkpoint left
- *(storage)* wake a flush refused for room without a lost wakeup
- *(storage)* seal the replay floor and the records a rebuild keeps
- *(raft)* read a stored commit ceiling off the async runtime
- *(storage)* read a checkpoint's replay floor without opening it
- *(storage)* settle the Schema tree before the open reads it
- *(storage)* material accounting in a tree of its own
- *(query)* a vector index is its build's from registration
- *(storage)* owe the manifest write a deferred flush leaves to its barrier
- *(embed)* rebuild an index a build is filling instead of following a change
- *(query)* a cancelled vector build folds nothing further
- *(embed)* stop the running build before a rebuild writes its index
- *(query)* tell carried columns from an aggregate named like one
- *(query)* carry an entity grouped under two aliases once
- *(query)* keep a grouped node's properties through aggregation
- *(embed)* wait for a standalone causal bound without a thread
- *(embed)* end a read's leadership proof with its operation
- *(routing)* run a rollback on a member out of slots
- *(embed)* end a standalone start's causal wait with its cancel
- *(embed)* end a causal wait with its operation
- *(raft)* meet a causal position at its applied prefix
- *(raft)* let an entry close the commits it carries
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(embed)* a label's first node is no change for search indexes
- *(query)* count deleted implied labels and allow redundant implications
- *(query)* refuse readers of an index still following a change
- *(query)* activate an implication change once search follows it
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* check every field of an integrity record read for its state
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(index)* bind text settling to one revision and one catalog state
- *(index)* write text documents under the interpretation held
- *(index)* judge a label's carriers by the view's own catalog
- *(index)* bind a text read to the interpretation its index holds
- *(query)* defer only the retyped nodes' index entries in RETYPE
- *(embed)* outwait the commits in flight before re-running a statement
- *(vector)* draw each HNSW level once and finite
- *(raft)* refuse a member without its vote with a typed error
- *(storage)* serve a rebuilt tree's history above its copy's floor
- *(storage)* refuse a rebuild from a damaged checkpoint copy
- *(storage)* rebuild a partition at its original seqnos
- *(storage)* rebuild a table only from provable state
- *(embed)* finish an interrupted table rebuild on open
- *(query)* plan subqueries with the index access paths
- *(query)* keep rows without a vector in a vector ordering
- *(query)* order by variables the projection drops
- *(storage)* capture the journal tail after a checkpoint's trees
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(replication)* wait for the leader's address, not pauses
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(storage)* refuse a hard limit below the supported minimum
- *(raft)* separate entropy from tls selection
- *(embed)* constrain pure-Rust parser closure
- *(query)* [**breaking**] bound SQL without native helpers ([#72](https://github.com/structured-world/coordinode/pull/72))
- *(embed)* stop routed statements when their session drops
- *(embed)* refuse a routed reply past the bound instead of queueing it
- *(embed)* bound what routed commands hold on the executing member
- *(embed)* send a write to the leader before it runs elsewhere
- *(routing)* end a routed answer with its last frame
- *(routing)* send a routed answer as it is produced
- *(embed)* every member reaps idle transactions
- *(embed)* bound a routed error before encoding it
- *(storage)* tell a group member's store by its bound consensus log
- *(storage)* make the journal's retirement into a group restartable
- *(storage)* refuse a group member's store an own journal
- *(embed)* release the store before a member's shutdown returns
- *(embed)* let the catalog decide an owned index name in packages
- *(storage)* let a catalog commit wait for a claim in flight
- *(storage)* scrub blob files and tune local journal compaction
- *(query)* answer that an object exists from durable records
- *(storage)* never copy a checkpoint over a file it holds
- *(storage)* keep a node's own records across a rebuild
- *(query)* register a vector index generation once
- *(backup)* restore JSON floats bit for bit
- *(query)* a label scan arms no use guard on the lookup's copy
- *(storage)* refuse a write over a moved index binding as a conflict
- *(embed)* run an auto-commit statement again after a refused commit
- *(query)* refuse a duplicate trigger name as an existing object
- *(index)* bind writes to a definition compaction has settled
- *(storage)* read a record's latest value at the present
- *(query)* decide index mark durability in the order of its removal
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(index)* check a unique entry's holder against its record
- *(search)* parse the documented text query language
- *(search)* highlight the words a fuzzy search matched
- *(query)* leave a build the member cannot take to the leader
- *(reads)* reuse the statement schema view
- *(search)* match every word a text prefix starts
- *(embed)* fence the vector freshness watermark at a cut
- *(embed)* keep a failed index fold out of later releases
- *(storage)* let a catalog change wait for admitted writers
- *(server)* list labels from the counters, under a read lock
- *(query)* stop and join index build executors when a database closes
- *(storage)* wait for every older transaction in an index build
- drop the upgrade path from 0.6 stores
- refuse to open over unreadable index and consensus state
- *(index)* refuse to open over an index catalog record it cannot read
- *(index)* release the build config lock before backfilling
- *(search)* search a transaction's own uncommitted writes
- *(search)* answer unfolded writes exactly instead of waiting
- *(vector)* maintain vector indexes from committed writes
- *(search)* drop debug output from the text worker
- *(search)* maintain text indexes from committed writes
- *(schema)* hold every uniqueness as a constraint owning its index
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(storage)* return a transaction's prefix scan in key order
- *(server)* explain the plan ExecuteCypher runs
- *(query)* match and write every label of a node pattern
- *(query)* find an unlabelled temporal traversal target
- *(restore)* [**breaking**] keep every NodeId, refuse issued ones, restore schema and indexes
- *(query)* bind the TRANSFER EDGES edge variable during analysis
- *(query)* say why a temporal write is refused, without internal ids
- *(vector)* maintain replica indexes from applied entries
- *(vector)* offline an index whose build cannot start
- *(vector)* build indexes from a tap of applied writes
- *(storage)* rebuild from what the checkpoint trees hold
- *(storage)* survive a crash inside a partition rebuild
- *(storage)* replay the embedded journal by per-partition coverage
- *(deps)* require the lsm-tree release the code needs
- *(query)* answer a past timestamp only from history
- *(storage)* recover the journal segment a killed process left open
- *(storage)* report damaged planner statistics
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(txn)* validate against the view a transaction read, not its timestamp
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(query)* create the edge of a path with anonymous nodes
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly
- *(vector)* give the index ownership of its background build
- *(storage)* oplog trim guarded by durability and checkpoint floors
- *(query)* fail arithmetic that has no answer instead of guessing
- *(query)* keep a computed grouping key through the projection
- *(cluster)* refresh follower interner on entry apply
- *(embed)* replicate field interner through the pipeline
- *(embed)* route cypher writes through the injected pipeline
- *(test)* rewrite rabitq-2bit wiring test on dense clustered data
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(storage)* capacity scanner counts every endpoint file, not only SSTs
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(embed)* add missing target_field to ComputedSpec::Ttl in integration tests
- *(ci)* bring the side lockfiles along and wait for a held copy book
- *(modality)* build an allocation on the allocator as read
- *(modality)* serve a temporal node copy for its own revision
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them
- *(storage)* keep the published conditions to a caller's version
- *(storage)* route a node's later change by the labels its earlier left
- *(query)* charge every tuple expansion of index checks and conflicts
- *(index)* read a check's reason stored as bytes as the record does
- *(index)* keep a value's ownership revision while it is held
- *(index)* reap expired members kept in selection parts
- *(storage)* answer a blob write only once it is durable
- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(storage)* fold node deltas into a whole write of the same node
- *(storage)* hide rows a transaction deleted from its scans
- *(modality)* refuse an unresolved temporal edge type on every write
- *(schema)* read a schema's pointer and body from one snapshot
- *(query)* finish a vector build under writes that never pause
- *(storage)* keep adjacency operands in the order they were staged
- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(modality/spatial)* real curve windowing in scan_within_bbox
- *(index)* register the definition stored now with its own version
- *(query)* end a dropped namespace's builds as cancelled
- *(storage)* hold the table set still at a checkpoint's cut
- *(query)* stop a build's owner under the table lock
- *(query)* bound a grouped entity's copy by its charge, unallocated
- *(query)* charge a grouped entity's columns before copying them
- *(index)* read a reconciliation page at one snapshot in every mode
- *(index)* bind text interpretations to their installation
- *(index)* refuse a change until the previous one is folded
- *(vector)* rank distances in a total order, ties by id
- *(query)* drop an index report of damage that is already repaired
- *(query)* rescan when the history under a build's snapshot is released
- *(query)* rescan a vector build whose partition was replaced before its scan
- *(index)* never register an index dropped since its publication
- *(query)* report the outcome an index check recorded
- *(query)* register a text index generation once
- *(index)* stop a check whose generation the index left
- *(query)* never lift a failed index mark by touching the disk again
- *(query)* treat an index mark whose removal failed as unknown
- *(query)* end a vector build at its ready mark
- *(query)* mark a built vector index ready after its tail fold
- *(query)* keep the edge discriminator in the query fingerprint
- *(vector)* mark an index ready only at a build's handover
- *(raft)* settle membership and shutdown under load
- *(query)* filter anonymous edges on inline properties
- *(query)* treat Windows and Unix source paths as one call site
- *(search)* index compound words in chinese text
- *(query+server)* query faults answer INVALID_ARGUMENT; sort keys go flat
- *(query)* report a call to an unknown function
- *(query)* persist SET on a relationship bound by MERGE
- *(query)* stop a path element borrowing the previous one's properties
- *(query)* search every relationship type in an untyped shortestPath
- *(query)* give path elements their properties in comprehensions
- *(query)* write relationship properties on SET r += and SET r =
- *(query)* preserve edge whitespace in string literals
- *(query)* continue a later MATCH from an already-bound node
- *(query)* resolve inline node-property filters against outer bindings
- *(query)* default new HnswConfig fields in vector_registry
- *(query/server)* preserve CapacityExhausted type through Cypher pipeline → gRPC
- *(storage)* R172b safe-reject for B-tree index scan + log HNSW snapshot gap
- *(clippy)* resolve 11 warnings on Rust 1.95
- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* implement percentileCont/percentileDisc with correct percentile arg
- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops
- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(query)* skip Subtree removal when target_field already absent
- *(query)* short-circuit reap_label when Subtree target_field_id unresolved
- *(query)* log error when Subtree target_field_id unresolved
- *(query)* skip Subtree deletion when target_field_id unresolved
- *(query)* store and check edge properties in MERGE relationship (G075)
- *(executor)* support MERGE relationship patterns (G069, G070, G072)
- *(query)* track OCC read-set in parallel traversal path (G067)
- *(raft)* let the apply gate go while the next entry is not ready
- *(raft)* refuse a write stamped while not leading
- *(raft)* stamp only under the leadership that was ready
- *(storage)* bind the consensus log's tree by name after an install
- *(storage)* bind only the replaced trees when installing a snapshot
- *(raft)* keep a causal wait awake across a withdrawal it just missed
- *(raft)* read the live heartbeat timer for the shutdown target
- *(raft)* hand over on shutdown only to a voter heard from lately
- *(raft)* keep the catch-up of a member with peers
- *(raft)* keep a member alone open past losses its data holds
- *(storage)* close the consensus log without a sync of its own
- *(storage)* wake no one for a commit already landed
- *(raft)* give a waiting write's proposal permit back at its commit
- *(server)* count unrouted gRPC paths under one label
- *(raft)* learn the membership when a voter is taken for a learner
- *(raft)* mark a repeated proposal for readers of the log
- *(raft)* sync every log purge point again
- *(raft)* read the log and wait on the disk off the runtime workers
- *(raft)* form a group around existing data however slow its snapshot
- *(raft)* carry every namespace through applies and snapshots
- *(raft)* end an append stream at a request it cannot read
- *(storage)* cover a visible raft write in the receipt
- *(storage)* read the stored closure for an offline group cut
- *(raft)* pace retries to a peer that refuses the stream
- *(raft)* settle joins and transfers on openraft 0.10
- *(raft)* hand leadership to the voter heard from last among equals
- *(raft)* a follower below its disk reserve takes no committed entries
- *(storage)* hold collection at the group's closed bound
- *(storage)* answer no commit ceiling while the Schema tree is owed
- no blocking file, sleep or wait calls on async paths
- *(storage)* closure ledger in the reserved keyspace
- *(raft)* end a leadership transfer once another member leads
- *(raft)* wait longer for a leadership transfer on a loaded host
- *(storage)* keep each log prefix's commit ceiling exactly
- *(raft)* hand over again a sealed commit its own entry closed
- *(raft)* end a member's append stream when it stops
- *(storage)* keep member records from making closing entries due
- *(storage)* stop the log at its first failed write
- *(storage)* never found a new domain over retained history
- *(cluster)* take a replacement's membership only once committed
- *(cluster)* check both members of a replacement in one view
- *(cluster)* fence a replacement on the membership it checked
- *(cluster)* apply each change to a joint config left behind
- *(cluster)* start every membership change from a single config
- *(cluster)* resume a change left in its joint configuration
- *(cluster)* refuse a joiner on another member's store as a join
- *(raft)* bind promises to a member, write copy durably
- *(raft)* keep the purge point and a loss with the vote; replace a member
- *(raft)* keep a second copy of the member's vote
- *(tls)* [**breaking**] require explicit host selection
- *(raft)* count the snapshot trigger as engine work until its task ends
- *(raft)* send a snapshot chunk as one binary blob
- *(raft)* keep snapshot captures on the engine's filesystem
- *(raft)* reopen an enrolled member as a member
- *(raft)* count blocking work holding the engine at shutdown
- *(raft)* a member that lost committed entries rejoins without a vote
- *(storage)* recover oplog segments that lost writes mid-log
- *(cluster)* admit foreign-domain SVIDs as clients
- *(storage)* bound a Raft generation history by its applied entries
- *(raft)* take a snapshot when the log grew, never on a clock
- *(cluster)* restart a member that holds its group's data
- *(cluster)* count only reachable voters toward a version majority
- *(raft)* keep acknowledged writes across a restart over a snapshot
- *(storage)* record a directory's migration only when its open succeeds
- *(server)* stop reporting ready once consensus has stopped
- *(raft)* let a purge below what is already purged do nothing
- *(raft)* keep snapshots in a file, not in memory or the store
- *(raft)* wait for leadership transfers and checkpoints to finish
- *(raft)* bound the linearizable lease read by the fence timeout
- *(raft)* honour the limiter bypass for every write concern
- *(raft)* publish the applied index when a snapshot is installed
- *(cdc)* stream applied Raft log entries from the log's own files
- *(raft)* stop without waiting on a group that is gone
- *(raft)* wait out snapshot work on shutdown
- *(storage)* [**breaking**] name the upgrade path from 0.6 stores
- *(replicate)* repair partitions at an exact raft position
- *(raft)* build snapshots from a capture at their log id
- *(raft)* resume and purge the raft log by per-tree apply coverage
- *(storage)* cover columnar tables in recovery and in snapshots
- *(raft)* wait for the previous membership change to commit
- *(cluster)* publish existing data as the group's base state
- *(raft)* publish own address before adding a peer
- *(storage)* commit w:0 writes through the log
- *(raft)* bind gRPC listener eagerly and free the port on shutdown
- *(raft)* stop the volatile-write drain panicking off-runtime
- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* update raft build.rs proto path and deny.toml format
- *(storage)* a refused open removes the lock files it created
- *(replicate)* hold a new consumer's position while it registers
- *(replicate)* keep heartbeats from ending change streams
- *(cdc)* age a consumer's lag from committed work only
- *(cdc)* wake a parked stream when its registration changes
- *(replicate)* keep heartbeats visible while their write is in flight
- keep heartbeats of a failed flush, lsm-tree 5.11.10
- *(storage)* clear corrupt partition physically before repair reinstall
- *(replicate)* physically replace corrupt tables on repair
- *(search)* keep a landed text commit when the reader lags
- *(search)* commit the scope epoch with the documents
- *(search)* keep text statistics to what readers see after a failed write
- *(search)* run a text prefix as a term range
- *(search)* refuse writes after a lost text-index writer
- *(search)* carry no fictitious birth time in text documents
- *(search)* score full-text against the live documents only
- *(ci)* replace cargo test with nextest, fix CJK env var race
- *(server)* stop consensus before draining connections
- *(session)* reserve a command's last answer before its slot is freed
- *(session)* pass a cancelled command's place on in its lane
- *(session)* end a command's wait for its turn with its cancel
- *(session)* let a start's cancel and wait span its whole begin
- *(session)* open a commit's own transaction in the commit's slot
- *(session)* stop an autonomous statement when its stream closes
- *(session)* give a command's slot back before its last answer
- *(session)* answer a commit repeated while it resolves
- *(session)* run statements under their settings on the unary path
- *(session)* answer a failed statement with its real status
- *(session)* run blocking cursor work off the async worker pool
- *(storage)* keep a re-bound consensus member flushing its log
- *(storage)* flush in portions that fit a capped endpoint
- *(storage)* cascade a columnar table's tables off a full endpoint
- *(storage)* read the latest across a partition replacement
- *(storage)* reclaim a sealed segment once its entries applied
- *(storage)* carry rows written as cells through lsm-tree 8.1 history
- *(storage)* bound the threads a stop runs its tree barriers on
- *(server)* start no compaction once the server stops
- *(storage)* read nothing of the disk on a namespace drop's apply
- *(storage)* keep a slow namespace removal from holding later closes
- *(storage)* hand the reaper only drops whose files remain
- *(storage)* give each namespace its own open and close turn
- *(storage)* resolve access changes in builds without tenancy
- *(storage)* wait only for a namespace's own open transactions
- *(storage)* keep a skipped unit's answer on replay
- *(storage)* skip a dropped namespace's command at apply
- *(storage)* take a stage's elapsed time before the series lookup
- *(storage)* lose no copy count request to a running portion
- *(storage)* bound a local journal purge before listing trees
- *(storage)* address member-local records by tree
- *(storage)* never drop a compaction request
- *(storage)* resume change feed reads near their frame
- *(storage)* account every applied entry in the closure ledger
- *(cdc)* never keep a selection short of an event
- *(storage)* replace a partition's content in one step
- *(storage)* a page of a cut charges only what it holds
- *(ci)* public docs, bench lockfile, platform paths in a test
- *(storage)* hold a caller's index binding after the engine bound it
- *(migrate)* prove a version only by a write the apply took
- *(migrate)* prove a version by its unit and refuse unstamped stores
- *(storage)* a cursor at the end follows every entry applied before it
- address the code analysis findings on main
- *(storage)* leave the open allowance to a store full of client writes
- *(storage)* bind a stored ceiling read to its ledger installation
- *(storage)* capture a checkpoint at one cut of the commit clock
- *(storage)* clip a cut's range deletes to its scope
- *(storage)* wake a failed journal reclamation when room returns
- *(storage)* remove a checkpoint that failed partway
- *(storage)* keep the recovery reserve's margin beside two starts
- *(storage)* charge the staged Schema copy before it is written
- *(storage)* read history before the binding when founding
- *(storage)* end a wait's waker registration with the wait
- *(storage)* keep the memtable start debt crate-private
- *(storage)* admit a write into an empty memtable for its flush
- *(storage)* count a flush allowance per memtable in the debt
- *(storage)* hold a value per instant while its unique index is built
- *(storage)* admit the commit timestamp a stamped key carries
- *(storage)* map a bound too short for a slot past the whole slot
- *(storage)* refuse only a change of what a typed label implies
- *(storage)* decide a schema read from the current state
- *(storage)* save the consensus state below half the space reserve
- *(storage)* name the key a pending-commit conflict is about
- *(storage)* close a dropped table's tree before removing its folder
- *(storage)* admit promise copy writes as recovery work
- *(storage)* let blob collection run below the free-space reserve
- *(storage)* flush and capture a table only while it lives
- *(storage)* no table file is made in a folder being dropped
- *(storage)* a second drop of a table drops the same table
- *(storage)* hold a table name until its drop finishes
- *(storage)* open a checkpoint on its clock, never compacted
- *(storage)* roll back a torn manifest tail instead of repairing
- *(storage)* sync a new journal segment's directory
- *(storage)* recover lost writes inside a sealed oplog segment
- *(storage)* keep oplog segments inside the retention window
- *(storage)* hold the retention window from the first watermark
- *(storage)* admit a replacement's writes like any other write
- *(storage)* announce an applied entry before a reader can see it
- *(storage)* release commit claims where the writes land
- *(storage)* flush memtables sealed while the queue was full
- *(storage)* keep the timeline docs free of private links
- *(storage)* sample the partition footprint without capacity limits
- *(storage)* bound the time-travel horizon by data partitions only
- *(server)* record the consensus and compaction metrics the server describes
- *(storage)* read the oplog tail without decoding the last sealed segment
- *(storage)* never serve a tiered-cache value a later write replaced
- *(cdc)* refuse a resume past purged log instead of skipping
- *(storage)* enforce version conditions on unwritten keys
- *(storage)* skip delete-pending files in retention stats on Windows
- *(server)* report an unusable storage topology instead of panicking
- *(storage)* keep the raft coverage reset tombstone below its base
- *(storage)* open a partition whose L0 holds more than 255 runs
- *(txn)* close the window between validating a write and applying it
- *(txn)* count an instance bound over the attempt's own entries
- *(storage)* refuse a counter that leaves i64 or arrives corrupt
- *(storage)* stop compaction losing merged writes
- *(storage)* open when the clock restarts behind the floor
- *(storage)* adopt per-key mvcc retention
- *(storage)* handle weak tombstones in changed-keys scan
- *(storage)* recover from a segment left behind by an interrupted write
- *(storage)* columnar table registry uses the engine filesystem backend
- *(storage)* scrub collects block corruption instead of aborting
- *(backup)* flush memtables before creating a checkpoint
- *(storage)* defer capacity-scanner first tick by interval to close warm-load race
- *(vector)* keep a node reachable when its neighbours retire together
- *(vector)* relink a node whose neighbour retires mid-link
- *(vector)* select an insert's links by the heuristic on every metric
- *(vector)* keep every HNSW node reachable when lists fill
- *(vector)* keep cosine exact for every finite vector
- *(vector)* keep concurrent HNSW inserts apart from their neighbours
- *(vector)* leave no node unreachable after a build batch
- *(vector)* stop a removed node being a result before its count drops
- *(vector)* hand the entry point to an updated node, seed reorder at it
- *(vector)* keep node metadata at stable addresses
- *(vector)* recompute neighbour edits after a lost CAS
- *(vector)* publish layer-0 neighbour lists whole
- *(vector)* build large insert_batch in rounds
- *(vector)* publish upper-layer neighbour lists whole
- *(vector)* keep a reinserted HNSW node reachable
- *(vector)* silence unused_unsafe in distance kernel bench
- *(vector)* require results full before terminating HNSW search
- *(vector)* reconstruct ‖x‖ from IVF code header for cosine rerank
- *(vector)* track f32 distance in HNSW results-heap, RaBitQ in frontier
- *(vector)* RaBitQ per-vector correction scaling (chroma-style)
- *(vector)* build HNSW on exact f32, only use RaBitQ at search time
- *(vector)* apply-phase backfill keeps closer candidates over incumbents
- *(vector)* HNSW search beam must be at least k for any caller
- *(vector)* preserve back-edges when neighbour list is at M_MAX0 cap
- *(vector)* dedupe duplicate ids within insert_batch + proptest stress
- *(vector)* update HNSW graph position when node vector is overwritten (G082)
- *(swarm)* record per-piece transfer encoding in segment manifest
- *(wire)* end a waiting read when node connections close
- *(server)* close peers' connections once consensus stops
- *(crypto)* qualify isolated transport providers
- *(build)* keep aws-lc out of the server binary
- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker
- *(client)* send a ready unary request in one write
- *(client)* send unary calls without cloning the channel client
- *(client)* send a routed read without copying it
- *(core)* specialize proposal projection
- *(txn)* restate bound trends by moving the claims
- *(query)* read a node's schemas once per write
- *(query)* hashed exact DISTINCT, grouping and UNION
- *(index)* project, checksum and bind index check passes
- *(storage)* defer the log sync of volatile writes, not the write
- *(query)* stream node scans within the statement budget
- *(storage)* keep five minutes of MVCC history by default
- *(query)* reap every TTL target in one read of the shard
- *(query)* write a top-level SET as a property delta
- *(storage)* admit bounds by the way writes move the count
- *(stats)* incremental node/label counters replace the statistics scan
- *(codec)* switch UidEncoder/Decoder to StreamVByte Coder1234
- *(query)* reuse adjacency key buffer in graph traversal hot path
- *(storage)* wake change watchers only on changes
- *(embed)* time each wait of a statement's admission
- *(raft)* wait for commits in flight by withdrawal, not by timeout
- *(embed)* take a warm point template as the keyset answer
- *(query)* classify keyset paging from the borrowed plan
- *(embed)* give a point slot only to one-equality reads
- *(embed)* keep the point-read slot only for point shapes
- *(embed)* reuse the optimized form of a cached point read
- *(query)* pick an index and keep a lookup without copies
- *(cdc)* select each unit once for every reader of an interest
- *(cdc)* decode each log entry once for every change-feed reader
- *(storage)* take a statement's receipt at its own view
- *(embed)* open a checkpointed store without scrubbing it
- *(embed)* find the bench's written nodes through an index
- *(embed)* split statement cost CPU by thread and process, add I/O
- *(embed)* factor the statement cost measurement
- *(embed)* bench what the advisor costs a statement
- record each statement once, in the database's advisor
- *(storage)* copy a cut's page into budget-charged blocks
- *(embed)* bench the whole cost of ordinary writes
- *(embed)* bench what consumer retention costs
- *(embed)* propose a first use of a name once, not per writer
- *(storage)* keep a transaction's writes in key order
- *(index)* refresh the integrity view without reading the evidence
- *(query)* build only the node properties a statement reads
- *(bench)* declare the label the label-scan bench adds
- *(bench)* measure label kinds on the write path
- *(query)* look the keys of a correlated index join up in batches
- *(query)* look a correlated index key up once per distinct key
- *(index)* check every generation in one sorted pass
- *(routing)* carry routed commands on one session per member
- *(session)* open a transaction with its first statement
- *(routing)* send a routed answer's ready events as one message
- *(schema)* prove a package's labels in one certification
- *(storage)* flush the device only where recovery needs it
- *(storage)* index registered commits by key
- *(embed)* publish nothing for an unchanged schema definition
- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(storage)* borrow node bytes during decode
- *(index)* read uncovered nodes once per index per commit
- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard
- *(query)* dedup variable-length traversal target emission
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(embed)* plan cache — skip parse + analyze + build_logical_plan on repeats
- *(executor)* cache schema label per node per statement (R-API6)
- *(storage)* probe an empty write buffer without a key copy
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(txn)* decide a live endpoint without reading its record
- *(storage)* let a counter chain fold before its base is known
- *(txn)* coalesce counter deltas per key in the transaction buffer
- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix
- *(modality/spatial)* G101 infrastructure — adaptive bailout disabled pending upstream lsm-tree seek primitive
- *(modality/spatial)* Z-curve subrange decomposition (G101)
- *(query)* name projected columns once per statement
- *(query)* rewrite plan operators in place
- *(query)* read a property column without allocating
- index partition trees by discriminant, share index definitions
- *(storage)* flush columnar tables in the background
- *(query)* pass over other labels' records by their labels
- *(query)* write a change carrying most of a record whole
- *(query)* demote per-super-node traversal log to debug
- *(query)* index-scan a lifted correlated endpoint lookup
- *(traverse)* avoid per-edge row clone at the source frontier
- *(traverse)* skip write-buffer probe key when buffer is empty
- *(traverse)* drop per-read copy and pre-size fan-out buffer
- *(query)* expand each node once in variable-length traversal
- *(query)* faster hashing and frontier dedup on graph traversal
- *(query)* index point-lookup for correlated equality keys
- *(raft)* close past commits the leadership appended
- *(raft)* time the causal wait by the branch that waited
- *(raft)* mark the applies seen only where a causal wait sleeps
- *(storage)* keep side-by-side barriers to a member's stop
- *(storage)* drop two device syncs that guard nothing
- *(raft)* log slow log groups from the write tail
- *(raft)* time the log sync phases under stage timing
- *(storage)* read free space off the write path
- *(storage)* search a batch entry's seals, not scan them
- *(raft)* record the committed index off the raft core
- *(raft)* write the log from its sync thread, not the raft core
- *(storage)* leave a journaled tree's flush syncs to a barrier
- *(storage)* publish where the oplog starts instead of listing it
- *(raft)* O(delta) incremental snapshot via changed-keys scan
- *(cdc)* answer a consumer's progress age without rereading the log
- *(cdc)* recheck a registration only after a write to it applies
- *(replicate)* leave floor raises to the background sweep
- *(session)* watch the closed stream in place of a task per command
- *(session)* answer held rows without the blocking pool
- merge faster commit closing into main
- *(storage)* run every tree's barrier at once when a member stops
- *(storage)* run the trees' persist barriers side by side
- *(storage)* name the early writeback size on solid-state media
- *(storage)* start early writeback by the media flushes land on
- *(storage)* start no early writeback of a table being written
- *(storage)* create log segments without copy-on-write
- *(storage)* keep journal compaction off the commit point's writer
- *(cdc)* read a change-stream page frame by frame
- *(server)* share one log reader across change streams again
- *(storage)* attribute complete-snapshot calls to their caller
- *(storage)* time the complete-snapshot wait under stage-timing
- *(storage)* check snapshot retention of the tree read only
- *(storage)* copy a transaction's snapshot read once
- *(storage)* read a unique value's staged owners by range
- *(storage)* export a generation's history by its own key range
- *(storage)* bench flush and compaction of a table
- *(storage)* keep vector truth values in the block cache
- *(storage)* order tree syncs, flush devices at promises
- *(storage)* finish a generation import without flushing
- *(storage)* hard-link sealed journal segments into checkpoints
- *(storage)* keep no time-travel history of system partitions
- *(storage)* tail the oplog from where the last read stopped
- *(storage)* measure the apply pauses of copies and installs
- *(storage)* measure what apply coverage costs
- *(txn)* wait for a complete snapshot instead of reading behind one
- *(storage)* columnar table readback through the tree-level projected scan
- *(storage)* bench the transactional read wrapper, with numbers
- *(storage)* fold adjacency operands in force_compaction, time-travel safe
- *(storage)* collapse adjacency merge operands into single values
- *(storage)* batch Extra-targeting deltas in DocumentMerge
- *(storage)* parallel memtable writes within write batch (R091)
- *(vector)* reduce four AVX2 blocks vertically
- *(vector)* score exactly only candidates that can rank
- *(vector)* no per-evaluation clear of the reduction stack
- *(vector)* SSE2 exact kernels and cached sums of squares
- *(vector)* keep publication counters on their own cache lines
- *(vector)* batch vector-tier reads through engine multi_get
- *(vector)* prune HNSW back-edges with the diversity heuristic
- *(vector)* size the layer-0 block to the effective neighbour degree
- *(vector)* co-locate neighbours and f32 in one contiguous block, drop SoA neighbour list
- *(vector)* free f32 from contiguous blocks on offload, drop redundant SoA store
- *(vector)* default RobustPrune alpha to 1.15 for cosine builds
- *(vector)* walk inline layer-0 neighbour rows in place during search
- *(vector)* stop eager RaBitQ code indexing on unquantized visits
- *(vector)* cache inverse node norms, multiply instead of divide in cosine
- *(vector)* prefetch next frontier candidate's neighbour ids
- *(vector)* skip per-node RaBitQ lookup in prefetch when codec inactive
- *(vector)* prefetch the full vector span, not one cache line
- *(vector)* bind SIMD kernel pointer once on x86_64
- *(vector)* skip exact re-distance when no quantizer is active
- *(vector)* both-norms fast path for insert pruning distances
- *(vector)* pre-normalise cosine vectors at insert to drop divide
- *(vector)* cache per-node L2 norm to skip per-visit norm pass
- *(vector)* skip RaBitQ+SQ8 chain when neither active
- *(vector)* prefetch top candidate vector after push
- *(metrics)* mark distance kernel implementations inline
- *(vector)* thread-local VisitedPool storage
- *(vector)* wire data_level0 into search prefetch + f32 read
- *(vector)* prefer SoA over inline for f32 vector reads
- *(vector)* read RaBitQ code from InlineLayer0 in cosine search
- *(vector)* read f32 vector from InlineLayer0 in compute_exact_distance
- *(vector)* read layer-0 neighbours from InlineLayer0 in search
- *(vector)* hoist nodes.len() out of search inner loop
- *(vector)* unchecked visited.check_and_mark on search hot path
- *(vector)* SIMD-ify FHT butterfly via AVX2 / NEON with runtime detect
- *(vector)* inline RaBitQQuery bit-planes via SmallVec
- *(vector)* skip prefetch_node_vector entirely on cosine + RaBitQ
- *(vector)* flat rabitq_code_ptr cache eliminates SoA load on prefetch
- *(vector)* split layer-0 neighbours flat + skip f32 prefetch on RaBitQ
- *(vector)* inline RaBitQ code u64 words via SmallVec (D ≤ 256 = no heap)
- *(vector)* prefetch next neighbour's visited counter byte (hnswlib pattern)
- *(vector)* replace results-heap push+pop with peek_mut+swap
- *(vector)* prefetch RaBitQ code in addition to f32 vector
- *(vector)* fused 4-plane AND+popcount kernel for RaBitQ asymmetric path
- *(vector)* cache node norm in cosine rerank to drop per-call norm pass
- *(vector)* replace Gram-Schmidt rotation with FHT-Kac (O(D²)→O(D log D))
- *(vector)* flat contiguous vector store for HNSW distance hot path
- *(vector)* prefetch full vector range (8 cache lines @ d=128)
- *(vector)* pack Candidate/FarCandidate to 8 bytes (u32 idx)
- *(vector)* hoist alloc + cache farthest in HNSW search inner loop
- *(vector)* inline distance dispatch chain end-to-end
- *(vector)* store internal indices in HNSW neighbour lists
- *(vector)* revert x86_64 AVX2 L2/dot/L1 to single-acc FMA shape
- *(vector)* match hnswlib AVX2/512 kernel shape (single-acc, mul+add)
- *(vector)* multi-accumulator SIMD distance kernels + runtime AVX-512
- *(vector)* bit-pack RaBitQExtCode to paper-quoted sizes
- *(vector)* criterion harness for RaBitQ popcount kernel
- *(vector)* SQ8 dequantize into reusable scratch + SIMD
- *(vector)* cache query L2 norm per HNSW search (cosine path)
- *(vector)* C3 day 5b — parallel prune-pass via rayon
- *(vector)* C3 day 5a — dedupe backfill before prune-pass
- *(wire)* size tonic's per-call buffers for small messages
- *(wire)* reuse the zstd contexts across messages

### Refactored

- *(server)* drop the worker handover after a read's portion
- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement
- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
- *(cluster)* one chunk table, shards numbered from 1
- *(storage)* keep history block bounds internal
- *(core)* restore shared proposal decoder
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result
- *(schema)* drop the property uniqueness flag and index adoption
- *(index)* name indexes by stable identity and generation
- *(core)* move delete coalescing to core, operate on mutations
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(core,query)* R165 last raw encoder — Mutation::delete_edge_props typed constructor
- *(modality)* pass a temporal version's record and bounds together
- *(storage)* split the deployment from a namespace's engine
- replace chrono with jiff
- *(crypto)* [**breaking**] share RustCrypto provider
- *(query)* pair the vector registry with its build engine
- *(query)* route remaining plan-build and tracking paths through the frontend
- *(query)* remove the cypher expression evaluator
- *(query)* neutralize DDL clause descriptors
- *(query)* neutralize the entire LogicalOp expression surface
- *(query)* predicate and inline-filter expressions use the neutral IR
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(embed)* read backup edge props via get_props_snapshot
- *(search)* thread Transaction through the SSE token index
- thread storage transaction through stores
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(embed)* execute_cypher_impl is now &self; add shared entry point
- *(embed)* per-call QuerySession replaces self.* save/restore dance
- *(embed)* wrap FieldInterner in Arc<RwLock> on the Database side
- *(tests)* embed + storage migration to in-memory fixtures (Database::open_in_memory)
- *(query/tests)* R166 migration — 4 query test files on dual-FS fixture
- *(embed)* sweep raw encoder usage to LocalNodeStore
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(txn)* install a commit's protections in one place
- *(modality)* split blob data plane from metadata plane
- *(modality)* thread Transaction through spatial, blob, time-series stores
- *(query)* own encrypted-index metadata in a typed store
- *(query)* persist index definitions through the index store
- *(query)* read TTL reaper state through typed stores
- *(modality)* own index definitions in the index store
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)
- *(index)* open a reconciliation page by holding what it carries
- *(query)* neutralize graph-pattern AST in the logical layer
- *(query)* neutralize graph-mutation clause descriptors
- *(query)* neutralize SET/REMOVE items and MERGE NODES strategy
- *(query)* neutralize Sort items and remove dead cypher rewrite passes
- *(query)* UNWIND expression uses the neutral expression IR
- *(query)* LIMIT/SKIP counts use the neutral expression IR
- *(query)* extract scalar-function dispatch from arg evaluation
- *(query)* evaluate binary/unary ops on the neutral operator IR
- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- *(query)* split execute into commit and no-commit entry points
- *(query)* scan index backfill through the node store
- *(storage)* apply proposal mutations through the engine
- *(query)* read nodes through the node store in vector predicate
- *(query)* type the parallel OCC read-set accumulator
- *(query)* route adjacency + schema access through typed Layer-5 helpers
- *(traverse)* batch frontier expansion behind one step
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
- *(query/runner)* migrate label-index node-fetch loop to LocalNodeStore (R165 slice 3)
- *(query/ttl)* migrate ttl.rs node ops to LocalNodeStore (R165 slice)
- *(storage)* name the log close by what its owner does before it
- extract shared wire codec, compress segment transfer too
- *(replicate)* run the registry service on its own thread
- *(storage)* keep the applied interest inside storage
- *(storage)* judge a sealed segment by the one there now
- *(storage)* find trees by set, listed afresh by the services
- *(storage)* keep the table repair record crate-private
- *(storage)* drop a saturating add the invariant makes unnecessary
- *(storage/coordinator)* trim doctests to internal-crate scope
- *(storage)* extract Layer 3 Coordinator sub-module (R164)
- *(vector)* shard the id map for concurrent inserts
- *(vector)* create the node stores through a shared borrow
- *(vector)* keep node codes in the stable store
- *(vector)* keep layer-0 nodes at stable addresses
- *(vector)* keep only RaBitQ codes in the code block
- *(vector)* SoA split of HnswNode payload arrays
- extract unit tests into sibling files (swarm)
- *(tls)* keep identity policy in wire
- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile

### Testing

- *(server)* establish that a cut write ran before cutting its answer
- *(client)* lose the leader's route before it ever connected
- *(server)* order the lost direct route before the next read
- *(server)* hold a transaction's answer back with small routed batches
- *(server)* record the first node's metadata before A's time
- *(server)* fail on the statement's own end before its first rows
- *(server)* state the capacity fixture's margin as it is
- *(server)* fill the capped endpoint with a held file charge
- wait on the queue once and time the statements in memory
- *(server)* give each simple-query statement room to run its write
- *(server)* a hot key read's rest leaves its worker free
- *(client)* lose a direct route only after its port refuses
- *(server)* a transaction's write through a follower runs once
- *(server)* remove the paged read tests' database directory
- *(cdc)* reach the lagging member alone in the ordinary copy test
- *(cdc)* keep an ordinary copy through a lagging member
- *(modality)* read the change feed's memory where its units are built
- *(client,server)* cover params+source gRPC branch and invalid endpoint
- *(cdc)* resume a session watch on another member from its start cursor
- *(cluster)* online-during-rebuild policy threading
- *(cluster)* planner picks remote endpoint on full source
- *(cluster)* doctests + edge cases + ADR-028 helpers + benches + proptest
- *(schema)* cover the refusals of edge identity
- *(core)* equal starts do not merge independent edge instances
- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)
- *(embed)* fill a store for compaction with no background compaction
- *(embed)* check a routed slot wait's own deadline by its answer
- *(index)* await the certification's proof, not the statement's return
- *(embed)* time a causal wait's reaction, not the statement around it
- *(cdc)* hold a projection before a scope change it cannot reconcile
- *(cdc)* route a removal from the unit after its row is collected
- *(embed)* name the routed call a slow host left unanswered
- tell a fatal stop from a clean one, and drop the stream heartbeat wording
- *(embed)* fill a capped store in bulk rows, then small ones
- *(embed)* check the first refused write in the common gate
- *(embed)* show why a fold is late in the there-and-back case
- *(embed)* name the change and the parts left when a fold is late
- *(embed)* end the writer when no one waits for its first write
- *(embed)* end a backup taken under writes on either side's failure
- leave the backup race series and cost measurements to the release
- keep a small vector build and reinsert case in the common gate
- *(embed)* catch a vector read past its budget at a small size
- *(embed)* a held namespace holds no other namespace's work back
- *(embed)* check a namespace serves with its label lookup in place
- *(embed)* time a point read at the leader of a replicated group
- *(embed)* time point reads on the shared path a server takes
- *(embed)* a history layout survives a reopen
- *(embed)* label lookup provisioning failure paths
- *(embed)* race backups against a store that syncs on demand
- *(embed)* say how long the drop went on when the backup is refused
- *(embed)* judge a waited read by the commit landing, not its time
- name readiness on the HTTP surface, keep a test accessor to its feature
- *(embed)* fix the start-publish test's deadline to its own clock
- *(embed)* drop the run-time bound from the own-holder resume test
- *(embed)* tell a missed release from a slow commit
- *(search)* name the index state when a first node is followed
- *(storage)* flush before judging where the cascade put the rows
- *(search)* leave in-flight atomic writes out of the file snapshot
- *(replication)* make the member deadline test independent of timing
- *(routing)* tighten the queued-past-deadline fixture
- *(embed)* see a columnar table's slowdown whatever its L0 layout
- *(text)* gate the two-namespace index test on tenancy
- seed the vector-read memory test in batches
- *(embed)* compare maps nested in lists after a reopen
- *(embed)* read back a map written in another field order
- *(embed)* retry a read at a named time until it is ready
- *(schema)* a permuted retry of an immutable revision writes nothing
- *(embed)* judge two tests by what they claim
- release the held read before the purge, no raw key in a cut test
- *(raft)* a stream closed inside a purged log read keeps the leader
- *(embed)* a group member rebuilds nodes by label through a node cut
- *(embed)* a repairing build stops when its issuer loses the grant
- *(embed)* take fresh memtable segments before measuring writes
- *(embed)* ownerless operations, a role's home and a role moved away
- *(embed)* access control across a restart, a leader move and a race
- *(embed)* let followers catch up before a full group's limit drops
- *(embed)* namespaces survive failover and never conflict across transactions
- *(embed)* each namespace keeps its own index maintenance default
- *(embed)* read the change feed up to a settled end
- *(embed)* take the fewest allocations over fresh claim sets
- *(embed)* wait for each row's run before judging the table
- *(embed)* take timing out of the capped-store and table-pressure tests
- *(embed)* report what a current vector read missed
- *(embed)* take the least of three rounds in consumer write cost
- *(embed)* take the least of several decodes as their allocation cost
- *(embed)* compare change reads over the units both saw
- *(embed)* take the least of several label decodes as their cost
- *(embed)* ask again when a lead handover is superseded
- *(embed)* measure consumer write cost from empty memtables
- *(embed)* cover instances, dropped labels and a failed last fragment
- *(embed)* cover versions, packed deletes and silent maintenance
- *(embed)* tell a checkpoint's tables by their bytes, not their name
- *(embed)* cover a resumed stale registration and state-only recovery
- *(embed)* catch a full scrub run by the open itself
- *(embed)* show registered consumers cost an ordinary write nothing
- *(embed)* a cut's view is lost with its database
- *(embed)* let a refusal stand only after background work settles
- *(embed)* wait for the idle reaper's end, not a fixed sleep
- *(embed)* bench the open of a database that keeps a checkpoint
- *(embed)* the record written at the ceiling survives the reopen
- *(embed)* a store at the client ceiling closes and reopens
- *(vector)* drive slot reuse and wait for rebuild readiness
- *(embed)* consumer retention across kills, backups and readers
- *(embed)* kill a writer at random moments and reopen
- *(integration)* diagnose a test server that is not ready in time
- *(embed)* wait on a whole number of version allowances with is_multiple_of
- *(embed)* a change followed during a build keeps its gained nodes
- *(vector)* dump the graph when the outside search misses near
- *(embed)* show a transaction-isolation ranking failure's evidence
- *(embed)* show what an endpoint holds when a backup at its limit is refused
- *(embed)* a read continues at its timestamp on a replacement
- cover complete views without a bound, standalone and index reads
- *(embed)* run the vanished text index test on Unix only
- *(embed)* import the kill signal on Unix only
- *(embed)* kill crash-test children with SIGKILL, not abort
- *(embed)* give a fold thirty seconds on a slow host
- *(embed)* take the least of a few counts for measuring that allocates nothing
- *(embed)* allow expect in the field dictionary tests
- *(embed)* bench temporal unique admission against the length of history
- *(embed)* temporal unique ownership and its history survive collection
- *(embed)* temporal unique ownership is restored after a kill
- *(embed)* a taker racing a release of a temporal unique value
- *(embed)* every key shape of a temporal unique index is held per instant
- *(embed)* temporal unique ownership under derived maintenance and across a reopen
- *(embed)* an ordinary holder of a shared label holds its value at every instant
- *(embed)* later facts leave what history knew before
- *(embed)* a stale certification executor changes nothing
- *(embed)* catch a change in force before its text index is prepared
- *(index)* count what reporting to an integrity record allocates
- *(index)* count a refused compound unique write by the allocator
- *(index)* size the catalog budget test so only the catalog decides
- *(index)* stop a fold at an exact step
- *(index)* a unique value taken on both sides of a change is held once
- *(index)* a fold interrupted by a close finishes after a reopen
- *(index)* a settle raced by a rebuild keeps the rebuilt documents
- *(embed)* cover expiry, merge, restore and failed declarations for label kinds
- *(embed)* keep an operation's outcome across a replacement
- *(embed)* accept a cascade the capacity scanner ran first
- *(embed)* report a table rebuild the open cannot finish
- *(embed)* refuse an unevaluable query vector in every top-k form
- *(embed)* measure the index top-k with the vector not returned
- *(embed)* measure the correlated join one row per key and as a search
- *(embed)* wait for reports and rebuilds before index checks
- *(embed)* cover the fallbacks of the batched correlated join
- *(embed)* wait for the recorded suspicion before a failing check
- *(embed)* measure a correlated join through a unique index
- *(embed)* count allocations per vector statement
- *(embed)* bench the index-served top-k shape, store beside the build
- *(embed)* measure vector statements end to end
- *(embed)* keep the cascade's data on hot until it moves it
- *(embed)* lower a full group to the supported minimum
- *(embed)* lower the limit below the data, not the transient charge
- *(embed)* corrupt the largest table, not an empty reserve file
- *(storage)* stop leaning on the 5.x file layout
- *(index)* report the slowest recovery lookup
- *(embed)* routed commands keep their concerns and time left
- *(embed)* routed transactions across renewal and revocation
- *(embed)* races between idle expiry, explicit ends and leader loss
- *(embed)* routed commands across leader change, ownership, order
- *(embed)* hold vector builds instead of racing them
- *(embed)* seat the blocking build before queueing behind it
- *(embed)* schema packages under concurrency and in a group
- *(storage)* wait for capacity to recover after a cascade
- *(embed)* measure how long a store takes to open
- *(embed)* a restored store fills its label lookup
- *(embed)* pin the label postings a write moves
- *(index)* a mount lookup beside large segments reads only mounts
- *(index)* label lookup after a crash and across temporal holders
- *(index)* cover compound checks, deletes and check takeover
- *(index)* race two writers for a value of a suspect unique index
- *(index)* measure lookups while an index check repairs
- *(embed)* hold the node until a single-attempt statement returns
- *(index)* check index copies after a server crash only
- *(index)* check partial, sparse, derived and temporal indexes
- *(embed)* keep the re-execution test beside the executor
- pin the statement budget across index repair answers
- *(bench)* keep the index wrong for every measured fallback run
- *(bench)* measure lookups answered by the index and by the records
- *(embed)* cover reads within the statement budget
- *(embed)* change a record through the node store in index checks
- *(search)* cover AS OF after a rebuild and a write the worker cannot fold
- *(bench)* keep the text history bench's T0 inside the retention window
- *(index)* index nodes created together under their own ids
- *(embed)* rank unfolded and own text writes against a fresh index
- *(schema)* cover type definitions and repair outcomes
- a scoped uniqueness survives a restore and a repair replicates
- unreadable state refuses the loaders and a replicated member
- *(index)* two concurrent creates of one index name
- follow member-owned vector readiness and the build executor
- *(embed)* bench a unique-index point read as its node is rewritten
- *(embed)* a reopened engine starts with a cold tiered cache
- *(embed)* wait for the vector worker before calibrating from the graph
- *(embed)* check past full-text reads against an index built from the snapshot
- check index membership and a subscription's end exactly
- *(embed)* wait for the vector worker before reading the graph
- *(query)* cover temporal reads after a correction and at signed instants
- *(embed)* count live cold tables after a reopen
- *(schema)* cover constraint recreation, name races and snapshot transfer
- *(embed)* prove the temporal unique reservation by its reason
- *(embed)* wait for a node to reach the HNSW graph
- *(embed)* allow expect in the traversal and label tests
- *(embed)* find checkpoint-shared tables by name, not inode
- *(raft)* cover log retention, failed rebuilds and interrupted installs
- *(txn)* run every race on both transports, and fence with both halves
- *(txn)* the two uses of an expected-revision write, and its rule
- *(embed)* assert the retention contract, not survival
- *(query)* cover the threshold vector predicate beyond the happy path
- *(storage)* failure-path coverage for open-time structural repair
- *(capacity)* wait for the reclaim to reach the filesystem
- *(query)* error-path and reopen-recovery coverage for CREATE/DROP TABLE
- *(session)* cover keyset cursor params, transport, and doc fields
- *(embed)* corrupt all post-checkpoint tables at several offsets
- *(embed)* target the SST tables dir for repair corruption
- *(embed)* scope repair corruption victim to the Node partition
- *(embed)* corrupt only post-checkpoint data in repair tests
- *(embed)* cover auto-on-open repair through Database::open
- *(embed)* gate integration suite against raw data-plane encoders
- *(embed)* load edge-type schema via store in reopen test
- *(embed)* probe trigger state via store in drop test
- *(embed)* pin multi-vector property round-trip with maxsim
- *(backup)* full data-equality roundtrip for binary dump/restore
- *(capacity)* trigger fail-fast on CapacityExhausted, no retry loop
- *(storage)* compaction-driven capacity recovery — writes resume automatically
- *(storage)* regression tests for ungated write paths + propagation
- *(storage)* per-LSM-level routing — WAL replay + primary-evict edges
- *(storage)* per-LSM-level routing edge cases
- *(temporal)* edge cases — doc_pull/add_to_set, Merge/Replace, varlen, multi-label, multi-segment ATTACH
- *(storage)* cover R172b audit gaps — valid_to type-mismatch + pre-epoch valid_from
- *(triggers)* BEFORE COMMIT CREATE — multi-label, $after Map, multi-trigger
- WITH passthrough composability + disabled-trigger persistence + empty-body reject
- *(merge-nodes)* STRICT happy-path + mixed self-loop and peers
- *(merge-nodes)* cover no-transfer drop, temporal edges, multi-type, composability
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(embed)* full integration coverage for CREATE/DROP VECTOR INDEX (R-API3)
- *(embed)* complete R-API3 integration test suite for CREATE/DROP VECTOR INDEX
- *(schema)* add reopen test — unique constraint enforced after load_all
- *(embed)* add integration test for TTL Subtree+target_field (G068)
- *(modality)* look at the copy count and ask for it under one hold
- *(modality)* wait for the copy count without asking for another
- *(modality)* history reads from cold and refuses damaged bases
- *(modality)* a history move survives a stop around its commit
- *(modality)* a plan refused for memory publishes nothing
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
- *(query)* fold one past a whole chunk in the common gate's build case
- *(query)* give node copy tests a snapshot per read
- *(query)* a read-only flush answers with what its view saw
- *(query)* cancel a build only once it runs in the double-cancel test
- *(index)* measure the report queue's memory apart from its accounting
- *(query)* tell a woken snapshot read from a timed-out one by margin
- *(query)* measure the distributed top-k merge
- *(query)* let the maintainer take a write after a rescanned build
- *(query)* wait for the build's snapshot, not a fixed sleep
- *(query)* run the N+1 window tests on given instants
- *(index)* exclude a copy a dead run left guarded from a capture
- *(index)* cover the edges of index copy transfer
- *(query)* fail every flush in the index mark fault tests
- *(storage)* prove a persist after a failed one keeps its write
- *(query)* bound the repairs a backfill page may make
- *(query)* cover a suffix collision and suffix exhaustion in duplicate repair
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
- *(raft)* wait for the leader's pair record before holding an apply
- *(raft)* release the held apply when the read waits for it
- *(raft)* wait for the read point in the leader's linearizable read
- *(raft)* wait for followers to apply instead of sleeping
- *(raft)* wait for the change stream to reach the majority write
- *(raft)* wait for a member's catalog before reading it
- *(raft)* ask for the handover target once the logs are equal
- *(raft)* judge the purge by the log's purge point
- *(replication)* a read's one wait, held apply and cancel
- *(raft)* a follower behind a purge takes every write from its leader
- *(raft)* close the writes before an offline cut of the store
- let a follower's flush refill the grants, find a file binary
- *(raft)* pick the stored ceiling position from what the ledger holds
- find the server binary and hold a reader on Windows runners
- quote Windows paths in YAML and name what a test looked for
- *(raft)* pin the stored ceiling read bound, cancellation and shutdown
- *(raft)* bench the closure ledger's window, lookups and load
- *(raft)* start a clocked group's test once every member follows
- *(raft)* show each member's state when a stalled sync moves a term
- *(raft)* purge only entries the log has written
- *(raft)* sealed closure tests stand apart from local records
- *(raft)* measure stamping a batch entry's closed bound
- *(raft)* seal the cluster tests' writes as commits are
- *(raft)* retry a sealed write after an unknown outcome
- *(raft)* wait for the member to apply before losing its tree
- *(raft)* a stalled log sync keeps the leader
- *(raft)* a failed log write stops consensus and the node restarts
- *(raft)* let the refused bound lie above the read one
- *(raft)* finish a conversion cut short at the marker
- *(raft)* count journal syncs for an unchanged vote
- *(raft)* catch an unchanged vote appended to the journal
- *(raft)* resume a replacement on another leader, refuse old votes
- *(raft)* run the lost-answer case around the actual leader
- *(storage)* cut the power at data syncs as well as full ones
- *(raft)* cut off only a member that follows the leader
- *(raft)* name what still holds the engine after a shutdown
- *(cluster)* move a member only once it holds the log
- two checks that failed on loaded CI runners
- *(raft)* wait for leadership before proposing in write-path tests
- *(cluster)* abandon a version move by re-adding the updated member
- *(raft)* poll for snapshot builds instead of sleeping on them
- *(raft)* pin the snapshot install's ordering guarantees
- *(raft)* cut open replication streams in the partition nemesis
- make the suites pass on any target dir and as root
- *(storage,raft)* cut power at every sync and write, and upgrade a v0.6.0 store
- *(raft)* log shutdown steps in the partition test
- *(raft)* a node without a quorum still stops
- *(cluster)* stop handing two nodes the same port
- *(raft)* wait for the cluster instead of guessing how long it takes
- *(raft)* stop the consensus suite from testing election timing
- *(raft)* wait for the leader instead of sleeping past the election
- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage — follower scenarios + StaleReplica
- *(replicate)* register the MVCC consumer at a point the engine holds
- *(replicate)* sync a watch test on delivered notices
- *(replicate)* wait for the floor after a bounded consumer ends
- *(search)* keep final statistics through segment merge and reopen
- *(search)* cover refused and zero birth-time reads
- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage
- *(session)* a rollback waits for the statement opening its txn
- *(session)* hold the cancelled statement to check its slot
- *(session)* open the gate however an unread-session setup ends
- *(session)* drive the unread-session cases by observed state
- *(session)* a commit in flight survives its stream going away
- *(session)* cover ordered first-failure abort; document nonce contract
- *(storage)* judge a columnar cascade by the room it gives Hot
- *(storage)* judge the backlog rule on one monitor pass
- *(storage)* wait for a taken tree to be queued again, not a pass
- *(storage)* open a namespace's set as its first use does, after its close
- *(storage)* tell a held namespace's dependants from slow opens
- *(storage)* name the step the other namespaces' work reached when held
- *(storage)* race a copy count request against a portion's end
- *(storage)* stall a shared disk for a time, not an amount
- *(consistency)* cover readiness and lag on every served surface
- *(storage)* run each fault chain of the copy model once
- *(storage)* compare tables without their level
- *(storage)* stall the disk with direct I/O
- *(storage)* compare the file system magic in its own width
- *(storage)* follow the engine on lost manifests and failed syncs
- two checks that raced the engine's own background work
- *(storage)* allow a compaction between codec change and reopen
- *(namespace)* check the installed tables survive a reopen unchanged
- *(namespace)* check namespace codecs on installed tables
- *(server)* namespaces stay apart through typed reads and on every tier
- *(storage)* keep a filled store's log room until the fill ends
- *(storage)* a backup at the limit may see room given back meanwhile
- *(storage)* capture the store's log in the full-store cleanup test
- *(storage)* name the charges a barrier finds no room beside
- *(storage)* ask a refused barrier again under the raised limit
- *(storage)* wait for flushes by deadline, not a fixed budget
- *(storage)* hold a settled persist to its own success
- *(storage)* fail the installation of a persist on its own
- *(storage)* show a persist sweep reaching an unknown installation
- *(storage)* sweep a background flush's failures across a power cut
- *(storage)* a compaction stopped by the limit holds no room
- *(storage)* fill a capped store until a one-byte write is refused
- *(storage)* assert shared cut page block
- *(storage)* keep unit retirement out of the replay multiplicity check
- *(storage)* the recovery floor's limit as a compile-time check
- *(storage)* bench what the material accounting costs the writes
- *(storage)* give the queued-flush test room on a loaded host
- *(integration)* prove a member's disk stall and check every attempt
- stall a server's Raft log on real disk I/O for the move test
- *(storage)* use is_multiple_of in the mixed load test
- *(storage)* mixed reads, writes and compactions on the default file system
- *(storage)* a power cut never leaves history without its domain
- *(storage)* name the candidate implication in the admission test
- *(storage)* build the candidate test schema with its own fields
- *(storage)* fail every matching op of a persist
- *(storage)* fail only the persisting partition's files
- *(storage)* wait for the drop to close the tree, not for a sleep
- *(storage)* measure the copy's peak from a steady store
- *(storage)* model clean-stale pages and torn files
- *(storage)* fail each step of a promise copy write
- *(storage)* compare table tree paths absolute, as the tree config does
- *(storage)* compare table tree paths against the endpoints as configured
- *(storage)* hold a slowed table's rows to the write rate
- *(storage)* judge each table into its own verdict and one metrics series
- *(storage)* check the tail-captured segment's bytes on every platform
- *(storage)* match synced tree paths with either separator
- *(storage)* a persist flushes the device of every endpoint
- *(storage)* retirement segments brought back by a cut are retired again
- *(storage)* cover crashes inside log truncation and compaction
- *(storage)* keep generation-tagged keys out of the round-trip property
- *(storage)* keep a transaction's view and conflicts across a switch
- *(storage)* drop a replacement when a Raft snapshot replaces the index
- *(storage)* cover a replacement's registration, readers and rebuilds
- *(storage)* cover a replacement against concurrent effects
- *(storage)* keep each test's doc comment with its test
- *(storage)* replay kept cardinality counts once after a power cut
- *(storage)* race edge commits through the whole pipeline
- *(storage)* first edges into different pairs share an upper bound
- *(storage)* cover kept counts on every commit path
- *(storage)* name the recorded metric type in the compaction metrics test
- *(txn)* a reader never sees part of a batch
- *(txn)* a transfer and a new edge into its scope exclude each other
- *(storage)* measure what declining to fold costs a document
- *(storage)* resolve a merge chain on every read path
- *(storage)* state the composition contract as executable facts
- *(storage)* time travel over a merge chain keeps its steps
- *(storage)* a counter fold is the sum an independent model makes
- *(storage)* a document fold means the same however it is split
- *(storage)* wait for replaced tables to be unlinked
- *(storage)* power-loss recovery through the crash-simulator filesystem
- *(storage)* pin oplog segment filename contract
- *(backup)* assert checkpoint dirs by real partition name
- *(storage)* regression test for capacity-scanner warm-load race
- *(storage)* final R164 coverage round + rustdoc cleanup
- *(storage/coordinator)* edge cases + doctests + concurrency
- *(storage)* page-ECC policy — builder + serde back-compat + Volatile edge
- *(vector)* race the retire-together case on long-lived threads
- *(vector)* keep the graph dump, drop the per-removal backtraces
- *(vector)* record who removed an id in the graph dump
- *(vector)* choose the exact kernel set for a bench run
- *(vector)* measure the production exhaustive scan, not the unused flat index
- *(vector)* qualify exact vector evaluation before and after
- *(vector)* reuse one index across the removal-count rounds
- *(vector)* wait for the build queue instead of sleeping
- *(vector)* size the layer-0 replace race for miri
- *(vector)* wait for waiters to queue instead of sleeping
- *(vector)* stabilize the reordered bulk-build self-recall check
- *(hnsw)* assert batch recall vs ground truth, not serial topology
- *(vector)* bulk_build vs insert_batch criterion arm
- *(vector)* RaBitQ cosine dim=100 reproducer narrows bug to scale
- *(vector)* isolate RaBitQ recall bug + cap rayon to 4 threads in CI
- *(vector)* end-to-end RaBitQ + LSM tier wiring
- *(vector)* regression tests for HNSW recall when ef_search < k
- *(vector)* wire loom interleaving suite for AtomicNeighbourList
- *(vector)* stress AtomicNeighbourList cas_append vs concurrent snapshot
- *(vector)* add proptest stress for multi-batch + concurrent search
- *(wire)* check the accepting socket's options on windows
- *(tls)* expose implicit provider selection

### Bench

- *(embed)* describe what the bounded variant does not bound
- *(embed)* time statistics choices whole and add the bounded rule
- *(embed)* choose and run plans beside a concurrent writer
- *(embed)* compare joint statistics, drift and join search
- *(embed)* report wrong two-pattern answers instead of timing them
- *(embed)* planner cases for scoped, temporal and joined reads
- *(embed)* alternating probe and one parameterized text
- *(embed)* time each selection policy as one call
- *(embed)* reuse a probe's reads and stop it at a found page
- *(embed)* compare access paths and selection policies for two equalities
- *(embed)* check plan equivalence and parameter-dependent winners
- *(embed)* measure planner regret per access-path choice
- *(embed)* time a STORAGE COLUMNAR batch write and a keyed read
- *(embed)* measure reopening after a death with index copies in use
- *(routing)* report how long a leader change keeps a host from writing
- *(routing)* measure routing under load and across leader changes
- *(routing)* measure an echo over the members' own mutual TLS
- *(routing)* measure the transport floor under a routed call
- *(embed)* measure the bare route and use parameters
- *(embed)* a routed command against the same command at the leader
- *(embed)* measure schema packages against single calls
- *(embed)* report text-index resources and recovery
- *(raft)* measure an idle group's heap and a write burst
- *(raft)* name ledger lookups by the cache, not by temperature
- *(raft)* observe the copy's footprint inside a write
- *(raft)* wait for a leader that confirms its lease
- *(raft)* give the recovery image a promised term above 1
- *(raft)* measure recovery, the copy's peak footprint and reads
- *(raft)* trace each commit against the device's I/O
- *(raft)* separate leadership seen from confirmed
- *(raft)* bound each promise cost to its own span
- *(raft)* measure what keeping consensus promises costs
- *(storage)* separate foreground and full accounting cost
- *(storage)* measure statement flushes on a fresh store per series
- *(vector)* search during concurrent inserts

### Revert

- move per-label vector shard routing out of CE
- *(modality/spatial)* G101 reverted — naive decomposition regressed bench
- *(vector)* undo "flat contiguous vector store" — bench regressed
- *(vector)* undo "prefetch full vector range" — bench regressed

### Wip

- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations
- reconcile the label lookup through the implication change

## v0.15.0 - 2026-12-17

### Added

- *(server)* report the call's start in diagnostic builds
- *(raft)* survey a stopped member's log and records offline
- *(storage)* mark the reads that may block a statement's thread

### Documentation

- *(client)* an unsent cancel leaves the outcome unknown
- *(client)* say which transaction errors end it
- *(embed)* describe the watermark's debt and the published prefix

### Fixed

- *(server)* fill a reset backup's directory before its mode is set
- *(server)* create a reset backup's copies with their source's mode
- *(server)* refuse a reset backup inside its endpoint by any path
- *(raft)* sync a reset's removals and backup on Windows too
- *(session)* take a rest out of its place before it runs
- *(server)* keep cancel and worker handover for reads in place
- *(server)* reuse a given-up unary statement's pool place
- *(server)* cancel a unary statement whose client leaves
- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
- *(raft)* refuse a member alone that lost entries, reset it offline
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(server)* run a cursor's pages under its statement's budget
- *(query)* look a table row up by its key on a cursor's first page
- *(query)* read a node by id on a cursor's first page
- *(client)* keep the rollback of a commit never queued
- *(client)* refuse a commit after an interrupted statement
- *(embed)* build the follower test helpers only with replication
- *(replication)* bind writes to definitions in force when the follower starts
- *(replication)* take up index definitions applied before the follower subscribed
- *(embed)* keep the vector watermark's debt until a fold proves it
- *(embed)* bring the vector watermark up when a folded commit withdraws
- *(routing)* end a settlement wait with its stream, decide it once
- *(session)* end a read at its time while its answer waits
- *(index)* register the definition stored now with its own version
- *(storage)* bind the consensus log's tree by name after an install
- *(storage)* bind only the replaced trees when installing a snapshot
- *(raft)* keep a causal wait awake across a withdrawal it just missed
- *(raft)* read the live heartbeat timer for the shutdown target
- *(raft)* hand over on shutdown only to a voter heard from lately
- *(raft)* keep the catch-up of a member with peers
- *(raft)* keep a member alone open past losses its data holds
- *(storage)* reclaim a sealed segment once its entries applied

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker
- *(client)* send unary calls without cloning the channel client
- *(client)* send a routed read without copying it
- *(embed)* time each wait of a statement's admission
- *(raft)* wait for commits in flight by withdrawal, not by timeout
- *(raft)* time the causal wait by the branch that waited
- *(raft)* mark the applies seen only where a causal wait sleeps

### Refactored

- *(server)* drop the worker handover after a read's portion
- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement
- *(storage)* judge a sealed segment by the one there now

### Testing

- *(server)* hold a transaction's answer back with small routed batches
- *(server)* record the first node's metadata before A's time
- *(server)* fail on the statement's own end before its first rows
- *(server)* state the capacity fixture's margin as it is
- *(server)* fill the capped endpoint with a held file charge
- wait on the queue once and time the statements in memory
- *(server)* give each simple-query statement room to run its write
- *(server)* a hot key read's rest leaves its worker free
- *(client)* lose a direct route only after its port refuses
- *(server)* a transaction's write through a follower runs once
- *(server)* remove the paged read tests' database directory
- *(cdc)* reach the lagging member alone in the ordinary copy test
- *(cdc)* keep an ordinary copy through a lagging member
- *(cdc)* resume a session watch on another member from its start cursor
- *(index)* await the certification's proof, not the statement's return
- *(embed)* time a causal wait's reaction, not the statement around it
- *(cdc)* hold a projection before a scope change it cannot reconcile
- *(cdc)* route a removal from the unit after its row is collected
- *(raft)* wait for followers to apply instead of sleeping
- *(raft)* wait for the change stream to reach the majority write
- *(session)* a rollback waits for the statement opening its txn
- *(storage)* wait for a taken tree to be queued again, not a pass

## v0.14.0 - 2026-12-13

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(cdc)* open an ordinary watch without registering a consumer
- *(client)* read for update within a transaction
- *(client)* keep a DOCUMENT a document across a read and a write
- *(server)* trace slow calls in stage-timing builds
- *(server)* report a call's own interval in diagnostic builds
- *(storage)* verified copies of temporal node states
- *(storage)* write temporal history in time and both layouts
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks
- *(core)* let one commit write several history blocks of a node
- *(core)* codec of temporal node history blocks and layouts
- *(query)* move a temporal type's history on a layout change
- *(storage)* hold node copies to a bounded working set
- *(modality)* apply a supplied temporal timeline plan atomically
- *(query)* ALTER LABEL SET history.layout
- *(modality)* read a temporal node's timeline and the end of its state
- *(storage)* let a point write end its value with its commit
- *(storage)* read back and withdraw a transaction's stamped writes

### Documentation

- *(storage)* say which compactions a stop still waits for and what still writes
- *(client)* publish only the touched accounts, after the race is seen
- *(integration)* keep the stop's documentation off a private item
- *(embed)* keep the routed test's timeout comment to what is known
- *(storage)* state what the held-namespace timeout showed
- *(storage)* name no private item in persist_at_stop's documentation
- *(storage)* say a barrier's panic is a failure only where panics unwind
- *(storage)* point intra-doc links at the methods' owners

### Fixed

- *(embed)* tell a racing upload attempt the outcome of its operation
- *(server)* refuse a change cursor bound to no namespace
- *(cdc)* list a batch ending between two transactions as not inside one
- *(query)* refuse a paged read whose view is below its causal bound
- *(cdc)* end a registered stream waiting for credit when its registration ends
- *(session)* remove an ended subscription from the session itself
- *(session)* let a subscription go once it ends on the server
- *(cdc)* refuse a cursor of another history at the open
- *(server)* a change stream writes nothing to the log
- *(replicate)* drop change stream heartbeats once a member stops
- *(server)* write a change stream's heartbeat once per interval
- *(server)* start no compaction once the server stops
- *(storage)* tell namespaces apart in commits in flight
- *(query)* protect every node a read for update yields
- *(query)* end a dropped namespace's builds as cancelled
- *(storage)* accept catalog changes only in timestamp order
- *(server)* count unrouted gRPC paths under one label
- *(query)* let a linearizable read wait for its view to hold its barrier
- *(query)* answer member introspection on the member asked
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(core)* take a node value for a copy only when its header reads
- *(core)* read every label schema field in the implication views
- *(storage)* run a copy count without timers or tree passes
- *(storage)* count stored copies in maintenance, encode copies once
- *(storage)* close and remove dropped namespaces on a reaper thread
- *(storage)* remove dropped namespaces' files off the apply
- *(raft)* let an applied commit stop holding later ones back
- *(storage)* keep a namespace's views clear of others' commits
- *(query)* move an index build on the records as read
- *(query)* protect only nodes a read for update read
- *(query)* answer a dropped namespace's statements as unknown
- *(embed)* classify keyset paging after index selection
- *(embed)* classify keyset paging on the plan that runs
- *(embed)* give a namespace its label lookup before it serves
- *(ci)* bring the side lockfiles along and wait for a held copy book
- *(modality)* build an allocation on the allocator as read
- *(modality)* serve a temporal node copy for its own revision
- *(storage)* count stored copies on demand, owning nothing
- *(storage)* make node copy upkeep bounded and never waiting
- *(query)* a node copy covers only its own version
- *(query)* build node copies from the read that resolved them
- *(storage)* close the consensus log without a sync of its own
- *(storage)* wake no one for a commit already landed
- *(raft)* give a waiting write's proposal permit back at its commit
- *(storage)* carry rows written as cells through lsm-tree 8.1 history
- *(storage)* bound the threads a stop runs its tree barriers on
- *(storage)* read nothing of the disk on a namespace drop's apply
- *(storage)* keep a slow namespace removal from holding later closes
- *(storage)* hand the reaper only drops whose files remain
- *(storage)* give each namespace its own open and close turn
- *(storage)* resolve access changes in builds without tenancy
- *(storage)* wait only for a namespace's own open transactions
- *(storage)* keep a skipped unit's answer on replay
- *(storage)* skip a dropped namespace's command at apply
- *(storage)* take a stage's elapsed time before the series lookup
- *(storage)* lose no copy count request to a running portion
- *(migrate)* refuse a history entry of no known shape before any change
- *(migrate)* a report only removes the copy it created
- *(migrate)* give every run its own backup directory
- *(migrate)* keep the store as it was and stream the 0.13 step
- *(migrate)* finish an interrupted 0.13 step and report untouched

### Performance

- *(server)* read the history only for a commit frame
- *(server)* keep query metric handles instead of per-call lookups
- *(session)* answer held rows without the blocking pool
- *(server)* record gRPC call metrics through kept handles
- *(embed)* take a warm point template as the keyset answer
- *(query)* classify keyset paging from the borrowed plan
- *(embed)* give a point slot only to one-equality reads
- *(embed)* keep the point-read slot only for point shapes
- *(embed)* reuse the optimized form of a cached point read
- *(query)* pick an index and keep a lookup without copies
- *(storage)* probe an empty write buffer without a key copy
- *(storage)* read a stored value where it is held
- *(query)* resolve an index's scopes without decoding its descriptor
- *(query)* name projected columns once per statement
- *(query)* rewrite plan operators in place
- *(storage)* keep side-by-side barriers to a member's stop
- *(session)* watch the closed stream in place of a task per command
- *(storage)* run every tree's barrier at once when a member stops
- *(storage)* run the trees' persist barriers side by side

### Refactored

- *(storage)* keep history block bounds internal
- *(modality)* pass a temporal version's record and bounds together
- *(storage)* name the log close by what its owner does before it

### Testing

- *(cdc)* a lagging member waits for a valid cursor; resume writes nothing
- *(cdc)* cover readers out of credit beside an ordinary watch
- *(server)* keep the member's connection log with the churn test's output
- tell a fatal stop from a clean one, and drop the stream heartbeat wording
- *(server)* synchronize the causal-bound tests on the start's wait
- *(server)* drive the causal-bound session test by the oracle, not the host clock
- *(server)* form the session_begin group on a full blocking pool
- *(cdc)* refused opens leave nothing on a long session
- *(cdc)* match the resumed unit to the write made while away
- *(cdc)* resume an ordinary watch on another member with no gap
- *(integration)* close each subscription session before the stop
- leave the backup race series and cost measurements to the release
- *(integration)* count only a clean exit on request as a stop
- *(integration)* stop each server gracefully at the end of its scenario
- *(embed)* name the routed call a slow host left unanswered
- *(embed)* fill a capped store in bulk rows, then small ones
- *(embed)* check the first refused write in the common gate
- *(embed)* show why a fold is late in the there-and-back case
- *(embed)* name the change and the parts left when a fold is late
- *(embed)* end the writer when no one waits for its first write
- *(embed)* end a backup taken under writes on either side's failure
- keep a small vector build and reinsert case in the common gate
- *(embed)* catch a vector read past its budget at a small size
- *(embed)* a held namespace holds no other namespace's work back
- *(embed)* check a namespace serves with its label lookup in place
- *(embed)* time a point read at the leader of a replicated group
- *(embed)* time point reads on the shared path a server takes
- *(embed)* a history layout survives a reopen
- *(embed)* label lookup provisioning failure paths
- *(modality)* look at the copy count and ask for it under one hold
- *(modality)* wait for the copy count without asking for another
- *(modality)* history reads from cold and refuses damaged bases
- *(modality)* a history move survives a stop around its commit
- *(modality)* a plan refused for memory publishes nothing
- *(query)* fold one past a whole chunk in the common gate's build case
- *(query)* give node copy tests a snapshot per read
- *(replicate)* register the MVCC consumer at a point the engine holds
- *(session)* hold the cancelled statement to check its slot
- *(storage)* open a namespace's set as its first use does, after its close
- *(storage)* tell a held namespace's dependants from slow opens
- *(storage)* name the step the other namespaces' work reached when held
- *(storage)* race a copy count request against a portion's end

## v0.13.0 - 2026-12-09

### Added

- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once

### Fixed

- *(routing)* a routed begin keeps its deadline and cancel to the open
- *(embed)* admit a durable causal read once its bound is synced
- *(client)* name every reason the server sends
- *(storage)* a commit without writes answers with what its view saw
- *(client)* refuse a passed-on read whose time already ran out
- *(storage)* scope label schema claims by namespace
- *(embed)* wait on events, within the statement's own time
- *(embed)* a start decides to open where it publishes its transaction
- *(embed)* wait for a durable causal bound to sync
- *(storage)* auto-commit waits for its own holder, in turn
- *(raft)* learn the membership when a voter is taken for a learner
- *(storage)* bound a local journal purge before listing trees
- *(storage)* address member-local records by tree
- *(test-fixtures)* keep a late event out of the next trace

### Testing

- *(server)* count every write the unsynced-read setup made
- *(server)* give per-statement timers room on a loaded host
- *(server)* tell a begin that opened from one refused
- *(storage)* stall a shared disk for a time, not an amount
- *(server)* rerun the unsynced-write cases when the journal syncs early
- *(embed)* tell a missed release from a slow commit
- *(server)* keep a commit unsynced before the durable read
- *(integration)* say why the group did not write again
- *(integration)* cause the disk stall once the group writes again
- name readiness on the HTTP surface, keep a test accessor to its feature
- *(client)* an ordinary transaction runs once its bound is met
- *(embed)* race backups against a store that syncs on demand
- *(embed)* say how long the drop went on when the backup is refused
- *(embed)* judge a waited read by the commit landing, not its time
- *(embed)* fix the start-publish test's deadline to its own clock
- *(embed)* drop the run-time bound from the own-holder resume test
- *(query)* a read-only flush answers with what its view saw

## v0.12.0 - 2026-12-07

### Added

- *(client)* one causal session per client, ready schema in one call
- *(session)* a session commit can wait its turn on its keys
- *(txn)* a host commit can wait its turn on its keys
- *(pg)* statement_timeout and a timer for each statement
- *(consistency)* wait for a closed bound before an aligned view
- *(query)* a command waits for a slot within its time
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need
- *(client)* publish the Rust client on crates.io
- *(client)* complete the Rust client for application use
- *(migrate)* give 0.10.1 records the version they can prove
- *(migrate)* bring a 0.10.1 data directory to this build
- *(core)* carry the acting principal in a log unit
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- ordinary commands wait within their statement time

### Fixed

- *(routing)* hand the member's fixed end to its executor
- *(routing)* end a routed statement by one deadline on its member
- *(txn)* bound a waiting commit by one allowance and its cancel
- *(consistency)* a write's acknowledgement spends its statement time
- *(server)* read a node's version on the read's snapshot, not its receipt
- *(server)* keep a read's own snapshot until its versions are read
- *(server)* hold a read's snapshot until its versions are read
- *(client)* keep the statement time and readiness on every path
- *(txn)* spend one deadline across slot and turn waits
- *(schema)* cover an activation above a commit in flight
- *(text)* each namespace keeps its text indexes apart
- *(storage)* never drop a compaction request
- *(storage)* resume change feed reads near their frame
- *(storage)* account every applied entry in the closure ledger
- *(document)* judge a nested write by what the document holds
- *(document)* never apply a nested write of release 0.10
- *(ci)* public docs, bench lockfile, platform paths in a test
- *(migrate)* prove a version only by a write the apply took
- *(storage)* refuse a caller's condition on a lost revision
- *(migrate)* prove a version by its unit and refuse unstamped stores
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

### Testing

- *(consistency)* cover readiness and lag on every served surface
- *(restore)* a restore cut short dies of a kill, not an abort
- *(server)* say what the namespace text search last saw on timeout
- *(server)* let the last linearizable read wait for its read point
- *(client)* prove a transaction waits for its causal bound
- *(integration)* build session commits with their overlap wait
- *(integration)* an unmet causal bound waits unless it probes
- *(search)* name the index state when a first node is followed
- *(storage)* flush before judging where the cascade put the rows
- *(search)* leave in-flight atomic writes out of the file snapshot
- *(replication)* make the member deadline test independent of timing
- *(routing)* tighten the queued-past-deadline fixture
- *(embed)* see a columnar table's slowdown whatever its L0 layout
- *(text)* gate the two-namespace index test on tenancy
- seed the vector-read memory test in batches
- *(embed)* compare maps nested in lists after a reopen
- *(embed)* read back a map written in another field order
- *(storage)* run each fault chain of the copy model once
- *(vector)* race the retire-together case on long-lived threads
- *(migrate)* track the data directories of the receipt fixtures

### Bench

- *(embed)* describe what the bounded variant does not bound
- *(embed)* time statistics choices whole and add the bounded rule
- *(embed)* choose and run plans beside a concurrent writer
- *(embed)* compare joint statistics, drift and join search
- *(embed)* report wrong two-pattern answers instead of timing them
- *(embed)* planner cases for scoped, temporal and joined reads
- *(embed)* alternating probe and one parameterized text
- *(embed)* time each selection policy as one call
- *(embed)* reuse a probe's reads and stop it at a found page
- *(embed)* compare access paths and selection policies for two equalities
- *(embed)* check plan equivalence and parameter-dependent winners
- *(embed)* measure planner regret per access-path choice

## v0.11.0 - 2026-12-03

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(schema)* compare documents by content, declare unordered members
- *(client)* read from the nearest member of a group
- *(replication)* forward a read its member is behind for, once
- *(embed)* namespaces, principals and access control behind `tenancy`
- *(embed)* an issuer belongs to the principal that enrolled it
- *(embed)* admit a principal's statements only while it holds a right
- *(namespace)* per-namespace data-block compression
- *(embed)* reopen a store of several namespaces on its first
- *(server)* back up and restore one namespace
- *(server)* read change streams in the namespace a call names
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bound open namespace sessions from the config file
- *(server)* bind every typed call and pg connection to a namespace
- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets
- *(query)* native ACL statements
- *(embed)* principal sessions and grant changes, decided at apply
- *(storage)* grant-catalog changes decided in log order
- *(storage)* check a unit's principal where the unit applies
- *(core)* carry the acting principal in a log unit
- *(storage)* namespace catalog with create and drop
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(embed)* deployment-catalog scope for a principal
- *(embed)* read the grants that bear on a principal
- *(storage)* close the trees of idle namespaces
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(raft)* mark the core's commit in a slow write's trace
- *(raft)* trace a slow write's way in diagnostic builds
- *(migrate)* bring a 0.10.1 data directory to this build
- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(storage)* resolve intra-doc links to their owning type

### Fixed

- *(document)* judge a nested write by what the document holds
- *(document)* refuse a nested write its path cannot take
- *(schema)* judge writes below a declared list, numbers by value
- *(embed)* a group member reopens with its consumer registrations
- *(storage)* refuse a caller's condition on a lost revision
- *(storage)* keep each record's revision through rewrites
- *(replication)* serve a read here when its target has no room
- *(storage)* repair every namespace's trees by tree, not by partition
- *(storage)* remove a dropped namespace's directories once its trees close
- *(document)* a null a property holds is not its absence
- *(document)* never apply a nested write of release 0.10
- *(schema)* follow a declared list through positions and projections
- *(document)* a path through a list names an element by its position
- *(query)* a MAP property takes a map and equals it
- *(embed)* wait out a bound's commit in flight on a member
- *(storage)* date a definition of unknown commit once per group
- *(embed)* refuse a readiness wait the clock cannot end
- *(embed)* decide a catalog statement by its own right
- *(query)* refuse AS OF times before the epoch or not yet reached
- *(storage)* keep each namespace's cache, taps and feed apart
- *(storage)* keep the published conditions to a caller's version
- *(raft)* mark a repeated proposal for readers of the log
- *(raft)* sync every log purge point again
- *(raft)* read the log and wait on the disk off the runtime workers
- *(raft)* form a group around existing data however slow its snapshot
- *(raft)* carry every namespace through applies and snapshots
- *(raft)* end an append stream at a request it cannot read
- *(cdc)* never keep a selection short of an event
- *(storage)* replace a partition's content in one step
- *(storage)* a page of a cut charges only what it holds
- *(ci)* public docs, bench lockfile, platform paths in a test
- *(storage)* hold a caller's index binding after the engine bound it
- *(migrate)* prove a version only by a write the apply took
- *(migrate)* prove a version by its unit and refuse unstamped stores
- *(vector)* keep a node reachable when its neighbours retire together
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(cdc)* select each unit once for every reader of an interest
- *(cdc)* decode each log entry once for every change-feed reader
- *(storage)* drop two device syncs that guard nothing
- *(storage)* name the early writeback size on solid-state media
- *(storage)* start early writeback by the media flushes land on
- *(storage)* start no early writeback of a table being written
- *(storage)* create log segments without copy-on-write
- *(storage)* keep journal compaction off the commit point's writer
- *(cdc)* read a change-stream page frame by frame
- *(query)* bound property delta chains with whole writes

### Refactored

- *(storage)* split the deployment from a namespace's engine
- *(storage)* find trees by set, listed afresh by the services

### Testing

- two checks that raced the engine's own background work
- *(replication)* a read's one wait, held apply and cancel
- *(server)* a forwarded read ends at its call deadline
- *(server)* namespaces stay apart through typed reads and on every tier
- *(version-moves)* report pauses besides the move's own
- *(version-moves)* report what each member wrote in a write pause
- *(embed)* retry a read at a named time until it is ready
- *(schema)* a permuted retry of an immutable revision writes nothing
- *(embed)* judge two tests by what they claim
- release the held read before the purge, no raw key in a cut test
- *(raft)* a stream closed inside a purged log read keeps the leader
- *(embed)* a group member rebuilds nodes by label through a node cut
- *(embed)* a repairing build stops when its issuer loses the grant
- *(embed)* take fresh memtable segments before measuring writes
- *(embed)* ownerless operations, a role's home and a role moved away
- *(embed)* access control across a restart, a leader move and a race
- *(embed)* let followers catch up before a full group's limit drops
- *(embed)* namespaces survive failover and never conflict across transactions
- *(embed)* each namespace keeps its own index maintenance default
- *(raft)* wait for a member's catalog before reading it
- *(raft)* ask for the handover target once the logs are equal
- *(raft)* judge the purge by the log's purge point
- *(raft)* a follower behind a purge takes every write from its leader
- *(storage)* compare tables without their level
- *(storage)* stall the disk with direct I/O
- *(storage)* compare the file system magic in its own width
- *(storage)* follow the engine on lost manifests and failed syncs
- *(storage)* allow a compaction between codec change and reopen
- *(namespace)* check the installed tables survive a reopen unchanged
- *(namespace)* check namespace codecs on installed tables
- *(migrate)* track the data directories of the receipt fixtures

## v0.10.1 - 2026-11-20

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(server)* time a statement's stages in diagnostic builds
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(storage)* count compactions by what they did
- *(storage)* bounded material fold in commit order
- *(raft)* client writes take room granted by a majority
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(replicate)* record where history started when a consumer ends
- *(embed)* consumer registrations with retention in the database
- *(storage)* keep a store's own journal for its log consumers
- *(embed)* admit a routed command before it takes a thread
- *(session)* admit a statement before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(replication)* typed causal bounds and receipts
- *(storage)* use the io_uring backend by default
- *(raft)* measure log syncs and entry applies
- *(wire)* probe idle client and peer connections with keepalive
- *(raft)* carry the history domain with every database image
- *(query)* answer AS OF past the retention from temporal history
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(schema)* give labels a catalog identity records store
- *(schema)* declare type, implied and auxiliary labels
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* per-table pressure series that go with the table
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit
- *(storage)* give a cut's continuation its logical events
- *(embed)* keep a projection's effects and progress in one commit
- *(embed)* read committed changes as events from a cursor
- *(embed)* time auto-commit attempts in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* material accounting and log-ordered registry endings
- *(replicate)* record what a consumer's resync followed
- *(storage)* hold a temporal unique value per instant of valid time
- *(storage)* bind history to the store's deployment before it lands
- *(modality)* read temporal node versions as known at a system time
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(query)* change a node's type with RETYPE NODE
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(core)* carry the logical effect context in the unit frame
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(readme)* drop the archived Python SDK
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group
- *(storage)* drop links to private items and stray table text

### Fixed

- address the code analysis findings on main
- *(server)* name labels at the current snapshot, not the complete one
- *(server)* copy a label's name out of its record within its room
- *(storage)* copy kept labels and label names only within their room
- *(server)* hold one change batch per stream and name labels by identity
- *(storage)* take a change read's working memory before allocating it
- *(storage)* bound a change read's memory where it is held
- *(storage)* deliver blob owner changes and refuse unknown components
- *(storage)* bind every node change's labels and type interpretation
- *(storage)* cover a visible raft write in the receipt
- *(server)* close peers' connections once consensus stops
- *(server)* stop consensus before draining connections
- *(embed)* record a cursor with the plan its pages ran with
- no blocking file, sleep or wait calls on async paths
- one-cut admin backup, exclusive bounded restore
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(raft)* end a leadership transfer once another member leads
- *(embed)* wait for a standalone causal bound without a thread
- *(session)* let a start's cancel and wait span its whole begin
- *(session)* stop an autonomous statement when its stream closes
- *(pg)* run PostgreSQL wire statements in the member's slots
- *(embed)* end a standalone start's causal wait with its cancel
- *(embed)* end a causal wait with its operation
- *(query)* read only views every commit below is applied at
- *(server)* bound the drain of connections on a stop
- *(storage)* report a write of unknown outcome as such
- *(index)* bound the fan-out everywhere and type every index refusal
- *(server)* map text search refusals like every other service
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(query)* keep rows without a vector in a vector ordering
- *(storage)* refuse a hard limit below the supported minimum
- *(raft)* wait longer for a leadership transfer on a loaded host
- *(raft)* let an entry close the commits it carries
- *(bench)* read git state without optional locks
- *(embed)* refuse a projection batch that does not continue it
- *(embed)* report a storage memory stop as a budget refusal
- *(query)* remove a relationship property on REMOVE
- *(storage)* keep the stamp a table creation got
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* end a checkpoint's journal copy at its pins
- *(storage)* hold a table operation whole against a checkpoint
- *(storage)* take a checkpoint from pinned trees, without a flush
- *(embed)* build the transaction-end probe only for replication tests
- *(storage)* charge a cut's clipped bounds and real scan state
- *(storage)* bound a cut entry's memory as a whole
- *(storage)* bound a cut's reads by the caller's budget
- *(storage)* qualify a group member's cut by its scope's tree
- *(storage)* bound a state cut by scope, settled entries and bytes
- *(storage)* refuse a cut whose view the store does not hold
- *(storage)* rerun journal reclamation on real grounds only
- *(storage)* keep charging what a failed checkpoint left
- *(storage)* wake a flush refused for room without a lost wakeup
- *(storage)* seal the replay floor and the records a rebuild keeps
- *(raft)* read a stored commit ceiling off the async runtime
- *(storage)* read a checkpoint's replay floor without opening it
- *(storage)* settle the Schema tree before the open reads it
- *(storage)* material accounting in a tree of its own
- *(query)* charge evaluator memory before it is held
- *(query)* a vector index is its build's from registration
- *(storage)* owe the manifest write a deferred flush leaves to its barrier
- *(embed)* rebuild an index a build is filling instead of following a change
- *(query)* a cancelled vector build folds nothing further
- *(embed)* stop the running build before a rebuild writes its index
- *(query)* tell carried columns from an aggregate named like one
- *(query)* carry an entity grouped under two aliases once
- *(query)* keep a grouped node's properties through aggregation
- *(embed)* end a read's leadership proof with its operation
- *(routing)* run a rollback on a member out of slots
- *(raft)* meet a causal position at its applied prefix
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(embed)* a label's first node is no change for search indexes
- *(query)* count deleted implied labels and allow redundant implications
- *(query)* refuse readers of an index still following a change
- *(query)* activate an implication change once search follows it
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* check every field of an integrity record read for its state
- *(index)* bound held memory in claim restating and the report queue
- *(index)* charge unique claims and checks for as long as they live
- *(index)* count a unit's derived fan-out before expanding it
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(index)* bind text settling to one revision and one catalog state
- *(index)* write text documents under the interpretation held
- *(index)* judge a label's carriers by the view's own catalog
- *(index)* bind a text read to the interpretation its index holds
- *(schema)* bind a label's first use through the ordered log
- *(query)* defer only the retyped nodes' index entries in RETYPE
- *(embed)* outwait the commits in flight before re-running a statement
- *(vector)* draw each HNSW level once and finite
- *(raft)* refuse a member without its vote with a typed error
- *(storage)* serve a rebuilt tree's history above its copy's floor
- *(storage)* refuse a rebuild from a damaged checkpoint copy
- *(storage)* rebuild a partition at its original seqnos
- *(storage)* rebuild a table only from provable state
- *(embed)* finish an interrupted table rebuild on open
- *(query)* plan subqueries with the index access paths
- *(query)* order by variables the projection drops
- *(storage)* capture the journal tail after a checkpoint's trees
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(replication)* wait for the leader's address, not pauses
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(vector)* relink a node whose neighbour retires mid-link
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(server)* share one log reader across change streams again
- *(storage)* read free space off the write path
- record each statement once, in the database's advisor
- *(server)* write log lines from a dedicated thread
- *(storage)* take a statement's receipt at its own view
- *(embed)* open a checkpointed store without scrubbing it
- *(embed)* find the bench's written nodes through an index
- *(embed)* split statement cost CPU by thread and process, add I/O
- *(embed)* factor the statement cost measurement
- *(embed)* bench what the advisor costs a statement
- *(storage)* copy a cut's page into budget-charged blocks
- *(embed)* bench the whole cost of ordinary writes
- *(embed)* bench what consumer retention costs
- *(embed)* propose a first use of a name once, not per writer
- *(storage)* keep a transaction's writes in key order
- *(index)* refresh the integrity view without reading the evidence
- *(query)* build only the node properties a statement reads
- *(bench)* declare the label the label-scan bench adds
- *(bench)* measure label kinds on the write path
- *(query)* look the keys of a correlated index join up in batches
- *(query)* look a correlated index key up once per distinct key
- *(query)* bound property delta chains with whole writes

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(replicate)* run the registry service on its own thread
- replace chrono with jiff
- *(schema)* store canonical labels and judge RETYPE by its result

### Testing

- *(server)* count a flush refused for room as a full store
- *(cluster)* resolve a lost Committed answer across a leader stop
- *(server)* time a cursor from before its first page
- quote Windows paths in YAML and name what a test looked for
- *(server)* fill the store the CREATE runs on, small rows too
- *(integration)* diagnose a test server that is not ready in time
- *(integration)* one member's slow disk on real server processes
- stall a server's Raft log on real disk I/O for the move test
- cover complete views without a bound, standalone and index reads
- *(server)* a failed log write takes the server out of service
- *(modality)* read the change feed's memory where its units are built
- *(integration)* bound a server start at 60 s, not 15 s
- *(cluster)* resolve interactive commits across a leader stop
- let a follower's flush refill the grants, find a file binary
- *(integration)* read the membership from the leader only
- find the server binary and hold a reader on Windows runners
- *(integration)* judge an injected stall by the pauses over its span
- *(integration)* judge the frozen-leader control only on a quiet host
- *(integration)* require a member left alone to count no held sync
- *(integration)* prove a member's disk stall and check every attempt
- *(integration)* count other work on the host as its stall
- *(integration)* show CPU use per member in move pauses
- *(integration)* measure a move's write pauses while the workload runs
- *(integration)* show every refused write of a move's pause
- *(integration)* take only the group's disk stalls for the host's
- *(integration)* count the group's own I/O stalls toward a host stall
- *(integration)* state the retry's catch rate as a conditional bound
- *(integration)* bound a leadership change by its previous request
- *(integration)* attribute a format move's pause by the leader's waits
- *(integration)* find a format move's own pause by its hand-over
- *(integration)* retry a format move only for a stall the host shows
- *(integration)* record leadership changes during a format move
- *(integration)* account for every write pause of a format move
- *(integration)* read back a handover write by its receipt
- *(embed)* read the change feed up to a settled end
- *(embed)* take the fewest allocations over fresh claim sets
- *(embed)* wait for each row's run before judging the table
- *(embed)* take timing out of the capped-store and table-pressure tests
- *(embed)* report what a current vector read missed
- *(embed)* take the least of three rounds in consumer write cost
- *(embed)* take the least of several decodes as their allocation cost
- *(embed)* compare change reads over the units both saw
- *(embed)* take the least of several label decodes as their cost
- *(embed)* ask again when a lead handover is superseded
- *(embed)* measure consumer write cost from empty memtables
- *(embed)* cover instances, dropped labels and a failed last fragment
- *(embed)* cover versions, packed deletes and silent maintenance
- *(embed)* tell a checkpoint's tables by their bytes, not their name
- *(embed)* cover a resumed stale registration and state-only recovery
- *(embed)* catch a full scrub run by the open itself
- *(embed)* show registered consumers cost an ordinary write nothing
- *(embed)* a cut's view is lost with its database
- *(embed)* let a refusal stand only after background work settles
- *(embed)* wait for the idle reaper's end, not a fixed sleep
- *(embed)* bench the open of a database that keeps a checkpoint
- *(embed)* the record written at the ceiling survives the reopen
- *(embed)* a store at the client ceiling closes and reopens
- *(vector)* drive slot reuse and wait for rebuild readiness
- *(embed)* consumer retention across kills, backups and readers
- *(embed)* kill a writer at random moments and reopen
- *(embed)* wait on a whole number of version allowances with is_multiple_of
- *(embed)* a change followed during a build keeps its gained nodes
- *(vector)* dump the graph when the outside search misses near
- *(embed)* show a transaction-isolation ranking failure's evidence
- *(embed)* show what an endpoint holds when a backup at its limit is refused
- *(embed)* a read continues at its timestamp on a replacement
- *(embed)* run the vanished text index test on Unix only
- *(embed)* import the kill signal on Unix only
- *(embed)* kill crash-test children with SIGKILL, not abort
- *(embed)* give a fold thirty seconds on a slow host
- *(embed)* take the least of a few counts for measuring that allocates nothing
- *(embed)* allow expect in the field dictionary tests
- *(embed)* bench temporal unique admission against the length of history
- *(embed)* temporal unique ownership and its history survive collection
- *(embed)* temporal unique ownership is restored after a kill
- *(embed)* a taker racing a release of a temporal unique value
- *(embed)* every key shape of a temporal unique index is held per instant
- *(embed)* temporal unique ownership under derived maintenance and across a reopen
- *(embed)* an ordinary holder of a shared label holds its value at every instant
- *(embed)* later facts leave what history knew before
- *(embed)* a stale certification executor changes nothing
- *(embed)* catch a change in force before its text index is prepared
- *(index)* count what reporting to an integrity record allocates
- *(index)* count a refused compound unique write by the allocator
- *(index)* size the catalog budget test so only the catalog decides
- *(index)* stop a fold at an exact step
- *(index)* a unique value taken on both sides of a change is held once
- *(index)* a fold interrupted by a close finishes after a reopen
- *(index)* a settle raced by a rebuild keeps the rebuilt documents
- *(embed)* cover expiry, merge, restore and failed declarations for label kinds
- *(embed)* keep an operation's outcome across a replacement
- *(embed)* accept a cascade the capacity scanner ran first
- *(embed)* report a table rebuild the open cannot finish
- *(embed)* refuse an unevaluable query vector in every top-k form
- *(embed)* measure the index top-k with the vector not returned
- *(embed)* measure the correlated join one row per key and as a search
- *(embed)* wait for reports and rebuilds before index checks
- *(embed)* cover the fallbacks of the batched correlated join
- *(embed)* wait for the recorded suspicion before a failing check
- *(embed)* measure a correlated join through a unique index
- *(embed)* count allocations per vector statement
- *(embed)* bench the index-served top-k shape, store beside the build
- *(embed)* measure vector statements end to end
- *(embed)* keep the cascade's data on hot until it moves it
- *(embed)* lower a full group to the supported minimum
- *(embed)* lower the limit below the data, not the transient charge
- *(storage)* keep a filled store's log room until the fill ends
- *(fixtures)* leave out memory another thread frees from the work's held
- *(storage)* ask a refused barrier again under the raised limit

### Bench

- *(server)* trace the replicated group under RUST_LOG
- *(embed)* time a STORAGE COLUMNAR batch write and a keyed read

### Wip

- ALTER NODE TYPE SET IMPLIES with per-label lookup generations
- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup

## v0.10.0 - 2026-11-19

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(server)* time a statement's stages in diagnostic builds
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(storage)* count compactions by what they did
- *(storage)* bounded material fold in commit order
- *(raft)* client writes take room granted by a majority
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(replicate)* record where history started when a consumer ends
- *(embed)* consumer registrations with retention in the database
- *(storage)* keep a store's own journal for its log consumers
- *(embed)* admit a routed command before it takes a thread
- *(session)* admit a statement before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(replication)* typed causal bounds and receipts
- *(storage)* use the io_uring backend by default
- *(raft)* measure log syncs and entry applies
- *(wire)* probe idle client and peer connections with keepalive
- *(raft)* carry the history domain with every database image
- *(query)* answer AS OF past the retention from temporal history
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(schema)* give labels a catalog identity records store
- *(schema)* declare type, implied and auxiliary labels
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* per-table pressure series that go with the table
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* keep a projection's effects and progress in one commit
- *(embed)* read committed changes as events from a cursor
- *(core)* name coalesced delete runs in the effect context
- *(core)* carry the logical effect context in the unit frame
- *(storage)* material accounting and log-ordered registry endings
- *(storage)* hold a temporal unique value per instant of valid time
- *(modality)* read temporal node versions as known at a system time
- *(modality)* assert temporal node versions in their history
- *(storage)* keep node history and write records keyed by their commit
- *(index)* keep label counts exact across an implication change
- *(storage)* give a cut's continuation its logical events
- *(embed)* time auto-commit attempts in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* ordinary consumer registrations hold no history
- *(replicate)* record what a consumer's resync followed
- *(storage)* bind history to the store's deployment before it lands
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(query)* change a node's type with RETYPE NODE
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(storage)* project committed units into logical change events
- *(storage)* seal the change-feed context at the writers
- *(storage)* fixed cut of a group member
- *(search)* keep both interpretations of a change in one text index
- *(storage)* name a fixed cut's history by its deployment
- *(storage)* fixed-cut source handoff for a standalone store
- *(storage)* trace what a footprint refusal was judged on
- *(vector)* score vectors exactly in binary64 with one reduction
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- *(readme)* drop the archived Python SDK
- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group
- *(query)* drop the type-keyed index reason from relabel
- *(raft)* name the feature-gated holder listing without a link
- *(storage)* drop links to private items and stray table text
- *(search)* state what settling a scope costs
- *(storage)* link a table's creation stamp to where it comes from
- *(storage)* describe the node history partition without a dash
- *(storage)* name a private helper without linking it

### Fixed

- address the code analysis findings on main
- *(server)* name labels at the current snapshot, not the complete one
- *(server)* copy a label's name out of its record within its room
- *(storage)* copy kept labels and label names only within their room
- *(server)* hold one change batch per stream and name labels by identity
- *(storage)* take a change read's working memory before allocating it
- *(storage)* bound a change read's memory where it is held
- *(storage)* deliver blob owner changes and refuse unknown components
- *(storage)* bind every node change's labels and type interpretation
- *(storage)* cover a visible raft write in the receipt
- *(server)* close peers' connections once consensus stops
- *(server)* stop consensus before draining connections
- *(embed)* record a cursor with the plan its pages ran with
- no blocking file, sleep or wait calls on async paths
- one-cut admin backup, exclusive bounded restore
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(raft)* end a leadership transfer once another member leads
- *(embed)* wait for a standalone causal bound without a thread
- *(session)* let a start's cancel and wait span its whole begin
- *(session)* stop an autonomous statement when its stream closes
- *(pg)* run PostgreSQL wire statements in the member's slots
- *(embed)* end a standalone start's causal wait with its cancel
- *(embed)* end a causal wait with its operation
- *(query)* read only views every commit below is applied at
- *(server)* bound the drain of connections on a stop
- *(storage)* report a write of unknown outcome as such
- *(index)* bound the fan-out everywhere and type every index refusal
- *(server)* map text search refusals like every other service
- *(search)* refuse text reads of an unknown commit, type not-ready
- *(query)* keep rows without a vector in a vector ordering
- *(storage)* refuse a hard limit below the supported minimum
- *(raft)* wait longer for a leadership transfer on a loaded host
- *(raft)* let an entry close the commits it carries
- *(bench)* read git state without optional locks
- *(storage)* charge a cut's clipped bounds and real scan state
- *(storage)* bound a cut entry's memory as a whole
- *(query)* charge evaluator memory before it is held
- *(index)* bound held memory in claim restating and the report queue
- *(index)* reserve room only for claims not held yet
- *(index)* keep a claim's charge only on what is kept
- *(index)* charge unique claims and checks for as long as they live
- *(index)* count a unit's derived fan-out before expanding it
- *(index)* charge an element's encoding room before it grows
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(schema)* bind a label's first use through the ordered log
- *(query)* charge exact dedup memory before allocating it
- *(embed)* refuse a projection batch that does not continue it
- *(embed)* report a storage memory stop as a budget refusal
- *(query)* remove a relationship property on REMOVE
- *(storage)* keep the stamp a table creation got
- *(storage)* end a journal copy at a whole entry, keep table stamps
- *(storage)* end a checkpoint's journal copy at its pins
- *(storage)* hold a table operation whole against a checkpoint
- *(storage)* take a checkpoint from pinned trees, without a flush
- *(embed)* build the transaction-end probe only for replication tests
- *(storage)* bound a cut's reads by the caller's budget
- *(storage)* qualify a group member's cut by its scope's tree
- *(storage)* bound a state cut by scope, settled entries and bytes
- *(storage)* refuse a cut whose view the store does not hold
- *(storage)* rerun journal reclamation on real grounds only
- *(storage)* keep charging what a failed checkpoint left
- *(storage)* wake a flush refused for room without a lost wakeup
- *(storage)* seal the replay floor and the records a rebuild keeps
- *(raft)* read a stored commit ceiling off the async runtime
- *(storage)* read a checkpoint's replay floor without opening it
- *(storage)* settle the Schema tree before the open reads it
- *(storage)* material accounting in a tree of its own
- *(query)* a vector index is its build's from registration
- *(storage)* owe the manifest write a deferred flush leaves to its barrier
- *(embed)* rebuild an index a build is filling instead of following a change
- *(query)* a cancelled vector build folds nothing further
- *(embed)* stop the running build before a rebuild writes its index
- *(query)* tell carried columns from an aggregate named like one
- *(query)* carry an entity grouped under two aliases once
- *(query)* keep a grouped node's properties through aggregation
- *(embed)* end a read's leadership proof with its operation
- *(routing)* run a rollback on a member out of slots
- *(raft)* meet a causal position at its applied prefix
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(embed)* a label's first node is no change for search indexes
- *(query)* count deleted implied labels and allow redundant implications
- *(query)* refuse readers of an index still following a change
- *(query)* activate an implication change once search follows it
- *(query)* reserve a vector index read's memory before allocating it
- *(index)* charge catalog changes to the statement and check skipped fields
- *(index)* walk the catalog by head when publishing or concluding parts
- *(index)* check every field of an integrity record read for its state
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse reads of a lagging text reader, own write refusal
- *(index)* bind text settling to one revision and one catalog state
- *(index)* write text documents under the interpretation held
- *(index)* judge a label's carriers by the view's own catalog
- *(index)* bind a text read to the interpretation its index holds
- *(query)* defer only the retyped nodes' index entries in RETYPE
- *(embed)* outwait the commits in flight before re-running a statement
- *(vector)* draw each HNSW level once and finite
- *(raft)* refuse a member without its vote with a typed error
- *(storage)* serve a rebuilt tree's history above its copy's floor
- *(storage)* refuse a rebuild from a damaged checkpoint copy
- *(storage)* rebuild a partition at its original seqnos
- *(storage)* rebuild a table only from provable state
- *(embed)* finish an interrupted table rebuild on open
- *(query)* plan subqueries with the index access paths
- *(query)* order by variables the projection drops
- *(storage)* capture the journal tail after a checkpoint's trees
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(replication)* wait for the leader's address, not pauses
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(storage)* route a node's later change by the labels its earlier left
- *(query)* charge every tuple expansion of index checks and conflicts
- *(index)* read a check's reason stored as bytes as the record does
- *(index)* keep a value's ownership revision while it is held
- *(index)* reap expired members kept in selection parts
- *(storage)* hold the table set still at a checkpoint's cut
- *(query)* stop a build's owner under the table lock
- *(query)* bound a grouped entity's copy by its charge, unallocated
- *(query)* charge a grouped entity's columns before copying them
- *(index)* read a reconciliation page at one snapshot in every mode
- *(index)* bind text interpretations to their installation
- *(index)* refuse a change until the previous one is folded
- *(storage)* read the stored closure for an offline group cut
- *(raft)* pace retries to a peer that refuses the stream
- *(raft)* settle joins and transfers on openraft 0.10
- *(raft)* hand leadership to the voter heard from last among equals
- *(raft)* a follower below its disk reserve takes no committed entries
- *(storage)* hold collection at the group's closed bound
- *(storage)* answer no commit ceiling while the Schema tree is owed
- *(storage)* closure ledger in the reserved keyspace
- *(storage)* keep each log prefix's commit ceiling exactly
- *(raft)* hand over again a sealed commit its own entry closed
- *(raft)* end a member's append stream when it stops
- *(storage)* keep member records from making closing entries due
- *(storage)* stop the log at its first failed write
- *(storage)* never found a new domain over retained history
- *(cluster)* take a replacement's membership only once committed
- *(cluster)* check both members of a replacement in one view
- *(cluster)* fence a replacement on the membership it checked
- *(cluster)* apply each change to a joint config left behind
- *(cluster)* start every membership change from a single config
- *(cluster)* resume a change left in its joint configuration
- *(cluster)* refuse a joiner on another member's store as a join
- *(raft)* bind promises to a member, write copy durably
- *(raft)* keep the purge point and a loss with the vote; replace a member
- *(raft)* keep a second copy of the member's vote
- *(storage)* a refused open removes the lock files it created
- *(replicate)* hold a new consumer's position while it registers
- *(search)* keep a landed text commit when the reader lags
- *(search)* commit the scope epoch with the documents
- *(session)* reserve a command's last answer before its slot is freed
- *(session)* pass a cancelled command's place on in its lane
- *(session)* end a command's wait for its turn with its cancel
- *(session)* open a commit's own transaction in the commit's slot
- *(session)* give a command's slot back before its last answer
- *(storage)* a cursor at the end follows every entry applied before it
- *(storage)* leave the open allowance to a store full of client writes
- *(storage)* bind a stored ceiling read to its ledger installation
- *(storage)* capture a checkpoint at one cut of the commit clock
- *(storage)* clip a cut's range deletes to its scope
- *(storage)* wake a failed journal reclamation when room returns
- *(storage)* remove a checkpoint that failed partway
- *(storage)* keep the recovery reserve's margin beside two starts
- *(storage)* charge the staged Schema copy before it is written
- *(storage)* read history before the binding when founding
- *(storage)* end a wait's waker registration with the wait
- *(storage)* keep the memtable start debt crate-private
- *(storage)* admit a write into an empty memtable for its flush
- *(storage)* count a flush allowance per memtable in the debt
- *(storage)* hold a value per instant while its unique index is built
- *(storage)* admit the commit timestamp a stamped key carries
- *(storage)* map a bound too short for a slot past the whole slot
- *(storage)* refuse only a change of what a typed label implies
- *(storage)* decide a schema read from the current state
- *(storage)* save the consensus state below half the space reserve
- *(storage)* name the key a pending-commit conflict is about
- *(storage)* close a dropped table's tree before removing its folder
- *(storage)* admit promise copy writes as recovery work
- *(storage)* let blob collection run below the free-space reserve
- *(storage)* flush and capture a table only while it lives
- *(storage)* no table file is made in a folder being dropped
- *(storage)* a second drop of a table drops the same table
- *(storage)* hold a table name until its drop finishes
- *(storage)* open a checkpoint on its clock, never compacted
- *(storage)* roll back a torn manifest tail instead of repairing
- *(storage)* sync a new journal segment's directory
- *(vector)* select an insert's links by the heuristic on every metric
- *(vector)* keep every HNSW node reachable when lists fill
- *(vector)* keep cosine exact for every finite vector
- *(wire)* end a waiting read when node connections close
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(server)* share one log reader across change streams again
- *(storage)* read free space off the write path
- record each statement once, in the database's advisor
- *(server)* write log lines from a dedicated thread
- *(core)* specialize proposal projection
- *(txn)* restate bound trends by moving the claims
- *(query)* read a node's schemas once per write
- *(query)* hashed exact DISTINCT, grouping and UNION
- *(storage)* take a statement's receipt at its own view
- *(embed)* open a checkpointed store without scrubbing it
- *(embed)* find the bench's written nodes through an index
- *(embed)* split statement cost CPU by thread and process, add I/O
- *(embed)* factor the statement cost measurement
- *(embed)* bench what the advisor costs a statement
- *(storage)* copy a cut's page into budget-charged blocks
- *(embed)* bench the whole cost of ordinary writes
- *(embed)* bench what consumer retention costs
- *(embed)* propose a first use of a name once, not per writer
- *(storage)* keep a transaction's writes in key order
- *(index)* refresh the integrity view without reading the evidence
- *(query)* build only the node properties a statement reads
- *(bench)* declare the label the label-scan bench adds
- *(bench)* measure label kinds on the write path
- *(query)* look the keys of a correlated index join up in batches
- *(query)* look a correlated index key up once per distinct key
- *(index)* record a batch of reports without copying it
- *(index)* keep no per-node or per-page scratch in reconciliation
- *(query)* read a property column without allocating
- index partition trees by discriminant, share index definitions
- *(raft)* log slow log groups from the write tail
- *(raft)* time the log sync phases under stage timing
- *(storage)* search a batch entry's seals, not scan them
- *(raft)* record the committed index off the raft core
- *(raft)* write the log from its sync thread, not the raft core
- *(storage)* leave a journaled tree's flush syncs to a barrier
- *(storage)* attribute complete-snapshot calls to their caller
- *(storage)* time the complete-snapshot wait under stage-timing
- *(storage)* check snapshot retention of the tree read only
- *(storage)* copy a transaction's snapshot read once
- *(storage)* read a unique value's staged owners by range
- *(storage)* export a generation's history by its own key range
- *(storage)* bench flush and compaction of a table
- *(vector)* reduce four AVX2 blocks vertically
- *(vector)* score exactly only candidates that can rank
- *(vector)* no per-evaluation clear of the reduction stack
- *(vector)* SSE2 exact kernels and cached sums of squares
- *(query)* bound property delta chains with whole writes

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(replicate)* run the registry service on its own thread
- replace chrono with jiff
- *(core)* restore shared proposal decoder
- *(schema)* store canonical labels and judge RETYPE by its result
- *(index)* open a reconciliation page by holding what it carries
- *(storage)* keep the table repair record crate-private

### Testing

- *(server)* count a flush refused for room as a full store
- *(cluster)* resolve a lost Committed answer across a leader stop
- *(server)* time a cursor from before its first page
- quote Windows paths in YAML and name what a test looked for
- *(server)* fill the store the CREATE runs on, small rows too
- *(integration)* diagnose a test server that is not ready in time
- *(integration)* one member's slow disk on real server processes
- stall a server's Raft log on real disk I/O for the move test
- cover complete views without a bound, standalone and index reads
- *(server)* a failed log write takes the server out of service
- *(modality)* read the change feed's memory where its units are built
- *(integration)* bound a server start at 60 s, not 15 s
- *(cluster)* resolve interactive commits across a leader stop
- let a follower's flush refill the grants, find a file binary
- *(integration)* read the membership from the leader only
- find the server binary and hold a reader on Windows runners
- *(integration)* judge an injected stall by the pauses over its span
- *(integration)* judge the frozen-leader control only on a quiet host
- *(integration)* require a member left alone to count no held sync
- *(integration)* prove a member's disk stall and check every attempt
- *(integration)* count other work on the host as its stall
- *(integration)* show CPU use per member in move pauses
- *(integration)* measure a move's write pauses while the workload runs
- *(integration)* show every refused write of a move's pause
- *(integration)* take only the group's disk stalls for the host's
- *(integration)* count the group's own I/O stalls toward a host stall
- *(integration)* state the retry's catch rate as a conditional bound
- *(integration)* bound a leadership change by its previous request
- *(integration)* attribute a format move's pause by the leader's waits
- *(integration)* find a format move's own pause by its hand-over
- *(integration)* retry a format move only for a stall the host shows
- *(integration)* record leadership changes during a format move
- *(integration)* account for every write pause of a format move
- *(integration)* read back a handover write by its receipt
- *(embed)* take timing out of the capped-store and table-pressure tests
- *(embed)* report what a current vector read missed
- *(embed)* take the least of three rounds in consumer write cost
- *(embed)* take the least of several decodes as their allocation cost
- *(embed)* compare change reads over the units both saw
- *(embed)* take the least of several label decodes as their cost
- *(embed)* ask again when a lead handover is superseded
- *(embed)* measure consumer write cost from empty memtables
- *(embed)* cover instances, dropped labels and a failed last fragment
- *(embed)* cover versions, packed deletes and silent maintenance
- *(embed)* tell a checkpoint's tables by their bytes, not their name
- *(embed)* cover a resumed stale registration and state-only recovery
- *(embed)* catch a full scrub run by the open itself
- *(embed)* show registered consumers cost an ordinary write nothing
- *(embed)* a cut's view is lost with its database
- *(embed)* let a refusal stand only after background work settles
- *(embed)* wait for the idle reaper's end, not a fixed sleep
- *(embed)* bench the open of a database that keeps a checkpoint
- *(embed)* the record written at the ceiling survives the reopen
- *(embed)* a store at the client ceiling closes and reopens
- *(vector)* drive slot reuse and wait for rebuild readiness
- *(embed)* consumer retention across kills, backups and readers
- *(embed)* kill a writer at random moments and reopen
- *(embed)* wait on a whole number of version allowances with is_multiple_of
- *(embed)* a change followed during a build keeps its gained nodes
- *(vector)* dump the graph when the outside search misses near
- *(embed)* show a transaction-isolation ranking failure's evidence
- *(embed)* show what an endpoint holds when a backup at its limit is refused
- *(embed)* a read continues at its timestamp on a replacement
- *(embed)* run the vanished text index test on Unix only
- *(embed)* import the kill signal on Unix only
- *(embed)* kill crash-test children with SIGKILL, not abort
- *(embed)* give a fold thirty seconds on a slow host
- *(embed)* take the least of a few counts for measuring that allocates nothing
- *(embed)* allow expect in the field dictionary tests
- *(embed)* bench temporal unique admission against the length of history
- *(embed)* temporal unique ownership and its history survive collection
- *(embed)* temporal unique ownership is restored after a kill
- *(embed)* a taker racing a release of a temporal unique value
- *(embed)* every key shape of a temporal unique index is held per instant
- *(embed)* temporal unique ownership under derived maintenance and across a reopen
- *(embed)* an ordinary holder of a shared label holds its value at every instant
- *(embed)* later facts leave what history knew before
- *(embed)* a stale certification executor changes nothing
- *(embed)* catch a change in force before its text index is prepared
- *(index)* count what reporting to an integrity record allocates
- *(index)* count a refused compound unique write by the allocator
- *(index)* size the catalog budget test so only the catalog decides
- *(index)* stop a fold at an exact step
- *(index)* a unique value taken on both sides of a change is held once
- *(index)* a fold interrupted by a close finishes after a reopen
- *(index)* a settle raced by a rebuild keeps the rebuilt documents
- *(embed)* cover expiry, merge, restore and failed declarations for label kinds
- *(embed)* keep an operation's outcome across a replacement
- *(embed)* accept a cascade the capacity scanner ran first
- *(embed)* report a table rebuild the open cannot finish
- *(embed)* refuse an unevaluable query vector in every top-k form
- *(embed)* measure the index top-k with the vector not returned
- *(embed)* measure the correlated join one row per key and as a search
- *(embed)* wait for reports and rebuilds before index checks
- *(embed)* cover the fallbacks of the batched correlated join
- *(embed)* wait for the recorded suspicion before a failing check
- *(embed)* measure a correlated join through a unique index
- *(embed)* count allocations per vector statement
- *(embed)* bench the index-served top-k shape, store beside the build
- *(embed)* measure vector statements end to end
- *(embed)* keep the cascade's data on hot until it moves it
- *(embed)* lower a full group to the supported minimum
- *(embed)* lower the limit below the data, not the transient charge
- *(index)* pass over a catalog of unrelated definitions in a small budget
- *(index)* state what the shape agreement test catches
- *(index)* fail the shape agreement test on a variant it lacks
- *(index)* leaving a unique value too long to hold writes nothing
- *(index)* a fold never brings back a posting a writer removed
- *(query)* cancel a build only once it runs in the double-cancel test
- *(index)* measure the report queue's memory apart from its accounting
- *(query)* tell a woken snapshot read from a timed-out one by margin
- *(query)* measure the distributed top-k merge
- *(raft)* close the writes before an offline cut of the store
- *(raft)* pick the stored ceiling position from what the ledger holds
- *(raft)* pin the stored ceiling read bound, cancellation and shutdown
- *(raft)* bench the closure ledger's window, lookups and load
- *(raft)* start a clocked group's test once every member follows
- *(raft)* show each member's state when a stalled sync moves a term
- *(raft)* purge only entries the log has written
- *(raft)* sealed closure tests stand apart from local records
- *(raft)* measure stamping a batch entry's closed bound
- *(raft)* seal the cluster tests' writes as commits are
- *(raft)* retry a sealed write after an unknown outcome
- *(raft)* wait for the member to apply before losing its tree
- *(raft)* a stalled log sync keeps the leader
- *(raft)* a failed log write stops consensus and the node restarts
- *(raft)* let the refused bound lie above the read one
- *(raft)* finish a conversion cut short at the marker
- *(raft)* count journal syncs for an unchanged vote
- *(raft)* catch an unchanged vote appended to the journal
- *(raft)* resume a replacement on another leader, refuse old votes
- *(raft)* run the lost-answer case around the actual leader
- *(session)* open the gate however an unread-session setup ends
- *(session)* drive the unread-session cases by observed state
- *(storage)* a backup at the limit may see room given back meanwhile
- *(storage)* capture the store's log in the full-store cleanup test
- *(storage)* name the charges a barrier finds no room beside
- *(storage)* ask a refused barrier again under the raised limit
- *(storage)* wait for flushes by deadline, not a fixed budget
- *(storage)* hold a settled persist to its own success
- *(storage)* fail the installation of a persist on its own
- *(storage)* show a persist sweep reaching an unknown installation
- *(storage)* sweep a background flush's failures across a power cut
- *(storage)* a compaction stopped by the limit holds no room
- *(storage)* fill a capped store until a one-byte write is refused
- *(storage)* assert shared cut page block
- *(storage)* keep unit retirement out of the replay multiplicity check
- *(storage)* the recovery floor's limit as a compile-time check
- *(storage)* bench what the material accounting costs the writes
- *(storage)* give the queued-flush test room on a loaded host
- *(storage)* use is_multiple_of in the mixed load test
- *(storage)* mixed reads, writes and compactions on the default file system
- *(storage)* a power cut never leaves history without its domain
- *(storage)* name the candidate implication in the admission test
- *(storage)* build the candidate test schema with its own fields
- *(storage)* fail every matching op of a persist
- *(storage)* fail only the persisting partition's files
- *(storage)* wait for the drop to close the tree, not for a sleep
- *(storage)* measure the copy's peak from a steady store
- *(storage)* model clean-stale pages and torn files
- *(storage)* fail each step of a promise copy write
- *(storage)* compare table tree paths absolute, as the tree config does
- *(storage)* compare table tree paths against the endpoints as configured
- *(storage)* hold a slowed table's rows to the write rate
- *(storage)* judge each table into its own verdict and one metrics series
- *(storage)* check the tail-captured segment's bytes on every platform
- *(fixtures)* leave out memory another thread frees from the work's held
- *(vector)* keep the graph dump, drop the per-removal backtraces
- *(vector)* record who removed an id in the graph dump
- *(vector)* choose the exact kernel set for a bench run
- *(vector)* measure the production exhaustive scan, not the unused flat index
- *(vector)* qualify exact vector evaluation before and after
- *(wire)* check the accepting socket's options on windows

### Bench

- *(server)* trace the replicated group under RUST_LOG
- *(embed)* time a STORAGE COLUMNAR batch write and a keyed read
- *(raft)* measure an idle group's heap and a write burst
- *(raft)* name ledger lookups by the cache, not by temperature
- *(raft)* observe the copy's footprint inside a write
- *(raft)* wait for a leader that confirms its lease
- *(raft)* give the recovery image a promised term above 1
- *(raft)* measure recovery, the copy's peak footprint and reads
- *(raft)* trace each commit against the device's I/O
- *(raft)* separate leadership seen from confirmed
- *(raft)* bound each promise cost to its own span
- *(raft)* measure what keeping consensus promises costs
- *(storage)* separate foreground and full accounting cost
- *(storage)* measure statement flushes on a fresh store per series

### Wip

- ALTER NODE TYPE SET IMPLIES with per-label lookup generations
- keep only a label change's difference apart in the lookup
- reconcile the label lookup through the implication change

## v0.9.0 - 2026-10-24

### Added

- *(storage)* wire the remaining lsm-tree 6.0 controls
- *(storage)* one I/O budget for compaction and scrub
- *(routing)* read a routed answer as its rows are asked for
- *(embed)* run a host's commands through any member
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(cluster)* route operation calls to the leader between members
- *(cluster)* serve clients through any member
- *(txn)* hold interactive transactions on their owner
- *(server)* serve PublishSchema and AwaitSchema
- *(schema)* prove label definitions in the background
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(crypto)* qualify isolated transport providers
- *(embed)* bound what routed commands hold on the executing member
- *(routing)* send a routed answer as it is produced
- *(embed)* every member reaps idle transactions
- *(storage)* answer a blob write only once it is durable
- *(embed)* carry a constraint kind as typed bounded fields
- *(server)* take no periodic checkpoints by default
- *(storage)* refuse a group member's store an own journal
- *(embed)* release the store before a member's shutdown returns
- *(raft)* separate entropy from tls selection
- *(embed)* constrain pure-Rust parser closure
- *(tls)* [**breaking**] require explicit host selection
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(index)* check every generation in one sorted pass
- *(session)* open a transaction with its first statement
- *(query)* bound property delta chains with whole writes

### Refactored

- *(crypto)* [**breaking**] share RustCrypto provider
- *(tls)* keep identity policy in wire

### Testing

- *(server)* select tls in identity fixtures
- *(server)* keep the label replication test's leader on a busy host
- *(server)* serve command routing in the follower write test
- *(session)* a commit in flight survives its stream going away
- *(tls)* expose implicit provider selection

### Bench

- *(embed)* measure schema packages against single calls

## v0.8.0 - 2026-10-23

### Added

- *(storage)* wire the remaining lsm-tree 6.0 controls
- *(storage)* one I/O budget for compaction and scrub
- *(routing)* read a routed answer as its rows are asked for
- *(embed)* run a host's commands through any member
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(cluster)* route operation calls to the leader between members
- *(cluster)* serve clients through any member
- *(txn)* hold interactive transactions on their owner
- *(server)* serve PublishSchema and AwaitSchema
- *(schema)* prove label definitions in the background
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(schema)* prove presence and type constraints in the background
- *(embed)* send an unsent command again within its deadline
- *(embed)* say where an ingress command ran
- *(embed)* publish a schema package as a client operation
- *(embed)* publish schema packages in one catalog commit
- *(raft)* send snapshots from pinned trees, compact on flush
- *(query)* log when an index check starts and how it ends
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- *(modality)* fix a broken link in the blob store docs
- *(storage)* describe a lost frame without linking a private item

### Fixed

- *(embed)* bound what routed commands hold on the executing member
- *(routing)* send a routed answer as it is produced
- *(embed)* every member reaps idle transactions
- *(storage)* answer a blob write only once it is durable
- *(embed)* carry a constraint kind as typed bounded fields
- *(server)* take no periodic checkpoints by default
- *(storage)* refuse a group member's store an own journal
- *(embed)* release the store before a member's shutdown returns
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(embed)* move a constraint kind's fields into the wire
- *(query)* [**breaking**] bound SQL without native helpers ([#72](https://github.com/structured-world/coordinode/pull/72))
- *(embed)* stop routed statements when their session drops
- *(embed)* refuse a routed reply past the bound instead of queueing it
- *(embed)* send a write to the leader before it runs elsewhere
- *(routing)* end a routed answer with its last frame
- *(embed)* bound a routed error before encoding it
- *(storage)* tell a group member's store by its bound consensus log
- *(storage)* make the journal's retirement into a group restartable
- *(embed)* let the catalog decide an owned index name in packages
- *(vector)* rank distances in a total order, ties by id
- *(query)* drop an index report of damage that is already repaired
- *(query)* rescan when the history under a build's snapshot is released
- *(query)* rescan a vector build whose partition was replaced before its scan
- *(raft)* count the snapshot trigger as engine work until its task ends
- *(raft)* send a snapshot chunk as one binary blob
- *(storage)* recover lost writes inside a sealed oplog segment
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(index)* check every generation in one sorted pass
- *(session)* open a transaction with its first statement
- *(index)* project, checksum and bind index check passes
- *(routing)* carry routed commands on one session per member
- *(routing)* send a routed answer's ready events as one message
- *(schema)* prove a package's labels in one certification
- *(storage)* flush columnar tables in the background
- *(storage)* keep vector truth values in the block cache
- *(storage)* order tree syncs, flush devices at promises
- *(wire)* size tonic's per-call buffers for small messages
- *(wire)* reuse the zstd contexts across messages
- *(query)* bound property delta chains with whole writes

### Testing

- *(server)* keep the label replication test's leader on a busy host
- *(server)* serve command routing in the follower write test
- *(embed)* corrupt the largest table, not an empty reserve file
- *(storage)* stop leaning on the 5.x file layout
- *(index)* report the slowest recovery lookup
- *(embed)* routed commands keep their concerns and time left
- *(embed)* routed transactions across renewal and revocation
- *(embed)* races between idle expiry, explicit ends and leader loss
- *(embed)* routed commands across leader change, ownership, order
- *(embed)* hold vector builds instead of racing them
- *(embed)* seat the blocking build before queueing behind it
- *(embed)* schema packages under concurrency and in a group
- *(query)* let the maintainer take a write after a rescanned build
- *(query)* wait for the build's snapshot, not a fixed sleep
- *(storage)* cut the power at data syncs as well as full ones
- *(raft)* cut off only a member that follows the leader
- *(raft)* name what still holds the engine after a shutdown
- *(session)* a commit in flight survives its stream going away
- *(storage)* match synced tree paths with either separator
- *(storage)* a persist flushes the device of every endpoint
- *(storage)* retirement segments brought back by a cut are retired again

### Bench

- *(embed)* measure schema packages against single calls
- *(embed)* measure reopening after a death with index copies in use
- *(routing)* report how long a leader change keeps a host from writing
- *(routing)* measure routing under load and across leader changes
- *(routing)* measure an echo over the members' own mutual TLS
- *(routing)* measure the transport floor under a routed call
- *(embed)* measure the bare route and use parameters
- *(embed)* a routed command against the same command at the leader

## v0.7.3 - 2026-10-18

### Added

- *(operation)* configurable admission window
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* scrub blob files and tune local journal compaction
- *(storage)* apply each recovered cache write once
- *(raft)* answer writes a leader can no longer commit
- *(storage)* land a volatile write once, through the log
- *(storage)* let a catalog commit wait for a claim in flight
- *(query)* answer that an object exists from durable records
- *(storage)* never copy a checkpoint over a file it holds
- *(storage)* keep a node's own records across a rebuild
- *(query)* register a vector index generation once
- *(index)* never register an index dropped since its publication
- *(query)* report the outcome an index check recorded
- *(query)* register a text index generation once
- *(raft)* keep snapshot captures on the engine's filesystem
- *(raft)* reopen an enrolled member as a member
- *(raft)* count blocking work holding the engine at shutdown
- *(replicate)* keep heartbeats from ending change streams
- *(session)* answer a commit repeated while it resolves
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(storage)* defer the log sync of volatile writes, not the write
- *(storage)* flush the device only where recovery needs it
- *(storage)* index registered commits by key
- *(embed)* publish nothing for an unchanged schema definition
- *(query)* bound property delta chains with whole writes

### Testing

- *(cluster)* wait for a killed follower's replay
- *(storage)* wait for capacity to recover after a cascade
- *(embed)* measure how long a store takes to open
- *(query)* run the N+1 window tests on given instants
- *(storage)* cover crashes inside log truncation and compaction

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity
- *(wire)* per-database inter-node security context
- *(wire)* establish inter-node peer identities
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(server)* send timestamps as timestamps, signed
- *(cdc)* age a consumer's lag from committed work only
- *(cluster)* admit foreign-domain SVIDs as clients
- *(backup)* restore JSON floats bit for bit
- *(raft)* a member that lost committed entries rejoins without a vote
- *(storage)* recover oplog segments that lost writes mid-log
- *(storage)* keep oplog segments inside the retention window
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

### Testing

- *(cluster)* move a member only once it holds the log

## v0.7.1 - 2026-10-13

### Added

- *(index)* carry the peer's proof with a generation's history
- *(index)* carry index copy proofs through transfers
- *(index)* guard each local index copy before it serves
- *(server)* configure the auto-commit re-execution budget
- *(storage)* store index generations under local installations
- *(session)* cancel a running statement through its budget
- *(query)* refuse an unproved index read that would leave the budget
- *(query)* add a per-statement memory and time budget
- *(server)* serve index checks and rebuilds over gRPC
- *(index)* check B-tree indexes against their records and repair them
- *(config)* make the index feed capacity a setting
- *(server)* log slow statements
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build
- *(schema)* admit index builds as inspectable operations
- *(index)* label posting codec and lookup catalog record
- *(vector)* run index searches against the statement budget
- *(query)* run per-row subqueries under a part of the budget
- *(query)* charge graph traversal to the statement budget
- *(storage)* keep exact edge cardinality counts at commit
- *(core)* count edge cardinality over logical identities
- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* show this member's index copies
- *(query)* account procedure calls and node and document rewrites
- *(search)* run text index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(cypher)* add REINDEX and index check procedures
- *(query)* count a label's nodes from its counter
- *(query)* account rank fusion and document scores
- *(search)* run encrypted index searches within the statement budget
- *(query)* charge write operators to the statement budget
- *(replicate)* fill a generation's replacement from a peer
- *(storage)* replace a generation's local installation
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Documentation

- *(cypher)* describe label scans over the label lookup

### Fixed

- *(server)* read the config file without unsafe-libyaml
- *(server)* carry a session cancel to the leader and charge merges
- *(search)* keep text statistics to what readers see after a failed write
- *(query)* leave a build the member cannot take to the leader
- *(server)* exit when consensus stops on a fatal error
- *(reads)* reuse the statement schema view
- *(raft)* fence follower cuts with a closed bound
- *(query)* search temporal labels at their valid state
- *(server)* list labels from the counters, under a read lock
- drop the upgrade path from 0.6 stores
- *(vector)* mark an index ready only at a build's handover
- *(storage)* mark a partition capture with the engine format
- *(core)* key an edge discriminator by its complete value
- *(query)* a label scan arms no use guard on the lookup's copy
- *(storage)* refuse a write over a moved index binding as a conflict
- *(embed)* run an auto-commit statement again after a refused commit
- *(query)* refuse a duplicate trigger name as an existing object
- *(index)* bind writes to a definition compaction has settled
- *(storage)* read a record's latest value at the present
- *(query)* decide index mark durability in the order of its removal
- *(query)* store index unfitness when found and lift it only as proved
- *(query)* keep a member's unfit index copy excluded until proved here
- *(index)* check a unique entry's holder against its record
- *(search)* parse the documented text query language
- *(search)* highlight the words a fuzzy search matched
- *(search)* match every word a text prefix starts
- *(embed)* fence the vector freshness watermark at a cut
- *(embed)* keep a failed index fold out of later releases
- *(storage)* let a catalog change wait for admitted writers
- *(query)* stop and join index build executors when a database closes
- *(storage)* wait for every older transaction in an index build
- refuse to open over unreadable index and consensus state
- *(index)* refuse to open over an index catalog record it cannot read
- *(index)* bind builds and checks to the definition, not a held version
- *(index)* bind a check's repair to the check its executor holds
- *(storage)* fold node deltas into a whole write of the same node
- *(storage)* hide rows a transaction deleted from its scans
- *(modality)* refuse an unresolved temporal edge type on every write
- *(index)* stop a check whose generation the index left
- *(query)* never lift a failed index mark by touching the disk again
- *(query)* treat an index mark whose removal failed as unknown
- *(query)* end a vector build at its ready mark
- *(query)* mark a built vector index ready after its tail fold
- *(query)* keep the edge discriminator in the query fingerprint
- *(storage)* bound a Raft generation history by its applied entries
- *(search)* run a text prefix as a term range
- *(search)* refuse writes after a lost text-index writer
- *(search)* carry no fictitious birth time in text documents
- *(storage)* hold the retention window from the first watermark
- *(storage)* admit a replacement's writes like any other write
- *(storage)* announce an applied entry before a reader can see it
- *(storage)* release commit claims where the writes land
- *(storage)* flush memtables sealed while the queue was full
- *(storage)* keep the timeline docs free of private links
- *(vector)* keep concurrent HNSW inserts apart from their neighbours
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(storage)* keep five minutes of MVCC history by default
- *(cdc)* answer a consumer's progress age without rereading the log
- *(query)* stream node scans within the statement budget
- *(query)* reap every TTL target in one read of the shard
- *(query)* write a top-level SET as a property delta
- *(storage)* admit bounds by the way writes move the count
- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(storage)* borrow node bytes during decode
- *(query)* bound property delta chains with whole writes
- *(query)* take TTL candidates from a ready anchor index
- *(query)* pass over other labels' records by their labels
- *(query)* write a change carrying most of a record whole
- *(storage)* finish a generation import without flushing
- *(storage)* hard-link sealed journal segments into checkpoints

### Refactored

- *(schema)* drop the property uniqueness flag and index adoption

### Testing

- pin the statement budget across index repair answers
- *(server)* drop timing prints from the follower build test
- *(server)* take cdc raft-tail timestamps from the clock
- a scoped uniqueness survives a restore and a repair replicates
- unreadable state refuses the loaders and a replicated member
- *(cluster)* read recorded checks where they replicate to
- *(cluster)* a follower checks its own index copy after a crash
- *(integration)* match the refusal of a directory two formats behind
- *(index)* check index copies after a server crash only
- *(integration)* measure the group, not a held write, in version moves
- *(integration)* ask every member for the voters after restarts
- *(schema)* cover the refusals of edge identity
- *(core)* equal starts do not merge independent edge instances
- *(embed)* a restored store fills its label lookup
- *(embed)* pin the label postings a write moves
- *(index)* a mount lookup beside large segments reads only mounts
- *(index)* label lookup after a crash and across temporal holders
- *(index)* cover compound checks, deletes and check takeover
- *(index)* race two writers for a value of a suspect unique index
- *(index)* measure lookups while an index check repairs
- *(embed)* hold the node until a single-attempt statement returns
- *(index)* check partial, sparse, derived and temporal indexes
- *(embed)* keep the re-execution test beside the executor
- *(bench)* keep the index wrong for every measured fallback run
- *(bench)* measure lookups answered by the index and by the records
- *(embed)* cover reads within the statement budget
- *(embed)* change a record through the node store in index checks
- *(search)* cover AS OF after a rebuild and a write the worker cannot fold
- *(bench)* keep the text history bench's T0 inside the retention window
- *(index)* index nodes created together under their own ids
- *(embed)* rank unfolded and own text writes against a fresh index
- *(schema)* cover type definitions and repair outcomes
- *(index)* exclude a copy a dead run left guarded from a capture
- *(index)* cover the edges of index copy transfer
- *(query)* fail every flush in the index mark fault tests
- *(storage)* prove a persist after a failed one keeps its write
- *(query)* bound the repairs a backfill page may make
- *(query)* cover a suffix collision and suffix exhaustion in duplicate repair
- two checks that failed on loaded CI runners
- *(raft)* wait for leadership before proposing in write-path tests
- *(search)* keep final statistics through segment merge and reopen
- *(search)* cover refused and zero birth-time reads
- *(storage)* keep generation-tagged keys out of the round-trip property
- *(storage)* keep a transaction's view and conflicts across a switch
- *(storage)* drop a replacement when a Raft snapshot replaces the index
- *(storage)* cover a replacement's registration, readers and rebuilds
- *(storage)* cover a replacement against concurrent effects
- *(storage)* keep each test's doc comment with its test
- *(storage)* replay kept cardinality counts once after a power cut
- *(storage)* race edge commits through the whole pipeline
- *(storage)* first edges into different pairs share an upper bound
- *(storage)* cover kept counts on every commit path

### Bench

- *(embed)* report text-index resources and recovery

## v0.7.0 - 2026-10-06

### Added

- *(index)* enforce unique values while an index builds
- *(index)* inspectable, tunable and fault-safe index builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(session)* per-statement settings and source; driver on the session
- *(server)* configurable statement consistency defaults
- *(session)* say when a subscription batch left events waiting
- *(session)* serve change-stream subscriptions on the session
- *(search)* answer text and vector searches at a named timestamp
- *(cluster)* bring replicated text indexes live on every member
- *(raft)* share one connection per peer across groups
- *(raft)* name the consensus group in every raft message
- *(storage)* pause writes when the disk runs low, keep serving reads
- *(cluster)* serve a read-only member's reads as of its last commit
- *(cluster)* report each member's version and the group's write pause
- *(cluster)* match group members by version and move a group by majority
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(server)* configure storage block compression from the config file
- *(query)* [**breaking**] procedure catalog with typed signatures
- *(cdc)* [**breaking**] explicit retention policy and acknowledged progress per consumer
- *(vector)* remove nodes and reuse their slots beside live search
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(server)* add a healthcheck command backed by a real /ready
- *(query)* let the caller bound the wait for a building vector index
- *(server)* [**breaking**] drop seqno-bounded incremental backups
- *(client)* subscribe to change streams over a persistent session
- *(query)* read temporal nodes at the statement's current time
- *(index)* build full-text and vector indexes as member-owned builds
- *(embed)* run a TTL reap pass on demand
- *(modality)* insert vectors under the shared index lock
- *(storage)* report local commits on the applied feed
- *(vector)* insert through a shared borrow, concurrently with search
- *(vector)* track whether each node is live

### Documentation

- *(server)* drop a pointer to an internal log from a test header
- *(server)* drop internal ids and document paths
- drop internal task and decision ids from four modules
- state the rules in source comments instead of pointing at a local file
- *(cluster)* drop internal ids and document paths
- state design reasons instead of citing other codebases
- drop internal ids from core, modality, site theme and examples
- *(core,embed)* replace leftover document stand-ins in comments
- *(core)* drop internal ids and document paths
- *(cypher)* describe temporal reads and unique scope in the reference
- *(embed)* resolve the RestoreError links in Database::restore
- *(embed)* drop internal ids and document paths
- *(modality)* drop internal ids and document paths
- *(query)* drop internal ids and document paths
- *(raft)* drop internal ids and document paths
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(replicate)* stop linking a private constant from public docs
- *(storage)* drop a public link to a private constant
- *(storage)* state the durability invariants instead of their ids
- *(storage)* drop internal ids and document paths
- *(vector)* drop internal ids and document paths

### Fixed

- *(server)* record the consensus and compaction metrics the server describes
- *(server)* record the query metrics the server describes
- *(server)* record the gRPC and change-stream metrics the server describes
- *(session)* a Cypher SET changes its own session, not the database
- *(session)* run statements under their settings on the unary path
- *(session)* answer a failed statement with its real status
- *(cdc)* wake a parked stream when its registration changes
- *(search)* answer unfolded writes exactly instead of waiting
- *(server)* refresh index definitions only when one applies
- *(vector)* maintain vector indexes from committed writes
- *(search)* maintain text indexes from committed writes
- *(raft)* take a snapshot when the log grew, never on a clock
- *(schema)* hold every uniqueness as a constraint owning its index
- *(cluster)* restart a member that holds its group's data
- *(server)* stop reporting ready once consensus has stopped
- *(server)* explain the plan ExecuteCypher runs
- *(server)* report an auto-commit write conflict as retryable
- *(cdc)* refuse a resume past purged log instead of skipping
- *(restore)* [**breaking**] keep every NodeId, refuse issued ones, restore schema and indexes
- *(build)* keep aws-lc out of the server binary
- *(raft)* keep snapshots in a file, not in memory or the store
- *(server)* refuse MiB sizes that do not fit instead of clamping
- *(server)* refuse unknown schema enum values instead of guessing
- *(raft)* wait for leadership transfers and checkpoints to finish
- *(server)* bind the gRPC port before opening storage
- *(server)* keep the hop count of a forwarded request
- *(server,s3)* stop deleting chunks another blob still reads
- *(server)* report an unusable storage topology instead of panicking
- *(server)* roll back idle interactive transactions on a timer
- *(raft)* bound the linearizable lease read by the fence timeout
- *(cdc)* keep a slow reader registered; configure stream pacing
- *(cdc)* stream applied Raft log entries from the log's own files
- *(vector)* offline an index whose build cannot start
- *(replicate)* repair partitions at an exact raft position
- *(raft)* build snapshots from a capture at their log id
- *(core)* draw proposal ids from a fresh range per process
- *(cluster)* a member at an older version than its group is behind
- *(raft)* keep acknowledged writes across a restart over a snapshot
- *(schema)* hold a strict temporal label's schema on every version
- *(query)* keep undeclared properties where reads find them
- *(index)* release the build config lock before backfilling
- *(search)* search a transaction's own uncommitted writes
- *(search)* drop debug output from the text worker
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(storage)* return a transaction's prefix scan in key order
- *(query)* match and write every label of a node pattern
- *(query)* find an unlabelled temporal traversal target
- *(query)* bind the TRANSFER EDGES edge variable during analysis
- *(query)* say why a temporal write is refused, without internal ids
- *(vector)* maintain replica indexes from applied entries
- *(vector)* build indexes from a tap of applied writes
- *(storage)* rebuild from what the checkpoint trees hold
- *(storage)* survive a crash inside a partition rebuild
- *(storage)* replay the embedded journal by per-partition coverage
- *(deps)* require the lsm-tree release the code needs
- *(schema)* read a schema's pointer and body from one snapshot
- *(query)* finish a vector build under writes that never pause
- *(raft)* settle membership and shutdown under load
- *(query)* filter anonymous edges on inline properties
- *(query)* treat Windows and Unix source paths as one call site
- *(cluster)* count only reachable voters toward a version majority
- *(storage)* record a directory's migration only when its open succeeds
- *(raft)* let a purge below what is already purged do nothing
- *(raft)* honour the limiter bypass for every write concern
- *(raft)* publish the applied index when a snapshot is installed
- *(raft)* stop without waiting on a group that is gone
- *(raft)* wait out snapshot work on shutdown
- *(storage)* [**breaking**] name the upgrade path from 0.6 stores
- *(raft)* resume and purge the raft log by per-tree apply coverage
- *(storage)* cover columnar tables in recovery and in snapshots
- *(replicate)* keep heartbeats visible while their write is in flight
- keep heartbeats of a failed flush, lsm-tree 5.11.10
- *(search)* score full-text against the live documents only
- *(storage)* sample the partition footprint without capacity limits
- *(storage)* bound the time-travel horizon by data partitions only
- *(storage)* read the oplog tail without decoding the last sealed segment
- *(storage)* never serve a tiered-cache value a later write replaced
- *(storage)* enforce version conditions on unwritten keys
- *(storage)* skip delete-pending files in retention stats on Windows
- *(storage)* keep the raft coverage reset tombstone below its base
- *(vector)* leave no node unreachable after a build batch
- *(vector)* stop a removed node being a result before its count drops
- *(vector)* hand the entry point to an updated node, seed reorder at it
- *(vector)* keep node metadata at stable addresses
- *(vector)* recompute neighbour edits after a lost CAS
- *(vector)* publish layer-0 neighbour lists whole
- *(vector)* build large insert_batch in rounds
- *(vector)* publish upper-layer neighbour lists whole
- *(vector)* keep a reinserted HNSW node reachable

### Performance

- *(cdc)* recheck a registration only after a write to it applies
- *(storage)* publish where the oplog starts instead of listing it
- *(cdc)* read the log once for every change stream
- *(index)* read uncovered nodes once per index per commit
- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard
- *(replicate)* leave floor raises to the background sweep
- *(storage)* keep no time-travel history of system partitions
- *(storage)* tail the oplog from where the last read stopped
- *(storage)* measure the apply pauses of copies and installs
- *(storage)* measure what apply coverage costs
- *(vector)* keep publication counters on their own cache lines

### Refactored

- *(index)* name indexes by stable identity and generation
- *(cluster)* one chunk table, shards numbered from 1
- *(query)* pair the vector registry with its build engine
- *(vector)* shard the id map for concurrent inserts
- *(vector)* create the node stores through a shared borrow
- *(vector)* keep node codes in the stable store
- *(vector)* keep layer-0 nodes at stable addresses
- *(vector)* keep only RaBitQ codes in the code block

### Testing

- follow member-owned vector readiness and the build executor
- *(server)* draw the HNSW quality test's vectors independently
- *(server)* CALL listing and refusal through ExecuteCypher
- *(server)* cover version conditions through the public commit
- *(server)* name schema proto enums instead of their integers
- *(storage,raft)* cut power at every sync and write, and upgrade a v0.6.0 store
- *(session)* keep a subscription's end that precedes the cancel answer
- check index membership and a subscription's end exactly
- *(schema)* cover constraint recreation, name races and snapshot transfer
- reserve test ports across processes and catch failed starts
- *(integration)* name tests by behaviour, not by ids
- make the suites pass on any target dir and as root
- *(index)* two concurrent creates of one index name
- *(embed)* bench a unique-index point read as its node is rewritten
- *(embed)* a reopened engine starts with a cold tiered cache
- *(embed)* wait for the vector worker before calibrating from the graph
- *(embed)* check past full-text reads against an index built from the snapshot
- *(embed)* wait for the vector worker before reading the graph
- *(query)* cover temporal reads after a correction and at signed instants
- *(embed)* count live cold tables after a reopen
- *(embed)* prove the temporal unique reservation by its reason
- *(embed)* wait for a node to reach the HNSW graph
- *(embed)* allow expect in the traversal and label tests
- *(embed)* find checkpoint-shared tables by name, not inode
- *(raft)* cover log retention, failed rebuilds and interrupted installs
- time the watermark advance from the read it unblocks
- *(cluster)* abandon a version move by re-adding the updated member
- *(raft)* poll for snapshot builds instead of sleeping on them
- *(raft)* pin the snapshot install's ordering guarantees
- *(raft)* cut open replication streams in the partition nemesis
- *(replicate)* wait for the floor after a bounded consumer ends
- *(storage)* name the recorded metric type in the compaction metrics test
- *(vector)* reuse one index across the removal-count rounds
- *(vector)* wait for the build queue instead of sleeping
- *(vector)* size the layer-0 replace race for miri

### Bench

- *(server)* add a mixed insert/update/delete/read mode
- *(vector)* search during concurrent inserts

## v0.6.0 - 2026-09-23

### Added

- *(server)* configure the planner statistics lifetime
- *(query)* a write reports the version it produced
- *(server)* expected-revision writes over gRPC
- *(txn)* make the snapshot wait an operator setting
- *(txn)* bound the commits a node admits at once
- *(txn)* writers state what their result depends on
- *(txn)* refuse a commit that breaks a declared condition
- *(server)* name the field in a refused write concern
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* measure retained MVCC history per partition
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
- *(txn)* typed invariant claims and their compatibility
- *(embed)* expected-revision writes on the embedded handle
- *(txn)* write a record only at the version it was read at
- *(txn)* make a read at a named timestamp wait for what it covers
- *(txn)* protect a MERGE that acted on an absence it observed
- *(txn)* decide the remaining condition classes and measure the guard
- *(cluster)* [**breaking**] refuse a join from a node that holds data
- *(storage)* reserve and decide invariant claims
- *(storage)* compress cold levels with zstd by default

### Documentation

- *(license)* apache-2.0 for driver and proto
- fix broken links and stray tags in the API docs
- fix broken and private intra-doc links
- *(test)* stop the vector-filter test claiming an acceleration it lost
- *(test)* correct what the forced-offload end-to-end test covers

### Fixed

- *(query)* answer a past timestamp only from history
- *(raft)* wait for the previous membership change to commit
- *(server)* open the database for maintenance as the server does
- *(server)* default the write concern to majority
- *(search)* index compound words in chinese text
- *(storage)* adopt per-key mvcc retention
- *(core)* encode node records canonically
- *(embed)* rebuild the planner's counters after a restore
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* recover the journal segment a killed process left open
- *(storage)* report damaged planner statistics
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(txn)* validate against the view a transaction read, not its timestamp
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(query)* create the edge of a path with anonymous nodes
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly
- *(storage)* keep adjacency operands in the order they were staged
- *(cluster)* publish existing data as the group's base state
- *(raft)* publish own address before adding a peer
- *(storage)* commit w:0 writes through the log
- *(storage)* open a partition whose L0 holds more than 255 runs
- *(txn)* close the window between validating a write and applying it
- *(txn)* count an instance bound over the attempt's own entries
- *(storage)* refuse a counter that leaves i64 or arrives corrupt
- *(storage)* stop compaction losing merged writes
- *(storage)* open when the clock restarts behind the floor
- *(timeseries)* commit catalog buckets at the engine's clock

### Performance

- *(txn)* decide a live endpoint without reading its record
- *(storage)* let a counter chain fold before its base is known
- *(txn)* wait for a complete snapshot instead of reading behind one

### Refactored

- *(txn)* install a commit's protections in one place
- *(storage)* drop a saturating add the invariant makes unnecessary

### Testing

- *(txn)* run every race on both transports, and fence with both halves
- *(txn)* the two uses of an expected-revision write, and its rule
- *(integration)* grow a machine with data into a cluster
- *(integration)* reap the server on every shutdown path
- *(embed)* assert the retention contract, not survival
- *(query)* cover the threshold vector predicate beyond the happy path
- *(raft)* log shutdown steps in the partition test
- *(raft)* a node without a quorum still stops
- *(txn)* a reader never sees part of a batch
- *(txn)* a transfer and a new edge into its scope exclude each other
- *(storage)* measure what declining to fold costs a document
- *(storage)* resolve a merge chain on every read path
- *(storage)* state the composition contract as executable facts
- *(storage)* time travel over a merge chain keeps its steps
- *(storage)* a counter fold is the sum an independent model makes
- *(storage)* a document fold means the same however it is split
- *(storage)* wait for replaced tables to be unlinked

## v0.5.8 - 2026-09-05

### coordinode-raft 0.5.8

#### Testing

- *(cluster)* stop handing two nodes the same port

### coordinode-server 0.5.8

#### Testing

- *(cluster)* stop handing two nodes the same port

### coordinode-test-fixtures 0.5.8

#### Testing

- *(cluster)* stop handing two nodes the same port

---

## v0.5.7 - 2026-09-01

### coordinode-embed 0.5.7

#### Added

- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds

#### Fixed

- *(vector)* give the index ownership of its background build

### coordinode-integration 0.5.7

#### Added

- *(session)* tell a client what its connection can do, and let it configure one

### coordinode-modality 0.5.7

#### Added

- *(vector)* drain writes into an index while it builds

### coordinode-query 0.5.7

#### Added

- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds

#### Fixed

- *(vector)* give the index ownership of its background build

### coordinode-raft 0.5.7

#### Added

- *(session)* tell a client what its connection can do, and let it configure one
- *(server)* carry a write to the leader instead of refusing it

#### Fixed

- *(raft)* bind gRPC listener eagerly and free the port on shutdown

#### Testing

- *(raft)* wait for the cluster instead of guessing how long it takes
- *(raft)* stop the consensus suite from testing election timing

### coordinode-replicate 0.5.7

#### Added

- *(session)* tell a client what its connection can do, and let it configure one

### coordinode-server 0.5.7

#### Added

- *(session)* tell a client what its connection can do, and let it configure one
- *(server)* carry a write to the leader instead of refusing it
- *(server)* tell a client its write went to the wrong node

### coordinode-session 0.5.7

#### Added

- *(session)* tell a client what its connection can do, and let it configure one

### coordinode-storage 0.5.7

#### Added

- *(server)* tell a client its write went to the wrong node
- *(vector)* drain writes into an index while it builds

#### Fixed

- *(vector)* give the index ownership of its background build

### coordinode-vector 0.5.7

#### Added

- *(vector)* drain writes into an index while it builds

---

## v0.5.6 - 2026-09-01

### coordinode-core 0.5.6

#### Performance

- *(stats)* incremental node/label counters replace the statistics scan

### coordinode-embed 0.5.6

#### Added

- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(storage)* range-scoped WAL-replay-repair for scopable salvage losses
- *(storage)* structural self-repair of partition trees at engine open
- *(txn+server)* write-set conflicts by default; machine-readable error reasons

#### Fixed

- *(storage)* oplog trim guarded by durability and checkpoint floors
- *(query)* fail arithmetic that has no answer instead of guessing

#### Performance

- *(stats)* incremental node/label counters replace the statistics scan

#### Testing

- *(storage)* failure-path coverage for open-time structural repair

### coordinode-modality 0.5.6

#### Performance

- *(txn)* coalesce counter deltas per key in the transaction buffer
- *(stats)* incremental node/label counters replace the statistics scan

### coordinode-query 0.5.6

#### Added

- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(txn+server)* write-set conflicts by default; machine-readable error reasons

#### Fixed

- *(query+server)* query faults answer INVALID_ARGUMENT; sort keys go flat
- *(query)* report a call to an unknown function
- *(query)* fail arithmetic that has no answer instead of guessing

#### Performance

- *(stats)* incremental node/label counters replace the statistics scan

### coordinode-server 0.5.6

#### Added

- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(txn+server)* write-set conflicts by default; machine-readable error reasons

#### Documentation

- *(server)* say that a wrapper distribution reports this version

#### Fixed

- *(query+server)* query faults answer INVALID_ARGUMENT; sort keys go flat

### coordinode-storage 0.5.6

#### Added

- *(storage+server)* compaction-debt backpressure with stop-only admission
- *(storage)* range-scoped WAL-replay-repair for scopable salvage losses
- *(storage)* structural self-repair of partition trees at engine open
- *(txn+server)* write-set conflicts by default; machine-readable error reasons

#### Fixed

- *(storage)* oplog trim guarded by durability and checkpoint floors
- *(storage)* handle weak tombstones in changed-keys scan

#### Performance

- *(txn)* coalesce counter deltas per key in the transaction buffer
- *(stats)* incremental node/label counters replace the statistics scan
- *(storage)* columnar table readback through the tree-level projected scan
- *(storage)* bench the transactional read wrapper, with numbers

#### Testing

- *(storage)* power-loss recovery through the crash-simulator filesystem
- *(storage)* failure-path coverage for open-time structural repair

### coordinode-vector 0.5.6

#### Testing

- *(vector)* wait for waiters to queue instead of sleeping

---

## v0.5.5 - 2026-08-31

### coordinode-embed 0.5.5

#### Testing

- *(capacity)* wait for the reclaim to reach the filesystem

### coordinode-query 0.5.5

#### Fixed

- *(query)* persist SET on a relationship bound by MERGE
- *(query)* stop a path element borrowing the previous one's properties

---

## v0.5.4 - 2026-08-30

### coordinode-embed 0.5.4

#### Fixed

- *(query)* keep a computed grouping key through the projection

### coordinode-query 0.5.4

#### Fixed

- *(query)* search every relationship type in an untyped shortestPath
- *(query)* give path elements their properties in comprehensions
- *(query)* keep a computed grouping key through the projection
- *(query)* write relationship properties on SET r += and SET r =

---

## v0.5.3 - 2026-08-30

### coordinode-client 0.5.3

#### Fixed

- *(server)* give paths and multi-vectors their own wire type

### coordinode-server 0.5.3

#### Fixed

- *(server)* give paths and multi-vectors their own wire type

---

## v0.5.2 - 2026-08-30

### coordinode-auth 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-bench 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-client 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-cluster 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-core 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-embed 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-modality 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-query 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-raft 0.5.2

#### Added

- *(wire)* let the TLS crypto provider be chosen at startup

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout
- *(raft)* stop the volatile-write drain panicking off-runtime

#### Testing

- *(raft)* wait for the leader instead of sleeping past the election

### coordinode-replicate 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-s3 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-search 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-server 0.5.2

#### Added

- *(server)* expose the server version to a wrapping distribution
- *(wire)* let the TLS crypto provider be chosen at startup
- *(server)* let a downstream distribution carry its own config keys

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-session 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-storage 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout
- *(storage)* recover from a segment left behind by an interrupted write

### coordinode-swarm 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-test-fixtures 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-timeseries 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-vector 0.5.2

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

### coordinode-wire 0.5.2

#### Added

- *(wire)* let the TLS crypto provider be chosen at startup

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## v0.5.1 - 2026-08-29

### coordinode-auth 0.5.1

#### Added

- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

### coordinode-bench 0.5.1

#### Added

- *(bench)* HNSW M sweep (16, 24, 32) + UI filter
- *(bench)* R700+R704 - coordinode-bench harness + ann-benchmarks SIFT1M adapter (Stage 1)

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### coordinode-client 0.5.1

#### Added

- *(server)* gRPC RPCs for interactive transactions
- *(client)* expose read preference for cypher reads
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(client)* causal session API - CausalToken, execute_causal_write/read (G089)
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(consistency)* implement R142 causal consistency sessions
- *(client)* add coordinode-client crate with source location tracking

#### Fixed

- *(client)* generate proto bindings at build time, drop stale proto_gen
- *(ci)* resolve release-plz cargo package failures for coordinode-client
- *(client)* add replication proto module and new ExecuteCypherRequest fields
- *(client)* use publish.workspace = true (consistent with other crates)
- *(client)* add tokio-test dev-dep; remove stale execute_cypher_annotated reference

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

#### Testing

- *(client,server)* cover params+source gRPC branch and invalid endpoint

### coordinode-cluster 0.5.1

#### Added

- *(cluster)* chunk-assignment table for shard routing
- *(cluster)* crash-recovery replay for LocalStateMachine
- *(cluster)* CE LocalStateMachine state-machine backend
- *(cluster)* node state-machine backend trait + operation types
- *(cluster)* add VectorShardRouter trait + single-partition default
- *(cluster)* migration plan explain string
- *(cluster)* plumbed online-during-rebuild policy in planner
- *(cluster)* online-during-rebuild policy enum
- *(cluster)* local migration planner picks lowest-cost target
- *(cluster)* migration cost model with hnsw rebuild line
- *(cluster)* migration plan and cost types
- *(cluster)* Layer 6 ClusterTopology + ShardRouting traits + CE impls

#### Documentation

- *(cluster)* document online-during-rebuild policy
- *(cluster)* document the migration planner

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

#### Testing

- *(cluster)* online-during-rebuild policy threading
- *(cluster)* planner picks remote endpoint on full source
- *(cluster)* doctests + edge cases + ADR-028 helpers + benches + proptest

### coordinode-core 0.5.1

#### Added

- *(query)* primary-key identity and row inserts for relational tables
- *(core)* table label schema - primary key and storage layout
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(core)* coalesce delete runs at the proposal producer
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(core)* unify edge-property value on one canonical sorted-array codec
- *(query)* add Path value type and nodes/relationships/length
- *(core)* add MultiVector value variant
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive
- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(core)* implement HybridLogicalClock for CE timestamps (R143)
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix

#### Fixed

- *(storage)* gate every write path + typed propagation to gRPC client
- *(query)* TTL scope=Subtree now deletes target_field, not anchor

#### Performance

- *(codec)* switch UidEncoder/Decoder to StreamVByte Coder1234
- *(query)* reuse adjacency key buffer in graph traversal hot path

#### Refactored

- *(core)* move delete coalescing to core, operate on mutations
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(core,query)* R165 last raw encoder - Mutation::delete_edge_props typed constructor

#### Testing

- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### coordinode-embed 0.5.1

#### Added

- *(storage)* journal STORAGE COLUMNAR writes to the retained oplog
- *(query)* SQL UPDATE and DELETE complete the CRUD surface
- *(embed)* execute SQL through the shared dialect-agnostic path
- *(query)* SQL frontend lowering SELECT and INSERT to the neutral IR
- *(query)* columnar table row writes and scan-back
- *(query)* primary-key identity and row inserts for relational tables
- *(query)* DROP TABLE for the relational TABLE modality
- *(query)* CREATE TABLE DDL for the relational TABLE modality
- *(query)* add QueryFrontend trait and route execution through it
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* keyset-resumable server-side cursor
- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(storage)* retained oplog journal + single-node repair for embedded
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* support FOREACH update loop
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(embed)* thread an extension-op registry through Database
- *(query)* extension-op seam for engine extensions
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(embed)* bound interactive transaction buffered writes
- *(server)* gRPC RPCs for interactive transactions
- *(embed)* interactive multi-statement transactions
- *(vector)* serving health + HLC freshness watermark for indexes
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(core)* unify edge-property value on one canonical sorted-array codec
- *(backup)* validate binary dump compatibility on restore
- *(restore)* selective restore via --only-labels filter
- *(restore)* transparent decompression and Hetionet hetnet-JSON import
- *(backup)* raft-snapshot backup and restore via the CLI
- *(query)* add Path value type and nodes/relationships/length
- *(backup)* restore Neo4j APOC json and cypher dumps
- *(backup)* implement cypher restore + align edge-prop wire format
- *(embed)* wire the vector oplog worker into Database
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(planner)* maxsim_score top-k as a dedicated operator
- *(core)* add MultiVector value variant
- *(vector-index)* recover stale build state on engine reopen
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* cascade also fires at Full + metric/concurrency tests
- *(storage)* background capacity scanner + hard-limit-strategy edges
- *(storage)* per-endpoint capacity tracking + hard-limit enforcement
- *(storage)* page-checksum wire-through + ECC policy config surface
- *(storage)* per-LSM-level endpoint routing + cascade eviction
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
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(server)* wire DrainBuffer with RaftProposalPipeline in cluster mode (G063)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(temporal)* R172c/R172d temporal-node mutation surface + NOT predicate test
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests

#### Fixed

- *(cluster)* refresh follower interner on entry apply
- *(embed)* replicate field interner through the pipeline
- *(embed)* route cypher writes through the injected pipeline
- *(test)* rewrite rabitq-2bit wiring test on dense clustered data
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(storage)* capacity scanner counts every endpoint file, not only SSTs
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(embed)* add missing target_field to ComputedSpec::Ttl in integration tests

#### Performance

- *(query)* dedup variable-length traversal target emission
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(embed)* plan cache - skip parse + analyze + build_logical_plan on repeats
- *(executor)* cache schema label per node per statement (R-API6)

#### Refactored

- *(query)* route remaining plan-build and tracking paths through the frontend
- *(query)* remove the cypher expression evaluator
- *(query)* neutralize DDL clause descriptors
- *(query)* neutralize the entire LogicalOp expression surface
- *(query)* predicate and inline-filter expressions use the neutral IR
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(embed)* read backup edge props via get_props_snapshot
- *(core)* hoist try_extract_vector to a single canonical helper
- *(search)* thread Transaction through the SSE token index
- thread storage transaction through stores
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(embed)* execute_cypher_impl is now &self; add shared entry point
- *(embed)* per-call QuerySession replaces self.* save/restore dance
- *(embed)* wrap FieldInterner in Arc<RwLock> on the Database side
- *(tests)* embed + storage migration to in-memory fixtures (Database::open_in_memory)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture
- *(embed)* sweep raw encoder usage to LocalNodeStore
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)

#### Testing

- *(query)* error-path and reopen-recovery coverage for CREATE/DROP TABLE
- *(session)* cover keyset cursor params, transport, and doc fields
- *(embed)* corrupt all post-checkpoint tables at several offsets
- *(embed)* target the SST tables dir for repair corruption
- *(embed)* scope repair corruption victim to the Node partition
- *(embed)* corrupt only post-checkpoint data in repair tests
- *(embed)* cover auto-on-open repair through Database::open
- *(embed)* gate integration suite against raw data-plane encoders
- *(embed)* load edge-type schema via store in reopen test
- *(embed)* probe trigger state via store in drop test
- *(embed)* pin multi-vector property round-trip with maxsim
- *(backup)* full data-equality roundtrip for binary dump/restore
- *(capacity)* trigger fail-fast on CapacityExhausted, no retry loop
- *(storage)* compaction-driven capacity recovery - writes resume automatically
- *(storage)* regression tests for ungated write paths + propagation
- *(storage)* per-LSM-level routing - WAL replay + primary-evict edges
- *(storage)* per-LSM-level routing edge cases
- *(temporal)* edge cases - doc_pull/add_to_set, Merge/Replace, varlen, multi-label, multi-segment ATTACH
- *(storage)* cover R172b audit gaps - valid_to type-mismatch + pre-epoch valid_from
- *(triggers)* BEFORE COMMIT CREATE - multi-label, $after Map, multi-trigger
- WITH passthrough composability + disabled-trigger persistence + empty-body reject
- *(merge-nodes)* STRICT happy-path + mixed self-loop and peers
- *(merge-nodes)* cover no-transfer drop, temporal edges, multi-type, composability
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(embed)* full integration coverage for CREATE/DROP VECTOR INDEX (R-API3)
- *(embed)* complete R-API3 integration test suite for CREATE/DROP VECTOR INDEX
- *(schema)* add reopen test - unique constraint enforced after load_all
- *(embed)* add integration test for TTL Subtree+target_field (G068)

#### Revert

- move per-label vector shard routing out of CE

### coordinode-integration 0.5.1

#### Added

- *(session)* ORDERED transactions with nonce reorder and commit-drain timeout
- *(session)* abort an interactive transaction on its first failed statement
- *(session)* real interactive transactions over the session stream
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* multiplexed bidi session protocol with server-side cursors
- *(embed)* bound interactive transaction buffered writes
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(client)* causal session API - CausalToken, execute_causal_write/read (G089)

#### Fixed

- *(session)* run blocking cursor work off the async worker pool
- *(tests)* add at_timestamp field to ReadConcern callsites in workspace integration crate
- *(integration)* isolate test harness processes from nextest group tracking
- *(executor)* RETURN must not expose SET value when write was not applied
- *(integration)* allow expect_used in cluster test (clippy gate)
- *(integration)* add description, proto_gen fallback, and build.rs fix

#### Testing

- *(session)* cover keyset cursor params, transport, and doc fields
- *(cluster)* integration test for leader self-decommission
- *(integration)* bug5 SIGKILL restart + wait_for_leader harness helper
- *(integration)* R150 server startup and NodeInfoLayer response headers
- *(integration)* add G088 gRPC integration tests + wire write_concern
- *(integration)* add ClusterService gRPC integration tests for R091c
- *(integration)* add FLEXIBLE-mode MATCH visibility regression test after restart
- *(integration)* add G082 regression test - SET on vector property

### coordinode-modality 0.5.1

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

### coordinode-query 0.5.1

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

### coordinode-raft 0.5.1

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability
- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* update raft build.rs proto path and deny.toml format

#### Performance

- *(raft)* O(delta) incremental snapshot via changed-keys scan

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)

#### Testing

- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### coordinode-replicate 0.5.1

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(replicate)* rebuild a partition from checkpoint plus oplog replay
- *(server)* repair corrupt partitions from peers on scrub detection
- *(replicate)* repair a partition from healthy peers via swarm pull
- *(replicate)* gRPC piece source for the swarm pull
- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(replicate)* add segment drain client for peer push
- *(server)* register segment-transfer service in cluster mode
- *(replicate)* self-describing segment blob and dispatching installer
- *(replicate)* storage-backed segment export and install
- *(replicate)* source-side frame gather for segment transfer
- *(replicate)* segment-transfer gRPC receive handler
- *(replicate)* wire SegmentTransferService gRPC codegen
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)

#### Fixed

- *(storage)* clear corrupt partition physically before repair reinstall
- *(replicate)* physically replace corrupt tables on repair

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)

### coordinode-s3 0.5.1

#### Added

- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* R156 + R157 - multi-endpoint storage placement
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### coordinode-search 0.5.1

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

### coordinode-session 0.5.1

#### Added

- *(session)* ORDERED transactions with nonce reorder and commit-drain timeout
- *(session)* abort an interactive transaction on its first failed statement
- *(session)* real interactive transactions over the session stream
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* multiplexed bidi session protocol with server-side cursors

#### Fixed

- *(session)* run blocking cursor work off the async worker pool

#### Testing

- *(session)* cover ordered first-failure abort; document nonce contract

### coordinode-storage 0.5.1

#### Added

- *(storage)* journal STORAGE COLUMNAR writes to the retained oplog
- *(query)* columnar table row writes and scan-back
- *(storage)* wire the columnar table registry into the engine
- *(storage)* per-table columnar tree registry
- *(storage)* native columnar block seam for STORAGE COLUMNAR tables
- *(storage)* keyset-resumable paged prefix scan
- *(storage)* retained oplog journal + single-node repair for embedded
- *(replicate)* self-describing segment blob and dispatching installer
- *(storage)* placement-segment descriptor and per-partition map
- *(storage)* descending range and prefix scans
- *(storage)* batched multi_get for known-key sets
- *(storage)* coalesce delete runs on the durable commit path
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(storage)* OplogOp::RemoveRange wire type + CDC mapping
- *(storage)* run-length coalesce delete sets into point + range deletes
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(embed)* bound interactive transaction buffered writes
- *(embed)* interactive multi-statement transactions
- *(storage)* park and resume transaction state across statements
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* GC watermark driver from live snapshot pins
- *(storage)* hard-link checkpoint of the whole database
- *(embed)* wire the vector oplog worker into Database
- *(storage)* oplog tailer reads the active segment [skip bench]
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(storage)* cascade also fires at Full + metric/concurrency tests
- *(storage)* background capacity scanner + hard-limit-strategy edges
- *(storage)* per-endpoint capacity tracking + hard-limit enforcement
- *(storage)* page-checksum wire-through + ECC policy config surface
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(temporal)* R172c Phase 3b - nested PropertyPath / doc_* fns on temporal
- *(storage)* time-based memtable flush trigger to bound oplog retention
- *(storage)* implement standalone WAL for crash durability
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(storage)* add MemFs in-memory test backend support
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(storage)* columnar table registry uses the engine filesystem backend
- *(storage)* clear corrupt partition physically before repair reinstall
- *(storage)* scrub collects block corruption instead of aborting
- *(backup)* flush memtables before creating a checkpoint
- *(raft)* advance follower oracle during entry apply
- *(storage)* defer capacity-scanner first tick by interval to close warm-load race
- *(storage)* capacity scanner counts every endpoint file, not only SSTs
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart

#### Performance

- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(raft)* O(delta) incremental snapshot via changed-keys scan
- *(storage)* fold adjacency operands in force_compaction, time-travel safe
- *(storage)* collapse adjacency merge operands into single values
- *(modality/spatial)* Z-curve subrange decomposition (G101)
- *(storage)* batch Extra-targeting deltas in DocumentMerge
- *(storage)* parallel memtable writes within write batch (R091)

#### Refactored

- *(core)* move delete coalescing to core, operate on mutations
- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- *(query)* read TTL reaper state through typed stores
- *(storage)* apply proposal mutations through the engine
- *(query)* type the parallel OCC read-set accumulator
- thread storage transaction through stores
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(tests)* embed + storage migration to in-memory fixtures (Database::open_in_memory)
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)
- *(storage/coordinator)* trim doctests to internal-crate scope
- *(storage)* extract Layer 3 Coordinator sub-module (R164)

#### Testing

- *(storage)* pin oplog segment filename contract
- *(backup)* assert checkpoint dirs by real partition name
- *(storage)* regression test for capacity-scanner warm-load race
- *(storage,modality)* G101 audit close - range_scan API + CRS dispatch + stronger exclusion
- *(modality,storage)* reduce proptest cases for faster regression runs
- *(query)* RYOW + legacy-mode OCC invariants, scrub task IDs
- *(storage,query)* edge cases + dyn dispatch for G104/G105
- *(storage)* final R164 coverage round + rustdoc cleanup
- *(storage/coordinator)* edge cases + doctests + concurrency
- *(storage)* page-ECC policy - builder + serde back-compat + Volatile edge

### coordinode-swarm 0.5.1

#### Added

- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(swarm)* multi-source rarest-first segment download driver
- *(replicate)* segment-transfer gRPC receive handler
- *(swarm)* source-selection scoring for swarm transfer
- *(swarm)* single-source segment transfer driver
- *(swarm)* streaming piece decode + zstd transfer encoding
- *(swarm)* rarest-first piece scheduling state
- *(swarm)* segment piece model for swarm transfer

#### Fixed

- *(swarm)* record per-piece transfer encoding in segment manifest

#### Refactored

- extract unit tests into sibling files (swarm)
- extract unit tests into sibling test files

### coordinode-test-fixtures 0.5.1

#### Added

- *(test-fixtures)* new crate - engine_for_logic / engine_for_disk / engine_for_memory dual-FS test fixture

#### Performance

- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture

#### Testing

- *(test-fixtures)* audit closure - edge cases + doctest + CI matrix verification

### coordinode-timeseries 0.5.1

#### Added

- *(timeseries)* ε-policy - opt-in WITH BITEMPORAL via split write entry points (β: Cypher paused)
- *(timeseries)* close G103 #3 Gap #4 - PersistentMonotonicHlcClock with engine-backed restart monotonicity
- *(modality,timeseries)* G103 sub-system #3 - bitemporal __ingestion_ts__ axis
- *(modality,timeseries)* G103 sub-system #4 - overflow compactor primitives
- *(timeseries)* G103 slice C - Tier 3 overflow routing + background compactor
- *(timeseries)* G103 slice B - Tier 2 recently-closed LRU + reopen path
- *(timeseries)* new crate coordinode-timeseries (G103 slice A - BucketCatalog + Tier 1 buffer)

#### Refactored

- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- extract unit tests into sibling test files
- *(modality)* thread Transaction through spatial, blob, time-series stores

#### Testing

- *(timeseries)* G103 #3 audit closure - backfill on compact, edge case tests, restart-monotonicity gap documented

### coordinode-vector 0.5.1

#### Added

- *(vector)* opt-in cache-locality reorder on bulk build
- *(vector)* apply BFS reorder permutation across HNSW stores
- *(vector)* BFS visit-order permutation for HNSW cache-locality reorder
- *(vector)* add the centroid shard router (closure replication + adaptive fan-out)
- *(vector)* serving health + HLC freshness watermark for indexes
- *(vector)* distance-kernel call counter behind a feature
- *(vector)* brute-force cluster assignment for bulk_build
- *(vector)* seed leader sample in bulk_build
- *(vector)* bulk_build skeleton with insert_batch fallback
- *(vector)* maxsim scoring kernel for late-interaction
- *(vector)* add SearchMode::Exact for recall=1.0 brute-force kNN
- *(vector)* add f32-only contiguous layer-0 block
- *(vector)* add reusable SearchScratch buffers + pool
- *(vector)* mirror RaBitQ code and scalars to InlineLayer0
- *(vector)* InlineLayer0 reserves RaBitQ scalars + bit-aware code
- *(vector)* mirror layer-0 neighbours to InlineLayer0 on every write
- *(vector)* mirror f32 vector and label to InlineLayer0 on insert
- *(vector)* InlineLayer0 store for HNSW layer-0 contiguous payload
- *(vector)* RaBitQ EndOfSearch oversampling knob
- *(vector)* RerankMode knob (Inline | EndOfSearch | None) for RaBitQ
- *(vector)* R863 RobustPrune α-pruning neighbour selector
- *(vector)* K-cluster IVF via K-means Lloyd, default K=16 for RaBitQ
- *(vector)* K=1 IVF centering for RaBitQ cosine reconstruction
- *(vector)* RaBitQ paper Equation 20 asymmetric kernel (4-bit query)
- *(vector)* RaBitQ supports any dim via internal padding to next mult of 64
- *(vector)* wire Extended-RaBitQ 2/3/4-bit through HnswIndex
- *(vector)* Extended-RaBitQ 2/3/4-bit codec primitive
- *(vector)* LsmVectorTier - production binding of VectorTierStorage
- *(vector)* VectorTierStorage trait + write hooks in HnswIndex (ADR-033)
- *(vector)* set_rabitq_params for segment reload + serde round-trip tests
- *(vector)* wire RaBitQ codec into HNSW search hot path
- *(vector)* RaBitQ codec foundation + popcount distance kernel
- *(vector)* AtomicU64-packed entry-point + CAS-loop promotion
- *(vector)* C3 day 4 - prune-pass restores recall, insert_batch wired to parallel apply
- *(vector)* C3 day 3 - apply_insert_plans_parallel (opt-in, lossy)
- *(vector)* C3 day 2 - &self write helpers + cas_add_neighbour_to
- *(vector)* C3 day 1 - cas_append + replace primitives
- *(vector)* C2 day 3 - insert_batch vs serial criterion bench
- *(vector)* C2 day 2 - insert_batch with rayon parallel planning
- *(vector)* C2 day 1 - split insert into compute_insert_plan + apply
- *(vector)* C1 day 7 - parallel-search QPS bench
- *(vector)* C1 day 6 - HnswConfig::max_elements drives pre-allocation
- *(vector)* C1 day 5 - atomic mirror is the sole storage
- *(vector)* C1 day 4 - granular dual-write helpers for atomic mirror
- *(vector)* C1 day 3b - search read path now lock-free
- *(vector)* C1 day 3a - auto-sync atomic mirror after every insert/update
- *(vector)* C1 day 2 - atomic-mirror field + manual sync helper
- *(vector)* IndexHealthState + HnswBuildScheduler (rebalance prereqs)
- *(vector)* C1 day 1 - AtomicNeighbourList<N> scaffold for lock-free HNSW
- *(bench)* R700+R704 - coordinode-bench harness + ann-benchmarks SIFT1M adapter (Stage 1)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(vector)* bulk_build path and follow-up boundary
- *(vector)* C3 day 6 - record measured 14.6× speedup in bench doc

#### Fixed

- *(vector)* silence unused_unsafe in distance kernel bench
- *(vector)* require results full before terminating HNSW search
- *(vector)* reconstruct ‖x‖ from IVF code header for cosine rerank
- *(vector)* track f32 distance in HNSW results-heap, RaBitQ in frontier
- *(vector)* RaBitQ per-vector correction scaling (chroma-style)
- *(vector)* build HNSW on exact f32, only use RaBitQ at search time
- *(vector)* apply-phase backfill keeps closer candidates over incumbents
- *(vector)* HNSW search beam must be at least k for any caller
- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(vector)* preserve back-edges when neighbour list is at M_MAX0 cap
- *(vector)* dedupe duplicate ids within insert_batch + proptest stress
- *(vector)* update HNSW graph position when node vector is overwritten (G082)

#### Performance

- *(vector)* batch vector-tier reads through engine multi_get
- *(vector)* prune HNSW back-edges with the diversity heuristic
- *(vector)* size the layer-0 block to the effective neighbour degree
- *(vector)* co-locate neighbours and f32 in one contiguous block, drop SoA neighbour list
- *(vector)* free f32 from contiguous blocks on offload, drop redundant SoA store
- *(vector)* default RobustPrune alpha to 1.15 for cosine builds
- *(vector)* walk inline layer-0 neighbour rows in place during search
- *(vector)* stop eager RaBitQ code indexing on unquantized visits
- *(vector)* cache inverse node norms, multiply instead of divide in cosine
- *(vector)* prefetch next frontier candidate's neighbour ids
- *(vector)* skip per-node RaBitQ lookup in prefetch when codec inactive
- *(vector)* prefetch the full vector span, not one cache line
- *(vector)* bind SIMD kernel pointer once on x86_64
- *(vector)* skip exact re-distance when no quantizer is active
- *(vector)* both-norms fast path for insert pruning distances
- *(vector)* pre-normalise cosine vectors at insert to drop divide
- *(vector)* cache per-node L2 norm to skip per-visit norm pass
- *(vector)* skip RaBitQ+SQ8 chain when neither active
- *(vector)* prefetch top candidate vector after push
- *(metrics)* mark distance kernel implementations inline
- *(vector)* thread-local VisitedPool storage
- *(vector)* wire data_level0 into search prefetch + f32 read
- *(vector)* prefer SoA over inline for f32 vector reads
- *(vector)* read RaBitQ code from InlineLayer0 in cosine search
- *(vector)* read f32 vector from InlineLayer0 in compute_exact_distance
- *(vector)* read layer-0 neighbours from InlineLayer0 in search
- *(vector)* hoist nodes.len() out of search inner loop
- *(vector)* unchecked visited.check_and_mark on search hot path
- *(vector)* SIMD-ify FHT butterfly via AVX2 / NEON with runtime detect
- *(vector)* inline RaBitQQuery bit-planes via SmallVec
- *(vector)* skip prefetch_node_vector entirely on cosine + RaBitQ
- *(vector)* flat rabitq_code_ptr cache eliminates SoA load on prefetch
- *(vector)* split layer-0 neighbours flat + skip f32 prefetch on RaBitQ
- *(vector)* inline RaBitQ code u64 words via SmallVec (D ≤ 256 = no heap)
- *(vector)* prefetch next neighbour's visited counter byte (hnswlib pattern)
- *(vector)* replace results-heap push+pop with peek_mut+swap
- *(vector)* prefetch RaBitQ code in addition to f32 vector
- *(vector)* fused 4-plane AND+popcount kernel for RaBitQ asymmetric path
- *(vector)* cache node norm in cosine rerank to drop per-call norm pass
- *(vector)* replace Gram-Schmidt rotation with FHT-Kac (O(D²)→O(D log D))
- *(vector)* flat contiguous vector store for HNSW distance hot path
- *(vector)* prefetch full vector range (8 cache lines @ d=128)
- *(vector)* pack Candidate/FarCandidate to 8 bytes (u32 idx)
- *(vector)* hoist alloc + cache farthest in HNSW search inner loop
- *(vector)* inline distance dispatch chain end-to-end
- *(vector)* store internal indices in HNSW neighbour lists
- *(vector)* revert x86_64 AVX2 L2/dot/L1 to single-acc FMA shape
- *(vector)* match hnswlib AVX2/512 kernel shape (single-acc, mul+add)
- *(vector)* multi-accumulator SIMD distance kernels + runtime AVX-512
- *(vector)* bit-pack RaBitQExtCode to paper-quoted sizes
- *(vector)* criterion harness for RaBitQ popcount kernel
- *(vector)* SQ8 dequantize into reusable scratch + SIMD
- *(vector)* cache query L2 norm per HNSW search (cosine path)
- *(vector)* C3 day 5b - parallel prune-pass via rayon
- *(vector)* C3 day 5a - dedupe backfill before prune-pass

#### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(vector)* SoA split of HnswNode payload arrays
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum

#### Testing

- *(vector)* stabilize the reordered bulk-build self-recall check
- *(hnsw)* assert batch recall vs ground truth, not serial topology
- *(vector)* bulk_build vs insert_batch criterion arm
- *(vector)* RaBitQ cosine dim=100 reproducer narrows bug to scale
- *(vector)* isolate RaBitQ recall bug + cap rayon to 4 threads in CI
- *(vector)* end-to-end RaBitQ + LSM tier wiring
- *(vector)* regression tests for HNSW recall when ef_search < k
- *(vector)* wire loom interleaving suite for AtomicNeighbourList
- *(vector)* stress AtomicNeighbourList cas_append vs concurrent snapshot
- *(vector)* add proptest stress for multi-batch + concurrent search

#### Revert

- move per-label vector shard routing out of CE
- *(vector)* undo "flat contiguous vector store" - bench regressed
- *(vector)* undo "prefetch full vector range" - bench regressed

### coordinode-wire 0.5.1

#### Added

- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider

#### Fixed

- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path

#### Refactored

- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too

---

## v0.5.0 - 2026-06-27

### coordinode-auth 0.5.0

#### Added

- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

### coordinode-bench 0.5.0

#### Added

- *(bench)* HNSW M sweep (16, 24, 32) + UI filter
- *(bench)* R700+R704 - coordinode-bench harness + ann-benchmarks SIFT1M adapter (Stage 1)

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### coordinode-client 0.5.0

#### Added

- *(server)* gRPC RPCs for interactive transactions
- *(client)* expose read preference for cypher reads
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(client)* causal session API - CausalToken, execute_causal_write/read (G089)
- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(consistency)* implement R142 causal consistency sessions
- *(client)* add coordinode-client crate with source location tracking

#### Fixed

- *(client)* generate proto bindings at build time, drop stale proto_gen
- *(ci)* resolve release-plz cargo package failures for coordinode-client
- *(client)* add replication proto module and new ExecuteCypherRequest fields
- *(client)* use publish.workspace = true (consistent with other crates)
- *(client)* add tokio-test dev-dep; remove stale execute_cypher_annotated reference

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

#### Testing

- *(client,server)* cover params+source gRPC branch and invalid endpoint

### coordinode-cluster 0.5.0

#### Added

- *(cluster)* chunk-assignment table for shard routing
- *(cluster)* crash-recovery replay for LocalStateMachine
- *(cluster)* CE LocalStateMachine state-machine backend
- *(cluster)* node state-machine backend trait + operation types
- *(cluster)* add VectorShardRouter trait + single-partition default
- *(cluster)* migration plan explain string
- *(cluster)* plumbed online-during-rebuild policy in planner
- *(cluster)* online-during-rebuild policy enum
- *(cluster)* local migration planner picks lowest-cost target
- *(cluster)* migration cost model with hnsw rebuild line
- *(cluster)* migration plan and cost types
- *(cluster)* Layer 6 ClusterTopology + ShardRouting traits + CE impls

#### Documentation

- *(cluster)* document online-during-rebuild policy
- *(cluster)* document the migration planner

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

#### Testing

- *(cluster)* online-during-rebuild policy threading
- *(cluster)* planner picks remote endpoint on full source
- *(cluster)* doctests + edge cases + ADR-028 helpers + benches + proptest

### coordinode-core 0.5.0

#### Added

- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(core)* coalesce delete runs at the proposal producer
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(edge)* discriminator-aware edge property keys and EdgeStore API
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(core)* unify edge-property value on one canonical sorted-array codec
- *(query)* add Path value type and nodes/relationships/length
- *(core)* add MultiVector value variant
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(modality)* introduce coordinode-modality crate with Schema/Blob/Index stores
- *(storage)* per-version node key + __ingestion_ts__ for TEMPORAL labels
- *(cypher)* CREATE NODE TYPE DDL with TEMPORAL flag (bitemporal nodes scaffold)
- *(triggers)* storage layout + DDL executors + probe helper (R190 part 2)
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive
- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(core)* implement HybridLogicalClock for CE timestamps (R143)
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix

#### Fixed

- *(storage)* gate every write path + typed propagation to gRPC client
- *(query)* TTL scope=Subtree now deletes target_field, not anchor

#### Performance

- *(codec)* switch UidEncoder/Decoder to StreamVByte Coder1234
- *(query)* reuse adjacency key buffer in graph traversal hot path

#### Refactored

- *(core)* move delete coalescing to core, operate on mutations
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(core,query)* R165 last raw encoder - Mutation::delete_edge_props typed constructor

#### Testing

- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### coordinode-embed 0.5.0

#### Added

- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(query)* REDIRECT EDGES on temporal edge types
- *(query)* CLONE NODE on temporal labels with AS OF
- *(storage)* retained oplog journal + single-node repair for embedded
- *(query)* REDIRECT EDGES native procedure
- *(query)* CLONE NODE native procedure
- *(query)* support FOREACH update loop
- *(modality)* typed direct edge-prop write, close restore encoder residuals
- *(embed)* thread an extension-op registry through Database
- *(query)* extension-op seam for engine extensions
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(embed)* bound interactive transaction buffered writes
- *(server)* gRPC RPCs for interactive transactions
- *(embed)* interactive multi-statement transactions
- *(vector)* serving health + HLC freshness watermark for indexes
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(core)* unify edge-property value on one canonical sorted-array codec
- *(backup)* validate binary dump compatibility on restore
- *(restore)* selective restore via --only-labels filter
- *(restore)* transparent decompression and Hetionet hetnet-JSON import
- *(backup)* raft-snapshot backup and restore via the CLI
- *(query)* add Path value type and nodes/relationships/length
- *(backup)* restore Neo4j APOC json and cypher dumps
- *(backup)* implement cypher restore + align edge-prop wire format
- *(embed)* wire the vector oplog worker into Database
- *(embed)* vector index worker tails the oplog
- *(cluster)* replicate vector index DDL to followers
- *(query)* plan HnswScan for pure vector top-k
- *(planner)* maxsim_score top-k as a dedicated operator
- *(core)* add MultiVector value variant
- *(vector-index)* recover stale build state on engine reopen
- *(vector-index)* online-during-build policy on reads
- *(vector-index)* background backfill on CREATE VECTOR INDEX
- *(executor)* add Arc engine handle to ExecutionContext
- *(cypher)* CREATE VECTOR INDEX OPTIONS {quantization}
- *(storage)* cascade also fires at Full + metric/concurrency tests
- *(storage)* background capacity scanner + hard-limit-strategy edges
- *(storage)* per-endpoint capacity tracking + hard-limit enforcement
- *(storage)* page-checksum wire-through + ECC policy config surface
- *(storage)* per-LSM-level endpoint routing + cascade eviction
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
- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL
- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer
- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement
- *(query)* implement standalone MERGE relationship (G074)
- *(query)* HNSW-accelerated vector top-K via planner optimization
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(server)* wire DrainBuffer with RaftProposalPipeline in cluster mode (G063)
- *(query)* COMPUTED VECTOR_DECAY planner pattern detection (R084)
- *(query)* SSE encrypted search via Cypher DDL + encrypted_match() (G017)
- *(query)* adaptive parallel traversal via rayon (G010) + varlen edge props fix (G066)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(temporal)* R172c/R172d temporal-node mutation surface + NOT predicate test
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests

#### Fixed

- *(cluster)* refresh follower interner on entry apply
- *(embed)* replicate field interner through the pipeline
- *(embed)* route cypher writes through the injected pipeline
- *(test)* rewrite rabitq-2bit wiring test on dense clustered data
- *(vector)* wire LsmVectorTier without re-entering interner lock
- *(storage)* capacity scanner counts every endpoint file, not only SSTs
- *(storage)* R172b safe-reject for UPSERT ON CREATE + pattern predicates
- *(storage)* R172b safe-reject for temporal labels in REMOVE / MERGE / ATTACH / DETACH
- *(triggers)* MERGE NODES fires source DELETE + target UPDATE + cascade
- *(triggers)* REMOVE / UPSERT ON CREATE / DETACH DOCUMENT firing
- *(triggers)* fire DELETE triggers from ATTACH DOCUMENT cascade path
- *(triggers)* tighten edge UPDATE firing + cover temporal/MERGE/docs
- *(executor)* propagate variable-bound property columns through WITH projection
- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit
- *(query)* text_match() hard-fails on missing FT-index
- *(executor)* RETURN must not expose SET value when write was not applied
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE
- *(embed)* add missing target_field to ComputedSpec::Ttl in integration tests

#### Performance

- *(query)* dedup variable-length traversal target emission
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(embed)* plan cache - skip parse + analyze + build_logical_plan on repeats
- *(executor)* cache schema label per node per statement (R-API6)

#### Refactored

- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(embed)* read backup edge props via get_props_snapshot
- *(core)* hoist try_extract_vector to a single canonical helper
- *(search)* thread Transaction through the SSE token index
- thread storage transaction through stores
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(embed)* execute_cypher_impl is now &self; add shared entry point
- *(embed)* per-call QuerySession replaces self.* save/restore dance
- *(embed)* wrap FieldInterner in Arc<RwLock> on the Database side
- *(tests)* embed + storage migration to in-memory fixtures (Database::open_in_memory)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture
- *(embed)* sweep raw encoder usage to LocalNodeStore
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)

#### Testing

- *(embed)* corrupt all post-checkpoint tables at several offsets
- *(embed)* target the SST tables dir for repair corruption
- *(embed)* scope repair corruption victim to the Node partition
- *(embed)* corrupt only post-checkpoint data in repair tests
- *(embed)* cover auto-on-open repair through Database::open
- *(embed)* gate integration suite against raw data-plane encoders
- *(embed)* load edge-type schema via store in reopen test
- *(embed)* probe trigger state via store in drop test
- *(embed)* pin multi-vector property round-trip with maxsim
- *(backup)* full data-equality roundtrip for binary dump/restore
- *(capacity)* trigger fail-fast on CapacityExhausted, no retry loop
- *(storage)* compaction-driven capacity recovery - writes resume automatically
- *(storage)* regression tests for ungated write paths + propagation
- *(storage)* per-LSM-level routing - WAL replay + primary-evict edges
- *(storage)* per-LSM-level routing edge cases
- *(temporal)* edge cases - doc_pull/add_to_set, Merge/Replace, varlen, multi-label, multi-segment ATTACH
- *(storage)* cover R172b audit gaps - valid_to type-mismatch + pre-epoch valid_from
- *(triggers)* BEFORE COMMIT CREATE - multi-label, $after Map, multi-trigger
- WITH passthrough composability + disabled-trigger persistence + empty-body reject
- *(merge-nodes)* STRICT happy-path + mixed self-loop and peers
- *(merge-nodes)* cover no-transfer drop, temporal edges, multi-type, composability
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage
- *(embed)* full integration coverage for CREATE/DROP VECTOR INDEX (R-API3)
- *(embed)* complete R-API3 integration test suite for CREATE/DROP VECTOR INDEX
- *(schema)* add reopen test - unique constraint enforced after load_all
- *(embed)* add integration test for TTL Subtree+target_field (G068)

#### Revert

- move per-label vector shard routing out of CE

### coordinode-integration 0.5.0

#### Added

- *(embed)* bound interactive transaction buffered writes
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator
- *(client)* causal session API - CausalToken, execute_causal_write/read (G089)

#### Fixed

- *(tests)* add at_timestamp field to ReadConcern callsites in workspace integration crate
- *(integration)* isolate test harness processes from nextest group tracking
- *(executor)* RETURN must not expose SET value when write was not applied
- *(integration)* allow expect_used in cluster test (clippy gate)
- *(integration)* add description, proto_gen fallback, and build.rs fix

#### Testing

- *(cluster)* integration test for leader self-decommission
- *(integration)* bug5 SIGKILL restart + wait_for_leader harness helper
- *(integration)* R150 server startup and NodeInfoLayer response headers
- *(integration)* add G088 gRPC integration tests + wire write_concern
- *(integration)* add ClusterService gRPC integration tests for R091c
- *(integration)* add FLEXIBLE-mode MATCH visibility regression test after restart
- *(integration)* add G082 regression test - SET on vector property

### coordinode-modality 0.5.0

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

### coordinode-query 0.5.0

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

### coordinode-raft 0.5.0

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(server)* fall back to WAL-replay repair when no replica serves
- *(raft)* expose committed oplog entries since an index
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(raft)* compress RaftService wire traffic with the zstd codec
- *(raft)* add zstd transport codec for inter-node gRPC
- *(raft)* runtime voter and learner role transitions
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(raft)* wire MaxAssignedWatermark into apply_proposal path
- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer
- *(cluster)* node decommission protocol + unified Raft write path
- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability
- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix
- *(raft)* chunked gRPC snapshot transfer to prevent OOM (G046)
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add retry with exponential backoff to batch drain loop (G047b)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(raft)* set default wire zstd level to 1 and measure the wire
- *(raft)* gate snapshot trigger on log progress
- *(raft)* advance follower oracle during entry apply
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart
- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote
- *(server)* resolve proto submodule and clippy::panic in tests
- *(raft)* reduce chunk size to 2MB, add multi-chunk integration test
- *(ci)* update raft build.rs proto path and deny.toml format

#### Performance

- *(raft)* O(delta) incremental snapshot via changed-keys scan

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)

#### Testing

- *(raft)* widen cluster-test election timeout under CI load
- *(raft)* add linearizability checker and clock-skew nemesis
- *(raft)* read_oplog_since returns post-checkpoint ops only
- *(raft)* inter-node mutual-TLS cluster replication
- *(raft)* snapshot trigger must skip idle intervals
- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite
- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### coordinode-replicate 0.5.0

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(replicate)* rebuild a partition from checkpoint plus oplog replay
- *(server)* repair corrupt partitions from peers on scrub detection
- *(replicate)* repair a partition from healthy peers via swarm pull
- *(replicate)* gRPC piece source for the swarm pull
- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(replicate)* add segment drain client for peer push
- *(server)* register segment-transfer service in cluster mode
- *(replicate)* self-describing segment blob and dispatching installer
- *(replicate)* storage-backed segment export and install
- *(replicate)* source-side frame gather for segment transfer
- *(replicate)* segment-transfer gRPC receive handler
- *(replicate)* wire SegmentTransferService gRPC codegen
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)

#### Fixed

- *(storage)* clear corrupt partition physically before repair reinstall
- *(replicate)* physically replace corrupt tables on repair

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)

### coordinode-s3 0.5.0

#### Added

- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* R156 + R157 - multi-endpoint storage placement
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### coordinode-search 0.5.0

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

### coordinode-server 0.5.0

#### Added

- *(triggers)* [**breaking**] execute AFTER COMMIT triggers via durable event journal
- *(server)* make the CDC consumer TTL configurable
- *(server)* register CDC streams as oplog consumers for retention
- *(server)* fall back to WAL-replay repair when no replica serves
- *(server)* periodic local checkpoints
- *(server)* repair corrupt partitions from peers on scrub detection
- *(server)* run a periodic per-node background integrity scrub
- *(server)* wire verify --deep to the block-checksum scrub
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(server)* serve gRPC over TLS and mTLS
- *(server)* make inter-node wire compression level configurable
- *(server)* register segment-transfer service in cluster mode
- *(storage)* OplogOp::RemoveRange wire type + CDC mapping
- *(modality)* add per-label shard strategy to the vector index config
- *(query)* expose ef_search and rerank_candidates as vector index options
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(server)* unified config surface with YAML file and CLI overrides
- *(server)* gRPC RPCs for interactive transactions
- *(vector)* serving health + HLC freshness watermark for indexes
- *(server)* expose consumer-retention registry tuning via serve config
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(server)* add offline compact subcommand
- *(server)* operator config for fd, network, and storage limits
- *(backup)* validate binary dump compatibility on restore
- *(restore)* selective restore via --only-labels filter
- *(restore)* transparent decompression and Hetionet hetnet-JSON import
- *(backup)* incremental raft-snapshot via --since seqno
- *(backup)* raft-snapshot backup and restore via the CLI
- *(query)* add Path value type and nodes/relationships/length
- *(backup)* restore Neo4j APOC json and cypher dumps
- *(storage)* hard-link checkpoint of the whole database
- *(backup)* implement cypher restore + align edge-prop wire format
- *(embed)* wire the vector oplog worker into Database
- *(cluster)* replicate vector index DDL to followers
- *(core)* add MultiVector value variant
- *(server)* wire CreateNodesBatch handler via UNWIND $rows AS r CREATE …
- *(storage)* R156 + R157 - multi-endpoint storage placement

#### Fixed

- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path
- *(cluster)* refresh follower interner on entry apply
- *(query/server)* preserve CapacityExhausted type through Cypher pipeline → gRPC
- *(server)* migrate remaining gRPC services to capacity-aware error mapping
- *(storage)* gate every write path + typed propagation to gRPC client

#### Performance

- *(server)* route read-only handlers through .read() + execute_cypher_shared

#### Refactored

- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum
- *(server)* swap std::sync::Mutex<Database> for parking_lot::RwLock<Database>
- *(embed)* wrap FieldInterner in Arc<RwLock> on the Database side

#### Testing

- *(server)* follower must answer vector search like leader

#### Revert

- move per-label vector shard routing out of CE

### coordinode-storage 0.5.0

#### Added

- *(storage)* retained oplog journal + single-node repair for embedded
- *(replicate)* self-describing segment blob and dispatching installer
- *(storage)* placement-segment descriptor and per-partition map
- *(storage)* descending range and prefix scans
- *(storage)* batched multi_get for known-key sets
- *(storage)* coalesce delete runs on the durable commit path
- *(storage)* MVCC range-delete apply path + partition cache invalidation
- *(storage)* OplogOp::RemoveRange wire type + CDC mapping
- *(storage)* run-length coalesce delete sets into point + range deletes
- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* multi-endpoint topology config
- *(embed)* bound interactive transaction buffered writes
- *(embed)* interactive multi-statement transactions
- *(storage)* park and resume transaction state across statements
- *(replicate)* replication-orchestration crate (replicated writes + retention registry)
- *(storage)* GC watermark driver from live snapshot pins
- *(storage)* hard-link checkpoint of the whole database
- *(embed)* wire the vector oplog worker into Database
- *(storage)* oplog tailer reads the active segment [skip bench]
- *(storage)* VectorF32 + VectorRerank partitions (ADR-033 revised)
- *(storage,query)* OccScope typed contains helpers + audit-test migration
- *(storage)* cascade also fires at Full + metric/concurrency tests
- *(storage)* background capacity scanner + hard-limit-strategy edges
- *(storage)* per-endpoint capacity tracking + hard-limit enforcement
- *(storage)* page-checksum wire-through + ECC policy config surface
- *(storage)* per-LSM-level endpoint routing + cascade eviction
- *(storage)* R156 + R157 - multi-endpoint storage placement
- *(temporal)* R172c Phase 3b - nested PropertyPath / doc_* fns on temporal
- *(storage)* time-based memtable flush trigger to bound oplog retention
- *(storage)* implement standalone WAL for crash durability
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(storage)* add MemFs in-memory test backend support
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Fixed

- *(storage)* clear corrupt partition physically before repair reinstall
- *(storage)* scrub collects block corruption instead of aborting
- *(backup)* flush memtables before creating a checkpoint
- *(raft)* advance follower oracle during entry apply
- *(storage)* defer capacity-scanner first tick by interval to close warm-load race
- *(storage)* capacity scanner counts every endpoint file, not only SSTs
- *(storage)* gate every write path + typed propagation to gRPC client
- *(storage)* gate oplog purge on cross-partition flush watermark
- *(raft)* recover last_log_id from oplog on unclean shutdown restart

#### Performance

- *(spatial)* Z-curve skip-scan via seekable range iterator
- *(raft)* O(delta) incremental snapshot via changed-keys scan
- *(storage)* fold adjacency operands in force_compaction, time-travel safe
- *(storage)* collapse adjacency merge operands into single values
- *(modality/spatial)* Z-curve subrange decomposition (G101)
- *(storage)* batch Extra-targeting deltas in DocumentMerge
- *(storage)* parallel memtable writes within write batch (R091)

#### Refactored

- *(core)* move delete coalescing to core, operate on mutations
- extract multi-module test files (planner, runner, engine core/merge)
- extract unit tests into sibling files (query, storage, vector, search)
- *(query)* read TTL reaper state through typed stores
- *(storage)* apply proposal mutations through the engine
- *(query)* type the parallel OCC read-set accumulator
- thread storage transaction through stores
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(tests)* embed + storage migration to in-memory fixtures (Database::open_in_memory)
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)
- *(storage/coordinator)* extract MultiModalCoordinator trait (G105)
- *(storage/coordinator)* trim doctests to internal-crate scope
- *(storage)* extract Layer 3 Coordinator sub-module (R164)

#### Testing

- *(storage)* pin oplog segment filename contract
- *(backup)* assert checkpoint dirs by real partition name
- *(storage)* regression test for capacity-scanner warm-load race
- *(storage,modality)* G101 audit close - range_scan API + CRS dispatch + stronger exclusion
- *(modality,storage)* reduce proptest cases for faster regression runs
- *(query)* RYOW + legacy-mode OCC invariants, scrub task IDs
- *(storage,query)* edge cases + dyn dispatch for G104/G105
- *(storage)* final R164 coverage round + rustdoc cleanup
- *(storage/coordinator)* edge cases + doctests + concurrency
- *(storage)* page-ECC policy - builder + serde back-compat + Volatile edge

### coordinode-swarm 0.5.0

#### Added

- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(swarm)* multi-source rarest-first segment download driver
- *(replicate)* segment-transfer gRPC receive handler
- *(swarm)* source-selection scoring for swarm transfer
- *(swarm)* single-source segment transfer driver
- *(swarm)* streaming piece decode + zstd transfer encoding
- *(swarm)* rarest-first piece scheduling state
- *(swarm)* segment piece model for swarm transfer

#### Fixed

- *(swarm)* record per-piece transfer encoding in segment manifest

#### Refactored

- extract unit tests into sibling files (swarm)
- extract unit tests into sibling test files

### coordinode-test-fixtures 0.5.0

#### Added

- *(test-fixtures)* new crate - engine_for_logic / engine_for_disk / engine_for_memory dual-FS test fixture

#### Performance

- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture

#### Testing

- *(test-fixtures)* audit closure - edge cases + doctest + CI matrix verification

### coordinode-timeseries 0.5.0

#### Added

- *(timeseries)* ε-policy - opt-in WITH BITEMPORAL via split write entry points (β: Cypher paused)
- *(timeseries)* close G103 #3 Gap #4 - PersistentMonotonicHlcClock with engine-backed restart monotonicity
- *(modality,timeseries)* G103 sub-system #3 - bitemporal __ingestion_ts__ axis
- *(modality,timeseries)* G103 sub-system #4 - overflow compactor primitives
- *(timeseries)* G103 slice C - Tier 3 overflow routing + background compactor
- *(timeseries)* G103 slice B - Tier 2 recently-closed LRU + reopen path
- *(timeseries)* new crate coordinode-timeseries (G103 slice A - BucketCatalog + Tier 1 buffer)

#### Refactored

- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)
- extract unit tests into sibling test files
- *(modality)* thread Transaction through spatial, blob, time-series stores

#### Testing

- *(timeseries)* G103 #3 audit closure - backfill on compact, edge case tests, restart-monotonicity gap documented

### coordinode-vector 0.5.0

#### Added

- *(vector)* opt-in cache-locality reorder on bulk build
- *(vector)* apply BFS reorder permutation across HNSW stores
- *(vector)* BFS visit-order permutation for HNSW cache-locality reorder
- *(vector)* add the centroid shard router (closure replication + adaptive fan-out)
- *(vector)* serving health + HLC freshness watermark for indexes
- *(vector)* distance-kernel call counter behind a feature
- *(vector)* brute-force cluster assignment for bulk_build
- *(vector)* seed leader sample in bulk_build
- *(vector)* bulk_build skeleton with insert_batch fallback
- *(vector)* maxsim scoring kernel for late-interaction
- *(vector)* add SearchMode::Exact for recall=1.0 brute-force kNN
- *(vector)* add f32-only contiguous layer-0 block
- *(vector)* add reusable SearchScratch buffers + pool
- *(vector)* mirror RaBitQ code and scalars to InlineLayer0
- *(vector)* InlineLayer0 reserves RaBitQ scalars + bit-aware code
- *(vector)* mirror layer-0 neighbours to InlineLayer0 on every write
- *(vector)* mirror f32 vector and label to InlineLayer0 on insert
- *(vector)* InlineLayer0 store for HNSW layer-0 contiguous payload
- *(vector)* RaBitQ EndOfSearch oversampling knob
- *(vector)* RerankMode knob (Inline | EndOfSearch | None) for RaBitQ
- *(vector)* R863 RobustPrune α-pruning neighbour selector
- *(vector)* K-cluster IVF via K-means Lloyd, default K=16 for RaBitQ
- *(vector)* K=1 IVF centering for RaBitQ cosine reconstruction
- *(vector)* RaBitQ paper Equation 20 asymmetric kernel (4-bit query)
- *(vector)* RaBitQ supports any dim via internal padding to next mult of 64
- *(vector)* wire Extended-RaBitQ 2/3/4-bit through HnswIndex
- *(vector)* Extended-RaBitQ 2/3/4-bit codec primitive
- *(vector)* LsmVectorTier - production binding of VectorTierStorage
- *(vector)* VectorTierStorage trait + write hooks in HnswIndex (ADR-033)
- *(vector)* set_rabitq_params for segment reload + serde round-trip tests
- *(vector)* wire RaBitQ codec into HNSW search hot path
- *(vector)* RaBitQ codec foundation + popcount distance kernel
- *(vector)* AtomicU64-packed entry-point + CAS-loop promotion
- *(vector)* C3 day 4 - prune-pass restores recall, insert_batch wired to parallel apply
- *(vector)* C3 day 3 - apply_insert_plans_parallel (opt-in, lossy)
- *(vector)* C3 day 2 - &self write helpers + cas_add_neighbour_to
- *(vector)* C3 day 1 - cas_append + replace primitives
- *(vector)* C2 day 3 - insert_batch vs serial criterion bench
- *(vector)* C2 day 2 - insert_batch with rayon parallel planning
- *(vector)* C2 day 1 - split insert into compute_insert_plan + apply
- *(vector)* C1 day 7 - parallel-search QPS bench
- *(vector)* C1 day 6 - HnswConfig::max_elements drives pre-allocation
- *(vector)* C1 day 5 - atomic mirror is the sole storage
- *(vector)* C1 day 4 - granular dual-write helpers for atomic mirror
- *(vector)* C1 day 3b - search read path now lock-free
- *(vector)* C1 day 3a - auto-sync atomic mirror after every insert/update
- *(vector)* C1 day 2 - atomic-mirror field + manual sync helper
- *(vector)* IndexHealthState + HnswBuildScheduler (rebalance prereqs)
- *(vector)* C1 day 1 - AtomicNeighbourList<N> scaffold for lock-free HNSW
- *(bench)* R700+R704 - coordinode-bench harness + ann-benchmarks SIFT1M adapter (Stage 1)
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Documentation

- *(vector)* bulk_build path and follow-up boundary
- *(vector)* C3 day 6 - record measured 14.6× speedup in bench doc

#### Fixed

- *(vector)* silence unused_unsafe in distance kernel bench
- *(vector)* require results full before terminating HNSW search
- *(vector)* reconstruct ‖x‖ from IVF code header for cosine rerank
- *(vector)* track f32 distance in HNSW results-heap, RaBitQ in frontier
- *(vector)* RaBitQ per-vector correction scaling (chroma-style)
- *(vector)* build HNSW on exact f32, only use RaBitQ at search time
- *(vector)* apply-phase backfill keeps closer candidates over incumbents
- *(vector)* HNSW search beam must be at least k for any caller
- *(modality,vector)* pass &StorageEngine in doctests + add LockFreeNeighbours::is_empty
- *(vector)* preserve back-edges when neighbour list is at M_MAX0 cap
- *(vector)* dedupe duplicate ids within insert_batch + proptest stress
- *(vector)* update HNSW graph position when node vector is overwritten (G082)

#### Performance

- *(vector)* prune HNSW back-edges with the diversity heuristic
- *(vector)* size the layer-0 block to the effective neighbour degree
- *(vector)* co-locate neighbours and f32 in one contiguous block, drop SoA neighbour list
- *(vector)* free f32 from contiguous blocks on offload, drop redundant SoA store
- *(vector)* default RobustPrune alpha to 1.15 for cosine builds
- *(vector)* walk inline layer-0 neighbour rows in place during search
- *(vector)* stop eager RaBitQ code indexing on unquantized visits
- *(vector)* cache inverse node norms, multiply instead of divide in cosine
- *(vector)* prefetch next frontier candidate's neighbour ids
- *(vector)* skip per-node RaBitQ lookup in prefetch when codec inactive
- *(vector)* prefetch the full vector span, not one cache line
- *(vector)* bind SIMD kernel pointer once on x86_64
- *(vector)* skip exact re-distance when no quantizer is active
- *(vector)* both-norms fast path for insert pruning distances
- *(vector)* pre-normalise cosine vectors at insert to drop divide
- *(vector)* cache per-node L2 norm to skip per-visit norm pass
- *(vector)* skip RaBitQ+SQ8 chain when neither active
- *(vector)* prefetch top candidate vector after push
- *(metrics)* mark distance kernel implementations inline
- *(vector)* thread-local VisitedPool storage
- *(vector)* wire data_level0 into search prefetch + f32 read
- *(vector)* prefer SoA over inline for f32 vector reads
- *(vector)* read RaBitQ code from InlineLayer0 in cosine search
- *(vector)* read f32 vector from InlineLayer0 in compute_exact_distance
- *(vector)* read layer-0 neighbours from InlineLayer0 in search
- *(vector)* hoist nodes.len() out of search inner loop
- *(vector)* unchecked visited.check_and_mark on search hot path
- *(vector)* SIMD-ify FHT butterfly via AVX2 / NEON with runtime detect
- *(vector)* inline RaBitQQuery bit-planes via SmallVec
- *(vector)* skip prefetch_node_vector entirely on cosine + RaBitQ
- *(vector)* flat rabitq_code_ptr cache eliminates SoA load on prefetch
- *(vector)* split layer-0 neighbours flat + skip f32 prefetch on RaBitQ
- *(vector)* inline RaBitQ code u64 words via SmallVec (D ≤ 256 = no heap)
- *(vector)* prefetch next neighbour's visited counter byte (hnswlib pattern)
- *(vector)* replace results-heap push+pop with peek_mut+swap
- *(vector)* prefetch RaBitQ code in addition to f32 vector
- *(vector)* fused 4-plane AND+popcount kernel for RaBitQ asymmetric path
- *(vector)* cache node norm in cosine rerank to drop per-call norm pass
- *(vector)* replace Gram-Schmidt rotation with FHT-Kac (O(D²)→O(D log D))
- *(vector)* flat contiguous vector store for HNSW distance hot path
- *(vector)* prefetch full vector range (8 cache lines @ d=128)
- *(vector)* pack Candidate/FarCandidate to 8 bytes (u32 idx)
- *(vector)* hoist alloc + cache farthest in HNSW search inner loop
- *(vector)* inline distance dispatch chain end-to-end
- *(vector)* store internal indices in HNSW neighbour lists
- *(vector)* revert x86_64 AVX2 L2/dot/L1 to single-acc FMA shape
- *(vector)* match hnswlib AVX2/512 kernel shape (single-acc, mul+add)
- *(vector)* multi-accumulator SIMD distance kernels + runtime AVX-512
- *(vector)* bit-pack RaBitQExtCode to paper-quoted sizes
- *(vector)* criterion harness for RaBitQ popcount kernel
- *(vector)* SQ8 dequantize into reusable scratch + SIMD
- *(vector)* cache query L2 norm per HNSW search (cosine path)
- *(vector)* C3 day 5b - parallel prune-pass via rayon
- *(vector)* C3 day 5a - dedupe backfill before prune-pass

#### Refactored

- extract unit tests into sibling files (query, storage, vector, search)
- extract unit tests into sibling test files
- *(vector)* SoA split of HnswNode payload arrays
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(vector)* migrate quantization config from bool to QuantizationCodec enum

#### Testing

- *(vector)* stabilize the reordered bulk-build self-recall check
- *(hnsw)* assert batch recall vs ground truth, not serial topology
- *(vector)* bulk_build vs insert_batch criterion arm
- *(vector)* RaBitQ cosine dim=100 reproducer narrows bug to scale
- *(vector)* isolate RaBitQ recall bug + cap rayon to 4 threads in CI
- *(vector)* end-to-end RaBitQ + LSM tier wiring
- *(vector)* regression tests for HNSW recall when ef_search < k
- *(vector)* wire loom interleaving suite for AtomicNeighbourList
- *(vector)* stress AtomicNeighbourList cas_append vs concurrent snapshot
- *(vector)* add proptest stress for multi-batch + concurrent search

#### Revert

- move per-label vector shard routing out of CE
- *(vector)* undo "flat contiguous vector store" - bench regressed
- *(vector)* undo "prefetch full vector range" - bench regressed

### coordinode-wire 0.5.0

#### Added

- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider

#### Fixed

- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path

#### Refactored

- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too

---

## v0.4.3 - 2026-05-17

### coordinode-core 0.4.3

#### Added

- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics

### coordinode-embed 0.4.3

#### Added

- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through

#### Documentation

- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests

#### Fixed

- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit

#### Testing

- *(merge-nodes)* STRICT happy-path + mixed self-loop and peers
- *(merge-nodes)* cover no-transfer drop, temporal edges, multi-type, composability
- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage

### coordinode-query 0.4.3

#### Added

- *(cypher)* native MERGE NODES (a, b) INTO target
- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics

#### Fixed

- *(executor)* Cypher three-valued logic for NULL comparisons + edge-case audit

#### Testing

- *(merge-nodes)* close STRICT extra-map gap + composability/index coverage

### coordinode-server 0.4.3

#### Added

- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through

---

## v0.4.2 - 2026-05-11

### coordinode-raft 0.4.2

#### Fixed

- *(storage)* gate oplog purge on cross-partition flush watermark

### coordinode-storage 0.4.2

#### Added

- *(storage)* time-based memtable flush trigger to bound oplog retention

#### Fixed

- *(storage)* gate oplog purge on cross-partition flush watermark

---

## v0.4.1 - 2026-04-18

### coordinode-core 0.4.1

#### Added

- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive

### coordinode-embed 0.4.1

#### Added

- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext

### coordinode-query 0.4.1

#### Added

- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext

#### Testing

- *(query)* R-SNAP1 exact mode + AS OF target + hint docs

### coordinode-raft 0.4.1

#### Added

- *(raft)* wire MaxAssignedWatermark into apply_proposal path

### coordinode-search 0.4.1

#### Added

- *(search)* FTS MVCC snapshot filter via per-doc commit_ts + segment registry

---

## v0.4.0 - 2026-04-17

### coordinode-embed 0.4.0

#### Fixed

- *(query)* text_match() hard-fails on missing FT-index

### coordinode-query 0.4.0

#### Added

- *(query)* add doc_score Cypher function for document-level aggregate
- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator: `rrf_score([method_exprs…], {vector: …, text: …})`, Reciprocal Rank Fusion. N-method rank fusion with competition ranks, `k=60` (IR standard, non-tunable), per-method direction from HNSW metric config. Supports node vectors, edge vectors (brute-force), and BM25 text methods.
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

### coordinode-server 0.4.0

#### Added

- *(query)* [**breaking**] add rrf_score Cypher function with RankFuse operator

#### Removed (BREAKING)

- *(proto)* `TextService.HybridTextVectorSearch` RPC, `HybridTextVectorSearchRequest` / `HybridTextVectorSearchResponse` / `HybridResult` messages, `POST /v1/query/text/hybrid` HTTP endpoint. Superseded by the general-purpose Cypher function `rrf_score([methods…], {vector, text})` invoked via `CypherService.ExecuteCypher`. The Cypher form supports N methods (not 2), edge vectors, configurable HNSW metrics, and composes with MATCH / WHERE / ORDER BY / LIMIT in a single plan. Callers: replace the RPC with an equivalent Cypher query.

---

## v0.3.20 - 2026-04-17

### coordinode-core 0.3.20

#### Added

- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property

### coordinode-query 0.3.20

#### Added

- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT - promote nested property to graph node + edge

---

## v0.3.19 - 2026-04-17

### coordinode-query 0.3.19

#### Fixed

- *(clippy)* resolve 11 warnings on Rust 1.95

---

## v0.3.18 - 2026-04-16

### coordinode-raft 0.3.18

#### Added

- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer

#### Fixed

- *(raft)* recover last_log_id from oplog on unclean shutdown restart

### coordinode-server 0.3.18

#### Added

- *(server)* R150 - monolithic binary --mode=full, shared :7080, NodeInfoLayer

### coordinode-storage 0.3.18

#### Fixed

- *(raft)* recover last_log_id from oplog on unclean shutdown restart

---

## v0.3.17 - 2026-04-15

### coordinode-core 0.3.17

#### Added

- *(core)* implement HybridLogicalClock for CE timestamps (R143)

### coordinode-embed 0.3.17

#### Fixed

- *(executor)* RETURN must not expose SET value when write was not applied

### coordinode-query 0.3.17

#### Added

- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)

#### Fixed

- *(executor)* RETURN must not expose SET value when write was not applied

#### Testing

- *(query)* verify is_write() classifies all DDL clause variants
- *(query)* add unit tests for Query::is_write() AST predicate

### coordinode-server 0.3.17

#### Added

- *(causal)* enforce writeConcern=MAJORITY in causal write sessions (G088)
- *(consistency)* implement R142 causal consistency sessions

---

## v0.3.16 - 2026-04-15

### coordinode-server 0.3.16

#### Added

- *(server)* gate REST proxy behind rest-proxy feature flag
- *(server)* embed REST proxy in coordinode binary

---

## v0.3.15 - 2026-04-15

### coordinode-core 0.3.15

#### Performance

- *(codec)* switch UidEncoder/Decoder to StreamVByte Coder1234
- *(query)* reuse adjacency key buffer in graph traversal hot path

### coordinode-embed 0.3.15

#### Fixed

- *(query)* support query parameters in percentileCont/percentileDisc

### coordinode-query 0.3.15

#### Fixed

- *(query)* wire parameter substitution into execute() + expand tests
- *(query)* support query parameters in percentileCont/percentileDisc
- *(query)* implement percentileCont/percentileDisc with correct percentile arg

#### Performance

- *(query)* reuse adjacency key buffer in graph traversal hot path

### coordinode-storage 0.3.15

#### Performance

- *(storage)* batch Extra-targeting deltas in DocumentMerge

---

## v0.3.13 - 2026-04-14

### coordinode-embed 0.3.13

#### Fixed

- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE

### coordinode-query 0.3.13

#### Fixed

- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE

---

## v0.3.12 - 2026-04-14

### coordinode-raft 0.3.12

#### Added

- *(cluster)* node decommission protocol + unified Raft write path

#### Testing

- *(raft)* add 3-node pruning decommission test as final R091c entry
- *(cluster)* R091c decommission protocol test suite

### coordinode-server 0.3.12

#### Added

- *(cluster)* node decommission protocol + unified Raft write path

---

## v0.3.11 - 2026-04-14

### coordinode-core 0.3.11

#### Added

- *(storage)* implement standalone WAL for crash durability

### coordinode-embed 0.3.11

#### Added

- *(storage)* implement standalone WAL for crash durability

### coordinode-raft 0.3.11

#### Added

- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability

#### Fixed

- *(cluster)* rollback Learner on change_membership failure in monitor_and_promote

### coordinode-server 0.3.11

#### Added

- *(cluster)* implement cluster join protocol (R091b)
- *(storage)* implement standalone WAL for crash durability

#### Testing

- *(server)* add CLI unit tests for AdminNodeJoin parsing

### coordinode-storage 0.3.11

#### Added

- *(storage)* implement standalone WAL for crash durability

### coordinode-vector 0.3.11

#### Fixed

- *(vector)* update HNSW graph position when node vector is overwritten (G082)

---

## v0.3.10 - 2026-04-14

### coordinode-raft 0.3.10

#### Added

- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix

#### Fixed

- *(server)* resolve proto submodule and clippy::panic in tests

#### Testing

- *(raft)* R141 complete test coverage - follower scenarios + StaleReplica

### coordinode-server 0.3.10

#### Added

- *(raft)* R141 follower reads - ReadFence, SyncPerBatch persist fix

#### Testing

- *(client,server)* cover params+source gRPC branch and invalid endpoint
- *(server)* add gRPC source tracking round-trip test

### coordinode-storage 0.3.10

#### Performance

- *(storage)* parallel memtable writes within write batch (R091)

---

## v0.3.9 - 2026-04-13

### coordinode-embed 0.3.9

#### Performance

- *(executor)* cache schema label per node per statement (R-API6)

### coordinode-query 0.3.9

#### Performance

- *(executor)* cache schema label per node per statement (R-API6)

### coordinode-search 0.3.9

#### Added

- *(text-search)* implement TextService gRPC with fuzzy + language-aware search

#### Testing

- *(search)* direct unit tests for search_with_highlights_fuzzy and search_with_highlights_and_language
- *(text-search)* Ukrainian e2e + multi-property merge coverage

### coordinode-server 0.3.9

#### Added

- *(text)* HybridTextVectorSearch with RRF (Reciprocal Rank Fusion)
- *(text-search)* implement TextService gRPC with fuzzy + language-aware search

#### Fixed

- *(graph)* traverse and get_node return full labels and properties
- *(traverse)* respect direction field in Traverse RPC

#### Performance

- *(executor)* cache schema label per node per statement (R-API6)

#### Testing

- *(e2e)* LangChain gRPC API correctness - all search modalities
- *(text-search)* Ukrainian e2e + multi-property merge coverage
- *(text-search)* verify explicit language search routes to Path C
- *(schema)* add DocFunction cache test + fix clippy in R-API6

---

## v0.3.8 - 2026-04-13

### coordinode-core 0.3.8

#### Added

- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE

### coordinode-embed 0.3.8

#### Added

- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE

### coordinode-query 0.3.8

#### Added

- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)

#### Fixed

- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops

### coordinode-server 0.3.8

#### Added

- *(schema)* complete R-API5 schema modes enforcement
- *(schema)* enforce required fields at CREATE + multi-update tests
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(schema)* implement SchemaMode enforcement in executor (R-API5)
- *(schema)* wire ComputedPropertyDefinition in CreateLabel gRPC API

#### Fixed

- *(executor)* schema enforcement for PropertyPath, DocFunction, map SET ops

#### Testing

- *(schema)* add thoroughness integration tests for R-API5 schema modes
- *(schema)* add validated_mode_set_extra_accepted_mismatch_rejected

---

## v0.3.6 - 2026-04-13

### coordinode-embed 0.3.6

#### Added

- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL

#### Testing

- *(embed)* full integration coverage for CREATE/DROP VECTOR INDEX (R-API3)
- *(embed)* complete R-API3 integration test suite for CREATE/DROP VECTOR INDEX

### coordinode-query 0.3.6

#### Added

- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL

---

## v0.3.5 - 2026-04-13

### coordinode-embed 0.3.5

#### Added

- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer

### coordinode-query 0.3.5

#### Added

- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer

---

## v0.3.4 - 2026-04-12

### coordinode-core 0.3.4

#### Fixed

- *(query)* TTL scope=Subtree now deletes target_field, not anchor

#### Testing

- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some

### coordinode-embed 0.3.4

#### Added

- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement

#### Fixed

- *(embed)* add missing target_field to ComputedSpec::Ttl in integration tests

#### Testing

- *(schema)* add reopen test - unique constraint enforced after load_all
- *(embed)* add integration test for TTL Subtree+target_field (G068)

### coordinode-query 0.3.4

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

### coordinode-server 0.3.4

#### Added

- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement

#### Fixed

- *(vector)* fill labels/properties in VectorResult, respect distance metric
- *(vector)* honour distance metric parameter in VectorService

#### Testing

- *(vector)* strengthen R-FTS2 regression tests

