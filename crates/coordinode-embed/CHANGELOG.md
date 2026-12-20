# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(read)* judge a read by its own namespace's commits

### Performance

- *(admission)* bind a namespace's scope where its name is resolved

### Testing

- *(embed)* set up the bound admitter without tenancy
- *(embed)* set up scoped reads without tenancy

## v0.16.0 - 2026-12-20

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(client)* read for update within a transaction
- *(query)* move a temporal type's history on a layout change
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline
- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once
- *(client)* one causal session per client, ready schema in one call
- *(txn)* a host commit can wait its turn on its keys
- *(pg)* statement_timeout and a timer for each statement
- *(consistency)* wait for a closed bound before an aligned view
- *(query)* a command waits for a slot within its time
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need
- *(schema)* compare documents by content, declare unordered members
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(replication)* forward a read its member is behind for, once
- *(embed)* namespaces, principals and access control behind `tenancy`
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(embed)* an issuer belongs to the principal that enrolled it
- *(embed)* deployment-catalog scope for a principal
- *(embed)* read the grants that bear on a principal
- *(query)* native ACL statements
- *(embed)* admit a principal's statements only while it holds a right
- *(embed)* principal sessions and grant changes, decided at apply
- *(namespace)* per-namespace data-block compression
- *(embed)* reopen a store of several namespaces on its first
- *(server)* back up and restore one namespace
- *(storage)* close the trees of idle namespaces
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bound open namespace sessions from the config file
- *(server)* bind every typed call and pg connection to a namespace
- *(server)* bind every client session to a named namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets
- *(replication)* deliver a dropped label as the end of its scope
- *(storage)* give a cut's continuation its logical events
- *(embed)* keep a projection's effects and progress in one commit
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(embed)* read committed changes as events from a cursor
- *(embed)* time auto-commit attempts in diagnostic builds
- *(server)* time a statement's stages in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(embed)* consumer registrations with retention in the database
- *(embed)* admit a routed command before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(replication)* typed causal bounds and receipts
- *(storage)* use the io_uring backend by default
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold a temporal unique value per instant of valid time
- *(storage)* bind history to the store's deployment before it lands
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(query)* change a node's type with RETYPE NODE
- *(schema)* declare type, implied and auxiliary labels
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(embed)* send an unsent command again within its deadline
- *(routing)* read a routed answer as its rows are asked for
- *(embed)* say where an ingress command ran
- *(embed)* run a host's commands through any member
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(cluster)* route operation calls to the leader between members
- *(cluster)* serve clients through any member
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(server)* serve PublishSchema and AwaitSchema
- *(embed)* publish a schema package as a client operation
- *(schema)* prove label definitions in the background
- *(embed)* publish schema packages in one catalog commit
- *(operation)* configurable admission window
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature
- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* carry index copy proofs through transfers
- *(index)* show this member's index copies
- *(index)* guard each local index copy before it serves
- *(server)* configure the auto-commit re-execution budget
- *(storage)* store index generations under local installations
- *(query)* account procedure calls and node and document rewrites
- *(search)* run text index searches against the statement budget
- *(vector)* run index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* run per-row subqueries under a part of the budget
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(query)* refuse an unproved index read that would leave the budget
- *(query)* add a per-statement memory and time budget
- *(server)* serve index checks and rebuilds over gRPC
- *(cypher)* add REINDEX and index check procedures
- *(index)* check B-tree indexes against their records and repair them
- *(config)* make the index feed capacity a setting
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
- *(cluster)* bring replicated text indexes live on every member
- *(storage)* pause writes when the disk runs low, keep serving reads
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
- *(server)* configure the planner statistics lifetime
- *(query)* a write reports the version it produced
- *(embed)* expected-revision writes on the embedded handle
- *(txn)* write a record only at the version it was read at
- *(txn)* make a read at a named timestamp wait for what it covers
- *(txn)* writers state what their result depends on
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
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
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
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
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(embed)* describe the watermark's debt and the published prefix
- *(embed)* keep the routed test's timeout comment to what is known
- *(readme)* point the commercial licence contact at coordinode.com
- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(readme)* drop the archived Python SDK
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group
- *(cypher)* describe label scans over the label lookup
- point contributors at the organisation CLA
- *(cypher)* describe temporal reads and unique scope in the reference
- *(embed)* resolve the RestoreError links in Database::restore
- *(server)* drop internal ids and document paths
- *(core,embed)* replace leftover document stand-ins in comments
- *(embed)* drop internal ids and document paths
- state the rules in source comments instead of pointing at a local file
- fix broken and private intra-doc links
- *(license)* apache-2.0 for driver and proto
- *(test)* stop the vector-filter test claiming an acceleration it lost
- *(test)* correct what the forced-offload end-to-end test covers
- restructure the README around install, fit and feature status
- state the release that shipped, not the one before it
- *(readme)* bring the front page up to the shipped engine
- *(temporal)* R172c/R172d temporal-node mutation surface + NOT predicate test
- *(triggers)* scrub internal task / ADR references + SHOW filter bug fix
- *(merge-nodes)* close coverage of reference, index, compatibility, README + 3 tests
- *(readme)* note hybrid_score helper in What Works Today
- *(readme)* fix four factual errors
- *(readme)* add MongoDB to comparison table, fix diagram formatting

### Fixed

- *(storage)* stop sealing a small memtable for a sealed backlog
- *(session)* observe waiting places without taking one
- *(embed)* build the follower test helpers only with replication
- *(replication)* bind writes to definitions in force when the follower starts
- *(replication)* take up index definitions applied before the follower subscribed
- *(embed)* keep the vector watermark's debt until a fold proves it
- *(embed)* bring the vector watermark up when a folded commit withdraws
- *(routing)* end a settlement wait with its stream, decide it once
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(session)* end a read at its time while its answer waits
- *(server)* run a cursor's pages under its statement's budget
- *(embed)* tell a racing upload attempt the outcome of its operation
- *(query)* answer member introspection on the member asked
- *(query)* let a linearizable read wait for its view to hold its barrier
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
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(query)* answer a dropped namespace's statements as unknown
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(embed)* classify keyset paging after index selection
- *(embed)* classify keyset paging on the plan that runs
- *(embed)* give a namespace its label lookup before it serves
- *(embed)* a start decides to open where it publishes its transaction
- *(routing)* a routed begin keeps its deadline and cancel to the open
- *(embed)* admit a durable causal read once its bound is synced
- *(embed)* wait for a durable causal bound to sync
- *(storage)* scope label schema claims by namespace
- *(storage)* auto-commit waits for its own holder, in turn
- *(embed)* wait on events, within the statement's own time
- *(storage)* a commit without writes answers with what its view saw
- *(routing)* hand the member's fixed end to its executor
- *(routing)* end a routed statement by one deadline on its member
- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel
- *(schema)* cover an activation above a commit in flight
- *(text)* each namespace keeps its text indexes apart
- *(consistency)* a write's acknowledgement spends its statement time
- *(server)* read a node's version on the read's snapshot, not its receipt
- *(server)* keep a read's own snapshot until its versions are read
- *(embed)* wait out a bound's commit in flight on a member
- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it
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
- *(storage)* take a change read's working memory before allocating it
- *(storage)* bound a change read's memory where it is held
- *(storage)* deliver blob owner changes and refuse unknown components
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
- one-cut admin backup, exclusive bounded restore
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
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
- *(query)* read only views every commit below is applied at
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(storage)* report a write of unknown outcome as such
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
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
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
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(embed)* refuse a routed reply past the bound instead of queueing it
- *(embed)* bound what routed commands hold on the executing member
- *(embed)* send a write to the leader before it runs elsewhere
- *(routing)* end a routed answer with its last frame
- *(routing)* send a routed answer as it is produced
- *(embed)* every member reaps idle transactions
- *(embed)* move a constraint kind's fields into the wire
- *(embed)* carry a constraint kind as typed bounded fields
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
- *(storage)* apply each recovered cache write once
- *(storage)* land a volatile write once, through the log
- *(storage)* keep a node's own records across a rebuild
- *(query)* register a vector index generation once
- *(backup)* restore JSON floats bit for bit
- *(query)* a label scan arms no use guard on the lookup's copy
- *(storage)* refuse a write over a moved index binding as a conflict
- *(embed)* run an auto-commit statement again after a refused commit
- *(query)* refuse a duplicate trigger name as an existing object
- *(server)* carry a session cancel to the leader and charge merges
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
- *(raft)* fence follower cuts with a closed bound
- *(search)* match every word a text prefix starts
- *(query)* search temporal labels at their valid state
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
- *(session)* a Cypher SET changes its own session, not the database
- *(search)* search a transaction's own uncommitted writes
- *(search)* answer unfolded writes exactly instead of waiting
- *(vector)* maintain vector indexes from committed writes
- *(search)* drop debug output from the text worker
- *(search)* maintain text indexes from committed writes
- *(schema)* hold every uniqueness as a constraint owning its index
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(schema)* hold a strict temporal label's schema on every version
- *(storage)* return a transaction's prefix scan in key order
- *(server)* explain the plan ExecuteCypher runs
- *(query)* keep undeclared properties where reads find them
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
- *(core)* draw proposal ids from a fresh range per process
- *(storage)* replay the embedded journal by per-partition coverage
- *(deps)* require the lsm-tree release the code needs
- *(query)* answer a past timestamp only from history
- *(storage)* recover the journal segment a killed process left open
- *(storage)* report damaged planner statistics
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(txn)* validate against the view a transaction read, not its timestamp
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(embed)* rebuild the planner's counters after a restore
- *(query)* create the edge of a path with anonymous nodes
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly
- *(vector)* give the index ownership of its background build
- *(storage)* oplog trim guarded by durability and checkpoint floors
- *(query)* fail arithmetic that has no answer instead of guessing
- *(query)* keep a computed grouping key through the projection
- *(ci)* teach the changelog splitter the current heading layout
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
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(storage)* wake change watchers only on changes
- *(embed)* time each wait of a statement's admission
- *(raft)* wait for commits in flight by withdrawal, not by timeout
- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker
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
- *(index)* project, checksum and bind index check passes
- *(index)* check every generation in one sorted pass
- *(routing)* carry routed commands on one session per member
- *(session)* open a transaction with its first statement
- *(routing)* send a routed answer's ready events as one message
- *(schema)* prove a package's labels in one certification
- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write
- *(storage)* index registered commits by key
- *(embed)* publish nothing for an unchanged schema definition
- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(storage)* keep five minutes of MVCC history by default
- *(storage)* borrow node bytes during decode
- *(index)* read uncovered nodes once per index per commit
- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard
- *(stats)* incremental node/label counters replace the statistics scan
- *(query)* dedup variable-length traversal target emission
- *(query)* HNSW writes from CREATE row-stream are batched per statement
- *(embed)* plan cache — skip parse + analyze + build_logical_plan on repeats
- *(executor)* cache schema label per node per statement (R-API6)

### Refactored

- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement
- *(modality)* pass a temporal version's record and bounds together
- *(storage)* split the deployment from a namespace's engine
- replace chrono with jiff
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result
- *(crypto)* [**breaking**] share RustCrypto provider
- *(schema)* drop the property uniqueness flag and index adoption
- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine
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
- *(query/tests)* R166 migration — 4 query test files on dual-FS fixture
- *(embed)* sweep raw encoder usage to LocalNodeStore
- *(storage,query)* move OCC tracking to Layer 3 Coordinator (G104)

### Testing

- *(embed)* fill a store for compaction with no background compaction
- *(embed)* check a routed slot wait's own deadline by its answer
- *(index)* await the certification's proof, not the statement's return
- *(embed)* time a causal wait's reaction, not the statement around it
- *(server)* a hot key read's rest leaves its worker free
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
- *(modality)* read the change feed's memory where its units are built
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
- *(schema)* cover the refusals of edge identity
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

### Revert

- move per-label vector shard routing out of CE

### Wip

- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.15.0 - 2026-12-17

### Documentation

- *(embed)* describe the watermark's debt and the published prefix

### Fixed

- *(embed)* build the follower test helpers only with replication
- *(replication)* bind writes to definitions in force when the follower starts
- *(replication)* take up index definitions applied before the follower subscribed
- *(embed)* keep the vector watermark's debt until a fold proves it
- *(embed)* bring the vector watermark up when a folded commit withdraws
- *(routing)* end a settlement wait with its stream, decide it once
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(session)* end a read at its time while its answer waits
- *(server)* run a cursor's pages under its statement's budget

### Performance

- *(embed)* time each wait of a statement's admission
- *(raft)* wait for commits in flight by withdrawal, not by timeout
- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker

### Refactored

- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement

### Testing

- *(index)* await the certification's proof, not the statement's return
- *(embed)* time a causal wait's reaction, not the statement around it
- *(server)* a hot key read's rest leaves its worker free
- *(cdc)* hold a projection before a scope change it cannot reconcile
- *(cdc)* route a removal from the unit after its row is collected

## v0.14.0 - 2026-12-13

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(client)* read for update within a transaction
- *(query)* move a temporal type's history on a layout change
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline

### Documentation

- *(embed)* keep the routed test's timeout comment to what is known

### Fixed

- *(embed)* tell a racing upload attempt the outcome of its operation
- *(query)* answer member introspection on the member asked
- *(query)* let a linearizable read wait for its view to hold its barrier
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
- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(query)* answer a dropped namespace's statements as unknown
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(embed)* classify keyset paging after index selection
- *(embed)* classify keyset paging on the plan that runs
- *(embed)* give a namespace its label lookup before it serves

### Performance

- *(embed)* take a warm point template as the keyset answer
- *(query)* classify keyset paging from the borrowed plan
- *(embed)* give a point slot only to one-equality reads
- *(embed)* keep the point-read slot only for point shapes
- *(embed)* reuse the optimized form of a cached point read
- *(query)* pick an index and keep a lookup without copies

### Refactored

- *(modality)* pass a temporal version's record and bounds together

### Testing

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

## v0.13.0 - 2026-12-09

### Added

- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once

### Fixed

- *(embed)* a start decides to open where it publishes its transaction
- *(routing)* a routed begin keeps its deadline and cancel to the open
- *(embed)* admit a durable causal read once its bound is synced
- *(embed)* wait for a durable causal bound to sync
- *(storage)* scope label schema claims by namespace
- *(storage)* auto-commit waits for its own holder, in turn
- *(embed)* wait on events, within the statement's own time
- *(storage)* a commit without writes answers with what its view saw

### Testing

- *(embed)* race backups against a store that syncs on demand
- *(embed)* say how long the drop went on when the backup is refused
- *(embed)* judge a waited read by the commit landing, not its time
- name readiness on the HTTP surface, keep a test accessor to its feature
- *(embed)* fix the start-publish test's deadline to its own clock
- *(embed)* drop the run-time bound from the own-holder resume test
- *(embed)* tell a missed release from a slow commit

## v0.12.0 - 2026-12-07

### Added

- *(client)* one causal session per client, ready schema in one call
- *(txn)* a host commit can wait its turn on its keys
- *(pg)* statement_timeout and a timer for each statement
- *(consistency)* wait for a closed bound before an aligned view
- *(query)* a command waits for a slot within its time
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need

### Fixed

- *(routing)* hand the member's fixed end to its executor
- *(routing)* end a routed statement by one deadline on its member
- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel
- *(schema)* cover an activation above a commit in flight
- *(text)* each namespace keeps its text indexes apart
- *(consistency)* a write's acknowledgement spends its statement time
- *(server)* read a node's version on the read's snapshot, not its receipt
- *(server)* keep a read's own snapshot until its versions are read

### Testing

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

- *(schema)* compare documents by content, declare unordered members
- *(embed)* fixed cut of nodes by label with a joined change cursor
- *(migrate)* give 0.10.1 records the version they can prove
- *(replication)* forward a read its member is behind for, once
- *(embed)* namespaces, principals and access control behind `tenancy`
- *(query)* ACL statements commit with their transaction
- *(query)* repair duplicates in the name of the build's issuer
- *(embed)* an issuer belongs to the principal that enrolled it
- *(embed)* deployment-catalog scope for a principal
- *(embed)* read the grants that bear on a principal
- *(query)* native ACL statements
- *(embed)* admit a principal's statements only while it holds a right
- *(embed)* principal sessions and grant changes, decided at apply
- *(namespace)* per-namespace data-block compression
- *(embed)* reopen a store of several namespaces on its first
- *(server)* back up and restore one namespace
- *(storage)* close the trees of idle namespaces
- *(query)* create, drop and list namespaces from Cypher and SQL
- *(server)* bound open namespace sessions from the config file
- *(server)* bind every typed call and pg connection to a namespace
- *(server)* bind every client session to a named namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(cluster)* a joining member brings no namespace and serves once caught up
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(embed)* wait out a bound's commit in flight on a member
- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it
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

### Performance

- *(cdc)* select each unit once for every reader of an interest
- *(cdc)* decode each log entry once for every change-feed reader

### Refactored

- *(storage)* split the deployment from a namespace's engine

### Testing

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

## v0.10.1 - 2026-11-20

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(storage)* give a cut's continuation its logical events
- *(embed)* keep a projection's effects and progress in one commit
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(embed)* read committed changes as events from a cursor
- *(embed)* time auto-commit attempts in diagnostic builds
- *(server)* time a statement's stages in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(embed)* consumer registrations with retention in the database
- *(embed)* admit a routed command before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(replication)* typed causal bounds and receipts
- *(storage)* use the io_uring backend by default
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold a temporal unique value per instant of valid time
- *(storage)* bind history to the store's deployment before it lands
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(query)* change a node's type with RETYPE NODE
- *(schema)* declare type, implied and auxiliary labels
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(readme)* drop the archived Python SDK
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group

### Fixed

- *(storage)* copy kept labels and label names only within their room
- *(storage)* take a change read's working memory before allocating it
- *(storage)* bound a change read's memory where it is held
- *(storage)* deliver blob owner changes and refuse unknown components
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
- one-cut admin backup, exclusive bounded restore
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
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
- *(query)* read only views every commit below is applied at
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(storage)* report a write of unknown outcome as such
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
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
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
- *(query)* keep rows without a vector in a vector ordering
- *(query)* order by variables the projection drops
- *(storage)* capture the journal tail after a checkpoint's trees
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(replication)* wait for the leader's address, not pauses
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(storage)* refuse a hard limit below the supported minimum

### Performance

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

### Refactored

- replace chrono with jiff
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result

### Testing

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
- *(modality)* read the change feed's memory where its units are built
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

### Bench

- *(embed)* time a STORAGE COLUMNAR batch write and a keyed read

### Wip

- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.10.0 - 2026-11-19

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(storage)* give a cut's continuation its logical events
- *(embed)* keep a projection's effects and progress in one commit
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(embed)* read committed changes as events from a cursor
- *(embed)* time auto-commit attempts in diagnostic builds
- *(server)* time a statement's stages in diagnostic builds
- *(embed)* rebuild a consumer's state through a fixed cut
- *(storage)* reclaim covered journal as flushes land
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(embed)* consumer registrations with retention in the database
- *(embed)* admit a routed command before it takes a thread
- *(server)* one admission for every command a member runs
- *(txn)* bound a transaction's snapshot by its causal bound
- *(replication)* typed causal bounds and receipts
- *(storage)* use the io_uring backend by default
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold a temporal unique value per instant of valid time
- *(storage)* bind history to the store's deployment before it lands
- *(query)* answer AS OF past the retention from temporal history
- *(modality)* read temporal node versions as known at a system time
- *(index)* bound the bytes of implication placement and folding
- *(index)* key unique entries by their owner
- *(vector)* follow a change of what a type implies
- *(query)* refuse a RETYPE NODE that would move a node's shard
- *(search)* configure the text index worker's step and retry
- *(index)* configure the pages of an implication change
- *(index)* keep label counts exact across an implication change
- *(index)* answer a text search with its view's interpretation
- *(schema)* change what a type implies through a schema package
- *(index)* fold what a concluded implication change kept apart
- *(index)* keep a B-tree index's moved carriers apart under ALTER IMPLIES
- *(schema)* give labels a catalog identity records store
- *(query)* change a node's type with RETYPE NODE
- *(schema)* declare type, implied and auxiliary labels
- *(cluster)* replace a member whose vote no copy proves
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime
- *(storage)* judge, repair and drop columnar tables as partitions
- *(embed)* physical backup of the whole database
- *(vector)* exact scores and domain errors end to end
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(embed)* say which registrations hold history
- *(embed)* a cursor's advice holds its first page's plan
- *(readme)* drop the archived Python SDK
- *(cypher)* describe ALTER NODE TYPE SET IMPLIES and test its restart
- *(cluster)* describe a replacement refused by a changed group

### Fixed

- *(storage)* copy kept labels and label names only within their room
- *(storage)* take a change read's working memory before allocating it
- *(storage)* bound a change read's memory where it is held
- *(storage)* deliver blob owner changes and refuse unknown components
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
- one-cut admin backup, exclusive bounded restore
- *(query)* charge evaluator memory before it is held
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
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
- *(query)* read only views every commit below is applied at
- *(raft)* close the commits a lost leader left uncovered
- *(index)* hold index builds and catalog changes to a memory bound
- *(search)* never score what a text search leaves out
- *(storage)* report a write of unknown outcome as such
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
- *(index)* bound the fan-out everywhere and type every index refusal
- *(index)* refuse keys past the store's limit, bound entry fan-out
- *(index)* charge implication placement memory before taking it
- *(storage)* keep the engine and dump format versions
- *(index)* claim a unique value across the parts of a change
- *(index)* fold what a cancelled implication change kept apart
- *(index)* place every changed label and conclude the record read
- *(search)* refuse text reads of an unknown commit, type not-ready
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
- *(query)* keep rows without a vector in a vector ordering
- *(query)* order by variables the projection drops
- *(storage)* capture the journal tail after a checkpoint's trees
- *(query)* subqueries see the outer row; one index search per top-k
- *(query)* keep each edge's orientation in undirected hops
- *(replication)* wait for the leader's address, not pauses
- *(query)* three-valued AND/OR, simple CASE, correlated keys
- *(storage)* refuse a hard limit below the supported minimum

### Performance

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

### Refactored

- replace chrono with jiff
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result

### Testing

- *(embed)* take timing out of the capped-store and table-pressure tests
- *(embed)* report what a current vector read missed
- *(embed)* take the least of three rounds in consumer write cost
- *(embed)* take the least of several decodes as their allocation cost
- *(embed)* compare change reads over the units both saw
- *(embed)* take the least of several label decodes as their cost
- *(embed)* ask again when a lead handover is superseded
- *(embed)* measure consumer write cost from empty memtables
- *(modality)* read the change feed's memory where its units are built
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

### Bench

- *(embed)* time a STORAGE COLUMNAR batch write and a keyed read

### Wip

- reconcile the label lookup through the implication change
- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.9.0 - 2026-10-24

### Fixed

- *(raft)* separate entropy from tls selection
- *(embed)* constrain pure-Rust parser closure

### Refactored

- *(crypto)* [**breaking**] share RustCrypto provider

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(embed)* send an unsent command again within its deadline
- *(routing)* read a routed answer as its rows are asked for
- *(embed)* say where an ingress command ran
- *(embed)* run a host's commands through any member
- *(embed)* one error contract for local and routed calls
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(cluster)* route operation calls to the leader between members
- *(cluster)* serve clients through any member
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(server)* serve PublishSchema and AwaitSchema
- *(embed)* publish a schema package as a client operation
- *(schema)* prove label definitions in the background
- *(embed)* publish schema packages in one catalog commit

### Fixed

- *(query)* [**breaking**] bound SQL without native helpers ([#72](https://github.com/structured-world/coordinode/pull/72))
- *(embed)* stop routed statements when their session drops
- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(embed)* refuse a routed reply past the bound instead of queueing it
- *(embed)* bound what routed commands hold on the executing member
- *(embed)* send a write to the leader before it runs elsewhere
- *(routing)* end a routed answer with its last frame
- *(routing)* send a routed answer as it is produced
- *(embed)* every member reaps idle transactions
- *(embed)* move a constraint kind's fields into the wire
- *(embed)* carry a constraint kind as typed bounded fields
- *(embed)* bound a routed error before encoding it
- *(storage)* tell a group member's store by its bound consensus log
- *(storage)* make the journal's retirement into a group restartable
- *(storage)* refuse a group member's store an own journal
- *(embed)* release the store before a member's shutdown returns
- *(embed)* let the catalog decide an owned index name in packages

### Performance

- *(index)* project, checksum and bind index check passes
- *(index)* check every generation in one sorted pass
- *(routing)* carry routed commands on one session per member
- *(session)* open a transaction with its first statement
- *(routing)* send a routed answer's ready events as one message
- *(schema)* prove a package's labels in one certification

### Testing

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

### Bench

- *(embed)* measure reopening after a death with index copies in use
- *(routing)* report how long a leader change keeps a host from writing
- *(routing)* measure routing under load and across leader changes
- *(routing)* measure an echo over the members' own mutual TLS
- *(routing)* measure the transport floor under a routed call
- *(embed)* measure the bare route and use parameters
- *(embed)* a routed command against the same command at the leader
- *(embed)* measure schema packages against single calls

## v0.7.3 - 2026-10-18

### Added

- *(operation)* configurable admission window
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature

### Fixed

- *(storage)* let a catalog commit wait for a claim in flight
- *(storage)* scrub blob files and tune local journal compaction
- *(query)* answer that an object exists from durable records
- *(storage)* never copy a checkpoint over a file it holds
- *(storage)* apply each recovered cache write once
- *(storage)* land a volatile write once, through the log
- *(storage)* keep a node's own records across a rebuild
- *(query)* register a vector index generation once

### Performance

- *(storage)* flush the device only where recovery needs it
- *(storage)* defer the log sync of volatile writes, not the write
- *(storage)* index registered commits by key
- *(embed)* publish nothing for an unchanged schema definition

### Testing

- *(storage)* wait for capacity to recover after a cascade
- *(embed)* measure how long a store takes to open

## v0.7.2 - 2026-10-15

### Fixed

- *(backup)* restore JSON floats bit for bit

## v0.7.1 - 2026-10-13

### Added

- *(query)* inspect label scans
- *(index)* show the label lookup's copy in db.indexCopies
- *(query)* stop a label scan at the rows a LIMIT keeps
- *(query)* scan a label from the label lookup
- *(index)* maintain and provision the built-in label lookup
- *(index)* carry index copy proofs through transfers
- *(index)* show this member's index copies
- *(index)* guard each local index copy before it serves
- *(server)* configure the auto-commit re-execution budget
- *(storage)* store index generations under local installations
- *(query)* account procedure calls and node and document rewrites
- *(search)* run text index searches against the statement budget
- *(vector)* run index searches against the statement budget
- *(query)* account shortest paths and counter-answered counts
- *(query)* run per-row subqueries under a part of the budget
- *(query)* count relationship MERGE as accounted work
- *(query)* charge detaching deletes and trigger bodies to the budget
- *(query)* charge joins and UNION to the statement budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* charge UNWIND and aggregation to the statement budget
- *(storage)* charge staged writes to the statement budget
- *(query)* refuse an unproved index read that would leave the budget
- *(query)* add a per-statement memory and time budget
- *(server)* serve index checks and rebuilds over gRPC
- *(cypher)* add REINDEX and index check procedures
- *(index)* check B-tree indexes against their records and repair them
- *(config)* make the index feed capacity a setting
- *(query)* count a label's nodes from its counter
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* repair stored duplicates during a unique build
- *(schema)* admit index builds as inspectable operations

### Documentation

- *(cypher)* describe label scans over the label lookup

### Fixed

- *(query)* a label scan arms no use guard on the lookup's copy
- *(storage)* refuse a write over a moved index binding as a conflict
- *(embed)* run an auto-commit statement again after a refused commit
- *(query)* refuse a duplicate trigger name as an existing object
- *(server)* carry a session cancel to the leader and charge merges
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
- *(raft)* fence follower cuts with a closed bound
- *(search)* match every word a text prefix starts
- *(query)* search temporal labels at their valid state
- *(embed)* fence the vector freshness watermark at a cut
- *(embed)* keep a failed index fold out of later releases
- *(storage)* let a catalog change wait for admitted writers
- *(server)* list labels from the counters, under a read lock
- *(query)* stop and join index build executors when a database closes
- *(storage)* wait for every older transaction in an index build
- drop the upgrade path from 0.6 stores
- refuse to open over unreadable index and consensus state
- *(index)* refuse to open over an index catalog record it cannot read

### Performance

- *(query)* find MERGE and UPSERT patterns through the index
- *(query)* charge index lookups to the statement budget
- *(query)* stream node scans within the statement budget
- *(storage)* keep five minutes of MVCC history by default
- *(storage)* borrow node bytes during decode

### Refactored

- *(schema)* drop the property uniqueness flag and index adoption

### Testing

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
- *(schema)* cover the refusals of edge identity
- *(schema)* cover type definitions and repair outcomes
- a scoped uniqueness survives a restore and a repair replicates
- unreadable state refuses the loaders and a replicated member

### Bench

- *(embed)* report text-index resources and recovery

## v0.7.0 - 2026-10-06

### Added

- *(index)* enforce unique values while an index builds
- *(index)* inspectable, tunable and fault-safe index builds
- *(index)* build full-text and vector indexes as member-owned builds
- *(index)* run B-tree index builds as durable engine-owned operations
- *(search)* answer text and vector searches at a named timestamp
- *(cluster)* bring replicated text indexes live on every member
- *(storage)* pause writes when the disk runs low, keep serving reads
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

- *(cypher)* describe temporal reads and unique scope in the reference
- *(embed)* resolve the RestoreError links in Database::restore
- *(server)* drop internal ids and document paths
- *(core,embed)* replace leftover document stand-ins in comments
- *(embed)* drop internal ids and document paths
- state the rules in source comments instead of pointing at a local file

### Fixed

- *(index)* release the build config lock before backfilling
- *(session)* a Cypher SET changes its own session, not the database
- *(search)* search a transaction's own uncommitted writes
- *(search)* answer unfolded writes exactly instead of waiting
- *(vector)* maintain vector indexes from committed writes
- *(search)* drop debug output from the text worker
- *(search)* maintain text indexes from committed writes
- *(schema)* hold every uniqueness as a constraint owning its index
- *(query)* look up one property only in a full single-property index
- *(query)* find the nodes of a write through the index
- *(schema)* refuse the engine's temporal fields on every user input
- *(schema)* hold a strict temporal label's schema on every version
- *(storage)* return a transaction's prefix scan in key order
- *(server)* explain the plan ExecuteCypher runs
- *(query)* keep undeclared properties where reads find them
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
- *(core)* draw proposal ids from a fresh range per process
- *(storage)* replay the embedded journal by per-partition coverage
- *(deps)* require the lsm-tree release the code needs

### Performance

- *(index)* read uncovered nodes once per index per commit
- *(query)* read text_match matches through the text index
- *(query)* read a node pinned by id instead of scanning the shard

### Refactored

- *(index)* name indexes by stable identity and generation
- *(query)* pair the vector registry with its build engine

### Testing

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

## v0.6.0 - 2026-09-23

### Added

- *(server)* configure the planner statistics lifetime
- *(query)* a write reports the version it produced
- *(embed)* expected-revision writes on the embedded handle
- *(txn)* write a record only at the version it was read at
- *(txn)* make a read at a named timestamp wait for what it covers
- *(txn)* writers state what their result depends on
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(txn)* [**breaking**] commit receipt, one seqno per proposal

### Documentation

- fix broken and private intra-doc links
- *(test)* stop the vector-filter test claiming an acceleration it lost
- *(test)* correct what the forced-offload end-to-end test covers

### Fixed

- *(query)* answer a past timestamp only from history
- *(storage)* recover the journal segment a killed process left open
- *(storage)* report damaged planner statistics
- *(txn)* validate from the first write a view may have missed
- *(storage)* never let the watermark pass a snapshot just handed out
- *(txn)* validate against the view a transaction read, not its timestamp
- *(storage)* refuse a counter overflow where the caller can still hear it
- *(embed)* rebuild the planner's counters after a restore
- *(query)* create the edge of a path with anonymous nodes
- *(query)* clone a temporal node at the engine clock, not a wall clock
- *(storage)* [**breaking**] honour the retention boundary, and stop maintenance compaction destroying history
- *(query)* [**breaking**] evaluate threshold vector predicates exactly

### Testing

- *(txn)* run every race on both transports, and fence with both halves
- *(txn)* the two uses of an expected-revision write, and its rule
- *(embed)* assert the retention contract, not survival
- *(query)* cover the threshold vector predicate beyond the happy path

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

---

## 0.5.5 - 2026-08-31

#### Testing

- *(capacity)* wait for the reclaim to reach the filesystem

---

## 0.5.4 - 2026-08-30

#### Fixed

- *(query)* keep a computed grouping key through the projection

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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

---

## 0.4.3 - 2026-05-17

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

---

## 0.4.1 - 2026-04-18

#### Added

- *(query)* snapshot API contract tests + fix modality_count over-promotion
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(query)* expose applied_watermark handle on ExecutionContext

---

## 0.4.0 - 2026-04-17

#### Fixed

- *(query)* text_match() hard-fails on missing FT-index

---

## 0.3.17 - 2026-04-15

#### Fixed

- *(executor)* RETURN must not expose SET value when write was not applied

---

## 0.3.15 - 2026-04-15

#### Fixed

- *(query)* support query parameters in percentileCont/percentileDisc

---

## 0.3.13 - 2026-04-14

#### Fixed

- *(query)* clean up B-tree index entry on REMOVE property
- *(query)* update B-tree index on SET property
- *(query)* clean up B-tree index entries on node DELETE/DETACH DELETE

---

## 0.3.11 - 2026-04-14

#### Added

- *(storage)* implement standalone WAL for crash durability

---

## 0.3.9 - 2026-04-13

#### Performance

- *(executor)* cache schema label per node per statement (R-API6)

---

## 0.3.8 - 2026-04-13

#### Added

- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE

---

## 0.3.6 - 2026-04-13

#### Added

- *(query)* use planner hnsw_index annotation in executor for index-name lookup
- *(query)* CREATE/DROP VECTOR INDEX Cypher DDL

#### Testing

- *(embed)* full integration coverage for CREATE/DROP VECTOR INDEX (R-API3)
- *(embed)* complete R-API3 integration test suite for CREATE/DROP VECTOR INDEX

---

## 0.3.5 - 2026-04-13

#### Added

- *(query)* implement CREATE/DROP INDEX Cypher DDL with IndexScan optimizer

---

## 0.3.4 - 2026-04-12

#### Added

- *(schema)* wire create_label/create_edge_type to persist schemas with unique index enforcement

#### Fixed

- *(embed)* add missing target_field to ComputedSpec::Ttl in integration tests

#### Testing

- *(schema)* add reopen test - unique constraint enforced after load_all
- *(embed)* add integration test for TTL Subtree+target_field (G068)
