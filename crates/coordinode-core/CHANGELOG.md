# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(invariant)* keep writers of one label apart from the generation

### Refactored

- *(invariant)* judge writers' schema reads only past a generation gap

## v0.16.0 - 2026-12-20

### Added

- *(storage)* mark the reads that may block a statement's thread
- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks
- *(core)* let one commit write several history blocks of a node
- *(core)* codec of temporal node history blocks and layouts
- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need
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
- *(replication)* deliver a dropped label as the end of its scope
- *(embed)* keep a projection's effects and progress in one commit
- *(replication)* route change events by implied labels
- *(embed)* read committed changes as events from a cursor
- *(core)* name coalesced delete runs in the effect context
- *(core)* carry the logical effect context in the unit frame
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replication)* typed causal bounds and receipts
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
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background
- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature
- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity
- *(index)* label posting codec and lookup catalog record
- *(storage)* store index generations under local installations
- *(vector)* run index searches against the statement budget
- *(query)* run per-row subqueries under a part of the budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* add a per-statement memory and time budget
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
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(server)* configure the planner statistics lifetime
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* typed invariant claims and their compatibility
- *(txn)* [**breaking**] write concern as two axes, w and journal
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
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- *(core)* implement HybridLogicalClock for CE timestamps (R143)
- *(storage)* implement standalone WAL for crash durability
- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE
- *(computed)* R085 decay interpolation tests and NVMe write buffer for w:cache
- *(raft)* true async wtimeout via propose_with_timeout (G048)
- *(raft)* add WaitForMajorityService for batched proposal coalescing (G047)
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- state design reasons instead of citing other codebases
- drop internal ids from core, modality, site theme and examples
- *(core,embed)* replace leftover document stand-ins in comments
- *(core)* drop internal ids and document paths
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
- *(storage)* a commit without writes answers with what its view saw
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
- *(ci)* teach the changelog splitter the current heading layout
- *(storage)* gate every write path + typed propagation to gRPC client
- *(query)* TTL scope=Subtree now deletes target_field, not anchor
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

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

### Refactored

- *(server)* drop the worker handover after a read's portion
- *(session)* order a transaction's commands without admission
- *(storage)* keep history block bounds internal
- *(core)* restore shared proposal decoder
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result
- *(schema)* drop the property uniqueness flag and index adoption
- *(index)* name indexes by stable identity and generation
- *(cluster)* one chunk table, shards numbered from 1
- *(core)* move delete coalescing to core, operate on mutations
- extract unit tests into sibling test files
- *(core)* hoist try_extract_vector to a single canonical helper
- *(vector)* drop intermediate quantized disk tier (ADR-033 final)
- *(core,query)* R165 last raw encoder — Mutation::delete_edge_props typed constructor

### Testing

- *(schema)* cover the refusals of edge identity
- *(core)* equal starts do not merge independent edge instances
- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some
- *(raft)* add tests for propose_with_timeout and WriteConcernTimeout (G048)

### Wip

- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.15.0 - 2026-12-17

### Added

- *(storage)* mark the reads that may block a statement's thread

### Refactored

- *(server)* drop the worker handover after a read's portion
- *(session)* order a transaction's commands without admission

## v0.14.0 - 2026-12-13

### Added

- *(cdc)* SHOW CHANGE STREAMS lists the live readers of a member
- *(storage)* write temporal history in time and both layouts
- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline
- *(modality)* keep temporal node history in per-commit blocks
- *(core)* let one commit write several history blocks of a node
- *(core)* codec of temporal node history blocks and layouts

### Fixed

- *(storage)* bind catalog changes to the namespaces they resolved
- *(storage)* accept catalog changes only in timestamp order
- *(storage)* decide a dropped namespace's skip at its command
- *(raft)* tell a proposer its namespace was dropped
- *(core)* take a node value for a copy only when its header reads
- *(core)* read every label schema field in the implication views
- *(storage)* run a copy count without timers or tree passes
- *(storage)* count stored copies in maintenance, encode copies once

### Refactored

- *(storage)* keep history block bounds internal

## v0.13.0 - 2026-12-09

### Added

- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once

### Fixed

- *(storage)* scope label schema claims by namespace
- *(embed)* wait on events, within the statement's own time
- *(storage)* a commit without writes answers with what its view saw

## v0.12.0 - 2026-12-07

### Added

- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need

### Fixed

- *(consistency)* a write's acknowledgement spends its statement time

## v0.11.0 - 2026-12-03

### Added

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

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(document)* a null a property holds is not its absence
- *(document)* judge a nested write by what the document holds
- *(document)* never apply a nested write of release 0.10
- *(document)* refuse a nested write its path cannot take
- *(schema)* follow a declared list through positions and projections
- *(document)* a path through a list names an element by its position
- *(schema)* judge writes below a declared list, numbers by value
- *(query)* a MAP property takes a map and equals it

## v0.10.0 - 2026-11-19

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(embed)* keep a projection's effects and progress in one commit
- *(replication)* route change events by implied labels
- *(embed)* read committed changes as events from a cursor
- *(core)* name coalesced delete runs in the effect context
- *(core)* carry the logical effect context in the unit frame
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(raft)* client writes take room granted by a majority
- *(replication)* typed causal bounds and receipts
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
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK

### Fixed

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

### Performance

- *(core)* specialize proposal projection
- *(txn)* restate bound trends by moving the claims
- *(query)* read a node's schemas once per write
- *(query)* hashed exact DISTINCT, grouping and UNION

### Refactored

- *(core)* restore shared proposal decoder
- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(storage)* [**breaking**] remove per-mutation material accounting
- *(schema)* store canonical labels and judge RETYPE by its result

### Wip

- keep only a label change's difference apart in the lookup
- ALTER NODE TYPE SET IMPLIES with per-label lookup generations

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner
- *(schema)* prove presence and type constraints in the background
- *(schema)* prove label definitions in the background

### Fixed

- *(embed)* refuse a write off the leader as not leader when it needs an id
- *(embed)* move a constraint kind's fields into the wire
- *(embed)* carry a constraint kind as typed bounded fields

### Performance

- *(index)* project, checksum and bind index check passes

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once
- *(embed)* replicated embedded database behind a feature

### Fixed

- *(raft)* answer writes a leader can no longer commit
- *(storage)* apply each recovered cache write once
- *(storage)* land a volatile write once, through the log

### Performance

- *(storage)* defer the log sync of volatile writes, not the write

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity
- *(raft)* record each member's node identity

## v0.7.1 - 2026-10-13

### Added

- *(index)* label posting codec and lookup catalog record
- *(storage)* store index generations under local installations
- *(vector)* run index searches against the statement budget
- *(query)* run per-row subqueries under a part of the budget
- *(query)* charge graph traversal to the statement budget
- *(session)* cancel a running statement through its budget
- *(query)* add a per-statement memory and time budget
- *(index)* check B-tree indexes against their records and repair them
- *(storage)* keep exact edge cardinality counts at commit
- *(core)* count edge cardinality over logical identities
- *(schema)* resolve edge identity apart from temporality
- *(schema)* declare a partial unique index as a scoped constraint
- *(schema)* admit index builds as inspectable operations

### Fixed

- *(storage)* mark a partition capture with the engine format
- *(server)* carry a session cancel to the leader and charge merges
- *(raft)* fence follower cuts with a closed bound
- *(query)* search temporal labels at their valid state
- *(core)* key an edge discriminator by its complete value

### Performance

- *(query)* stream node scans within the statement budget
- *(storage)* keep five minutes of MVCC history by default
- *(query)* reap every TTL target in one read of the shard
- *(query)* write a top-level SET as a property delta
- *(storage)* admit bounds by the way writes move the count

### Refactored

- *(schema)* drop the property uniqueness flag and index adoption

### Testing

- *(schema)* cover the refusals of edge identity
- *(core)* equal starts do not merge independent edge instances

## v0.7.0 - 2026-10-06

### Added

- *(index)* enforce unique values while an index builds
- *(raft)* name the consensus group in every raft message
- *(storage)* pause writes when the disk runs low, keep serving reads
- *(cluster)* match group members by version and move a group by majority
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints
- *(query)* CREATE/DROP CONSTRAINT for node labels
- *(query)* read temporal nodes at the statement's current time
- schema claims, event-driven background work
- journal index writes, speed up the Raft path

### Documentation

- state design reasons instead of citing other codebases
- drop internal ids from core, modality, site theme and examples
- *(core,embed)* replace leftover document stand-ins in comments
- *(core)* drop internal ids and document paths

### Fixed

- *(cluster)* a member at an older version than its group is behind
- *(schema)* hold a strict temporal label's schema on every version
- *(query)* keep undeclared properties where reads find them
- *(core)* draw proposal ids from a fresh range per process

### Refactored

- *(index)* name indexes by stable identity and generation
- *(cluster)* one chunk table, shards numbered from 1

## v0.6.0 - 2026-09-23

### Added

- *(server)* configure the planner statistics lifetime
- *(txn)* refuse a commit that breaks a declared condition
- *(txn)* typed invariant claims and their compatibility
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(txn)* [**breaking**] commit receipt, one seqno per proposal

### Fixed

- *(core)* encode node records canonically
- *(embed)* rebuild the planner's counters after a restore
- *(query)* clone a temporal node at the engine clock, not a wall clock

## 0.5.6 - 2026-09-01

#### Performance

- *(stats)* incremental node/label counters replace the statistics scan

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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

---

## 0.4.3 - 2026-05-17

#### Added

- *(planner)* graph predicate push-down rule (R-PUSH1)
- *(identity,placement,consistency)* u20/u44 NodeId, schema_revision, gRPC concern wire-through
- *(temporal)* bitemporal edge types with valid-time semantics

---

## 0.4.1 - 2026-04-18

#### Added

- *(query)* add read_consistency knob + planner auto-promotion (R-SNAP1)
- *(txn)* add per-shard MaxAssignedWatermark + WaitForTs primitive

---

## 0.3.20 - 2026-04-17

#### Added

- *(query)* ATTACH DOCUMENT - demote graph node to nested DOCUMENT property

---

## 0.3.17 - 2026-04-15

#### Added

- *(core)* implement HybridLogicalClock for CE timestamps (R143)

---

## 0.3.15 - 2026-04-15

#### Performance

- *(codec)* switch UidEncoder/Decoder to StreamVByte Coder1234
- *(query)* reuse adjacency key buffer in graph traversal hot path

---

## 0.3.11 - 2026-04-14

#### Added

- *(storage)* implement standalone WAL for crash durability

---

## 0.3.8 - 2026-04-13

#### Added

- *(schema)* R-API5 schema modes STRICT/VALIDATED/FLEXIBLE

---

## 0.3.4 - 2026-04-12

#### Fixed

- *(query)* TTL scope=Subtree now deletes target_field, not anchor

#### Testing

- *(core)* add roundtrip test for ComputedSpec::Ttl with target_field=Some
