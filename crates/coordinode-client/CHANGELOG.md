# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Added

- *(client)* [**breaking**] name the endpoint and cause of a failed connection

### Documentation

- *(client)* scope what an unreachable endpoint ends a call with
- *(client)* describe the error of a client that cannot connect
- *(client)* an unsent cancel leaves the outcome unknown
- *(client)* say which transaction errors end it

### Fixed

- *(client)* end a request whose body fails before it is sent
- *(client)* keep every ready request frame and write each request once
- *(client)* pass on a read the dead connection never took
- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
- *(client)* keep the rollback of a commit never queued
- *(client)* refuse a commit after an interrupted statement

### Performance

- *(client)* send a ready unary request in one write
- *(client)* send unary calls without cloning the channel client
- *(client)* send a routed read without copying it

### Testing

- *(client)* lose the leader's route before it ever connected
- *(client)* lose a direct route only after its port refuses

## v0.16.0 - 2026-12-20

### Added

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

### Documentation

- *(client)* scope what an unreachable endpoint ends a call with
- *(client)* describe the error of a client that cannot connect
- *(client)* an unsent cancel leaves the outcome unknown
- *(client)* say which transaction errors end it
- *(client)* publish only the touched accounts, after the race is seen
- ordinary commands wait within their statement time
- *(license)* apache-2.0 for driver and proto

### Fixed

- *(client)* end a request whose body fails before it is sent
- *(client)* keep every ready request frame and write each request once
- *(client)* pass on a read the dead connection never took
- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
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

### Performance

- *(client)* send a ready unary request in one write
- *(client)* send unary calls without cloning the channel client
- *(client)* send a routed read without copying it

### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### Testing

- *(client)* lose the leader's route before it ever connected
- *(client)* lose a direct route only after its port refuses
- *(modality)* read the change feed's memory where its units are built
- *(client,server)* cover params+source gRPC branch and invalid endpoint

## v0.15.0 - 2026-12-17

### Documentation

- *(client)* an unsent cancel leaves the outcome unknown
- *(client)* say which transaction errors end it

### Fixed

- *(client)* send a direct read again only when it never connected
- *(client)* keep a direct read's typed refusal as its answer
- *(client)* keep the rollback of a commit never queued
- *(client)* refuse a commit after an interrupted statement

### Performance

- *(client)* send unary calls without cloning the channel client
- *(client)* send a routed read without copying it

### Testing

- *(client)* lose a direct route only after its port refuses

## v0.14.0 - 2026-12-13

### Added

- *(cdc)* open an ordinary watch without registering a consumer
- *(client)* read for update within a transaction
- *(client)* keep a DOCUMENT a document across a read and a write

### Documentation

- *(client)* publish only the touched accounts, after the race is seen

### Fixed

- *(query)* let a linearizable read wait for its view to hold its barrier

## v0.13.0 - 2026-12-09

### Added

- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once

### Fixed

- *(client)* name every reason the server sends
- *(storage)* a commit without writes answers with what its view saw
- *(client)* refuse a passed-on read whose time already ran out

## v0.12.0 - 2026-12-07

### Added

- *(client)* publish the Rust client on crates.io
- *(client)* one causal session per client, ready schema in one call
- *(client)* complete the Rust client for application use
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need

### Documentation

- ordinary commands wait within their statement time

### Fixed

- *(client)* keep the statement time and readiness on every path
- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel

## v0.11.0 - 2026-12-03

### Added

- *(client)* read from the nearest member of a group
- *(server)* bind every client session to a named namespace

## v0.10.1 - 2026-11-20

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replication)* typed causal bounds and receipts

### Fixed

- *(server)* hold one change batch per stream and name labels by identity
- *(storage)* deliver blob owner changes and refuse unknown components

### Testing

- *(modality)* read the change feed's memory where its units are built

## v0.10.0 - 2026-11-19

### Added

- *(replication)* deliver a dropped label as the end of its scope
- *(replication)* continue a change read inside a large transaction
- *(replication)* route change events by implied labels
- *(server)* stream committed changes as logical events
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replication)* typed causal bounds and receipts

### Fixed

- *(server)* hold one change batch per stream and name labels by identity
- *(storage)* deliver blob owner changes and refuse unknown components

### Testing

- *(modality)* read the change feed's memory where its units are built

## v0.9.0 - 2026-10-24

### Added

- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner

## v0.8.0 - 2026-10-23

### Added

- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once

## v0.7.2 - 2026-10-15

### Fixed

- *(server)* send timestamps as timestamps, signed

## v0.7.1 - 2026-10-13

### Added

- *(query)* add a per-statement memory and time budget

## v0.7.0 - 2026-10-06

### Added

- *(session)* per-statement settings and source; driver on the session
- *(client)* subscribe to change streams over a persistent session
- *(schema)* [**breaking**] replace the schema service with v2 and named constraints

### Fixed

- *(session)* a Cypher SET changes its own session, not the database

## v0.6.0 - 2026-09-23

### Added

- *(txn)* [**breaking**] write concern as two axes, w and journal

### Documentation

- *(license)* apache-2.0 for driver and proto

### Fixed

- *(server)* default the write concern to majority

## 0.5.3 - 2026-08-30

#### Fixed

- *(server)* give paths and multi-vectors their own wire type

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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
