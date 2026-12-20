# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(replicate)* record where history started when a consumer ends
- *(embed)* consumer registrations with retention in the database
- *(storage)* keep a store's own journal for its log consumers
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(embed)* replicated embedded database behind a feature
- *(cluster)* authenticate every inter-node call by node identity
- *(index)* carry the peer's proof with a generation's history
- *(replicate)* fill a generation's replacement from a peer
- *(storage)* store index generations under local installations
- *(cdc)* [**breaking**] explicit retention policy and acknowledged progress per consumer
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(session)* tell a client what its connection can do, and let it configure one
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
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(replicate)* stop linking a private constant from public docs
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

- *(server)* a change stream writes nothing to the log
- *(replicate)* drop change stream heartbeats once a member stops
- *(server)* count unrouted gRPC paths under one label
- *(storage)* date a definition of unknown commit once per group
- *(raft)* carry every namespace through applies and snapshots
- *(storage)* hold collection at the group's closed bound
- *(storage)* a refused open removes the lock files it created
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(replicate)* hold a new consumer's position while it registers
- *(replicate)* keep heartbeats from ending change streams
- *(cdc)* age a consumer's lag from committed work only
- *(cluster)* admit foreign-domain SVIDs as clients
- *(session)* a Cypher SET changes its own session, not the database
- *(cdc)* wake a parked stream when its registration changes
- *(replicate)* keep heartbeats visible while their write is in flight
- keep heartbeats of a failed flush, lsm-tree 5.11.10
- *(replicate)* repair partitions at an exact raft position
- *(ci)* teach the changelog splitter the current heading layout
- *(storage)* clear corrupt partition physically before repair reinstall
- *(replicate)* physically replace corrupt tables on repair
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(storage)* wake change watchers only on changes
- *(storage)* defer the log sync of volatile writes, not the write
- *(cdc)* answer a consumer's progress age without rereading the log
- *(cdc)* recheck a registration only after a write to it applies
- *(replicate)* leave floor raises to the background sweep

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(replicate)* run the registry service on its own thread
- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)

### Testing

- *(replicate)* register the MVCC consumer at a point the engine holds
- *(embed)* consumer retention across kills, backups and readers
- *(replicate)* sync a watch test on delivered notices
- *(storage)* stop leaning on the 5.x file layout
- *(replicate)* wait for the floor after a bounded consumer ends

## v0.15.0 - 2026-12-18

### Added

- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets
- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(replicate)* record where history started when a consumer ends
- *(embed)* consumer registrations with retention in the database
- *(storage)* keep a store's own journal for its log consumers
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(embed)* replicated embedded database behind a feature
- *(cluster)* authenticate every inter-node call by node identity
- *(index)* carry the peer's proof with a generation's history
- *(replicate)* fill a generation's replacement from a peer
- *(storage)* store index generations under local installations
- *(cdc)* [**breaking**] explicit retention policy and acknowledged progress per consumer
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(storage)* [**breaking**] engine-owned MVCC retention window
- *(session)* tell a client what its connection can do, and let it configure one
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
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
- *(replicate)* stop linking a private constant from public docs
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

- *(server)* a change stream writes nothing to the log
- *(replicate)* drop change stream heartbeats once a member stops
- *(server)* count unrouted gRPC paths under one label
- *(storage)* date a definition of unknown commit once per group
- *(raft)* carry every namespace through applies and snapshots
- *(storage)* hold collection at the group's closed bound
- *(storage)* a refused open removes the lock files it created
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(replicate)* hold a new consumer's position while it registers
- *(replicate)* keep heartbeats from ending change streams
- *(cdc)* age a consumer's lag from committed work only
- *(cluster)* admit foreign-domain SVIDs as clients
- *(session)* a Cypher SET changes its own session, not the database
- *(cdc)* wake a parked stream when its registration changes
- *(replicate)* keep heartbeats visible while their write is in flight
- keep heartbeats of a failed flush, lsm-tree 5.11.10
- *(replicate)* repair partitions at an exact raft position
- *(ci)* teach the changelog splitter the current heading layout
- *(storage)* clear corrupt partition physically before repair reinstall
- *(replicate)* physically replace corrupt tables on repair
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(storage)* wake change watchers only on changes
- *(storage)* defer the log sync of volatile writes, not the write
- *(cdc)* answer a consumer's progress age without rereading the log
- *(cdc)* recheck a registration only after a write to it applies
- *(replicate)* leave floor raises to the background sweep

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(replicate)* run the registry service on its own thread
- extract shared wire codec, compress segment transfer too
- extract unit tests into sibling files (server, raft, replicate, embed, timeseries)

### Testing

- *(replicate)* register the MVCC consumer at a point the engine holds
- *(embed)* consumer retention across kills, backups and readers
- *(replicate)* sync a watch test on delivered notices
- *(storage)* stop leaning on the 5.x file layout
- *(replicate)* wait for the floor after a bounded consumer ends

## v0.14.0 - 2026-12-13

### Fixed

- *(server)* a change stream writes nothing to the log
- *(replicate)* drop change stream heartbeats once a member stops
- *(server)* count unrouted gRPC paths under one label

### Testing

- *(replicate)* register the MVCC consumer at a point the engine holds

## v0.11.0 - 2026-12-03

### Added

- *(server)* bind every client session to a named namespace
- *(replicate)* repair a corrupt tree from the same namespace's copies
- *(storage)* units name the namespace their data belongs to
- *(storage)* keep the deployment's records in the system set
- *(storage)* lay trees out in a system set and namespace sets

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

### Fixed

- *(storage)* date a definition of unknown commit once per group
- *(raft)* carry every namespace through applies and snapshots

## v0.10.0 - 2026-11-19

### Added

- *(replicate)* [**breaking**] withdraw bounded consumer retention
- *(replicate)* ordinary consumer registrations hold no history
- *(storage)* bounded material fold in commit order
- *(storage)* material accounting and log-ordered registry endings
- *(replicate)* record what a consumer's resync followed
- *(replicate)* admit new retention only where there is room for it
- *(replicate)* say who holds retained history and how much
- *(replicate)* record where history started when a consumer ends
- *(embed)* consumer registrations with retention in the database
- *(storage)* keep a store's own journal for its log consumers
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK

### Fixed

- *(storage)* hold collection at the group's closed bound
- *(storage)* a refused open removes the lock files it created
- *(storage)* a statement's deadline and cancel bound every admission wait
- *(replicate)* bound consumer progress, heartbeats and breakpoints
- *(replicate)* hold a new consumer's position while it registers

### Refactored

- *(storage)* [**breaking**] withdraw prepaid flush room and member grants
- *(replicate)* run the registry service on its own thread

### Testing

- *(embed)* consumer retention across kills, backups and readers

## v0.9.0 - 2026-10-24

### Testing

- *(replicate)* sync a watch test on delivered notices

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))

### Testing

- *(storage)* stop leaning on the 5.x file layout

## v0.7.3 - 2026-10-18

### Added

- *(embed)* replicated embedded database behind a feature

### Fixed

- *(replicate)* keep heartbeats from ending change streams

### Performance

- *(storage)* defer the log sync of volatile writes, not the write

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity

### Fixed

- *(cdc)* age a consumer's lag from committed work only
- *(cluster)* admit foreign-domain SVIDs as clients

## v0.7.1 - 2026-10-13

### Added

- *(index)* carry the peer's proof with a generation's history
- *(replicate)* fill a generation's replacement from a peer
- *(storage)* store index generations under local installations

### Performance

- *(cdc)* answer a consumer's progress age without rereading the log

## v0.7.0 - 2026-10-06

### Added

- *(cdc)* [**breaking**] explicit retention policy and acknowledged progress per consumer
- schema claims, event-driven background work
- journal index writes, speed up the Raft path

### Documentation

- drop internal ids from search, replicate, swarm, wire and timeseries
- *(replicate)* stop linking a private constant from public docs

### Fixed

- *(session)* a Cypher SET changes its own session, not the database
- *(cdc)* wake a parked stream when its registration changes
- *(replicate)* keep heartbeats visible while their write is in flight
- keep heartbeats of a failed flush, lsm-tree 5.11.10
- *(replicate)* repair partitions at an exact raft position

### Performance

- *(cdc)* recheck a registration only after a write to it applies
- *(replicate)* leave floor raises to the background sweep

### Testing

- *(replicate)* wait for the floor after a bounded consumer ends

## v0.6.0 - 2026-09-23

### Added

- *(storage)* [**breaking**] engine-owned MVCC retention window

### Documentation

- fix broken links and stray tags in the API docs

## 0.5.7 - 2026-09-01

#### Added

- *(session)* tell a client what its connection can do, and let it configure one

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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
