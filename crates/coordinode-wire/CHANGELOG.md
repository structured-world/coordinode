# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(cluster)* authenticate every inter-node call by node identity
- *(wire)* per-database inter-node security context
- *(wire)* establish inter-node peer identities
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(wire)* let the TLS crypto provider be chosen at startup
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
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

- *(wire)* end a waiting read when node connections close
- *(server)* close peers' connections once consensus stops
- *(tls)* [**breaking**] require explicit host selection
- *(crypto)* qualify isolated transport providers
- *(cluster)* admit foreign-domain SVIDs as clients
- *(build)* keep aws-lc out of the server binary
- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(wire)* size tonic's per-call buffers for small messages
- *(wire)* reuse the zstd contexts across messages

### Refactored

- *(tls)* keep identity policy in wire
- *(crypto)* [**breaking**] share RustCrypto provider
- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too

### Testing

- *(wire)* check the accepting socket's options on windows
- *(tls)* expose implicit provider selection

## v0.15.0 - 2026-12-18

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(cluster)* authenticate every inter-node call by node identity
- *(wire)* per-database inter-node security context
- *(wire)* establish inter-node peer identities
- schema claims, event-driven background work
- journal index writes, speed up the Raft path
- *(wire)* let the TLS crypto provider be chosen at startup
- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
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

- *(wire)* end a waiting read when node connections close
- *(server)* close peers' connections once consensus stops
- *(tls)* [**breaking**] require explicit host selection
- *(crypto)* qualify isolated transport providers
- *(cluster)* admit foreign-domain SVIDs as clients
- *(build)* keep aws-lc out of the server binary
- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(wire)* size tonic's per-call buffers for small messages
- *(wire)* reuse the zstd contexts across messages

### Refactored

- *(tls)* keep identity policy in wire
- *(crypto)* [**breaking**] share RustCrypto provider
- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too

### Testing

- *(wire)* check the accepting socket's options on windows
- *(tls)* expose implicit provider selection

## v0.11.0 - 2026-12-03

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

## v0.10.0 - 2026-11-19

### Added

- *(wire)* probe idle client and peer connections with keepalive
- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK

### Fixed

- *(wire)* end a waiting read when node connections close
- *(server)* close peers' connections once consensus stops

### Testing

- *(wire)* check the accepting socket's options on windows

## v0.9.0 - 2026-10-24

### Fixed

- *(tls)* [**breaking**] require explicit host selection
- *(crypto)* qualify isolated transport providers

### Refactored

- *(tls)* keep identity policy in wire
- *(crypto)* [**breaking**] share RustCrypto provider

### Testing

- *(tls)* expose implicit provider selection

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))

### Performance

- *(wire)* size tonic's per-call buffers for small messages
- *(wire)* reuse the zstd contexts across messages

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity
- *(wire)* per-database inter-node security context
- *(wire)* establish inter-node peer identities

### Fixed

- *(cluster)* admit foreign-domain SVIDs as clients

## v0.7.0 - 2026-10-06

### Added

- schema claims, event-driven background work
- journal index writes, speed up the Raft path

### Documentation

- drop internal ids from search, replicate, swarm, wire and timeseries

### Fixed

- *(build)* keep aws-lc out of the server binary

## v0.6.0 - 2026-09-23

### Fixed

- *(search)* index compound words in chinese text

## 0.5.2 - 2026-08-30

#### Added

- *(wire)* let the TLS crypto provider be chosen at startup

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider

#### Fixed

- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path

#### Refactored

- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too

---

## 0.5.0 - 2026-06-27

#### Added

- *(wire)* encrypt outbound inter-node gRPC with client TLS
- *(wire)* TLS/mTLS config foundation with pure-Rust crypto provider

#### Fixed

- *(wire)* default to zstd level 3 to avoid the Fast-strategy panic path

#### Refactored

- *(wire)* migrate PEM parsing off unmaintained rustls-pemfile
- extract shared wire codec, compress segment transfer too
