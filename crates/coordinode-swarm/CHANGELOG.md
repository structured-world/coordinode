# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- journal index writes, speed up the Raft path
- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(swarm)* multi-source rarest-first segment download driver
- *(replicate)* segment-transfer gRPC receive handler
- *(swarm)* source-selection scoring for swarm transfer
- *(swarm)* single-source segment transfer driver
- *(swarm)* streaming piece decode + zstd transfer encoding
- *(swarm)* rarest-first piece scheduling state
- *(swarm)* segment piece model for swarm transfer
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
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

- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(swarm)* record per-piece transfer encoding in segment manifest
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Refactored

- extract unit tests into sibling files (swarm)
- extract unit tests into sibling test files

## v0.15.0 - 2026-12-18

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- journal index writes, speed up the Raft path
- *(replicate)* serve the receiver-driven swarm piece-exchange
- *(swarm)* multi-source rarest-first segment download driver
- *(replicate)* segment-transfer gRPC receive handler
- *(swarm)* source-selection scoring for swarm transfer
- *(swarm)* single-source segment transfer driver
- *(swarm)* streaming piece decode + zstd transfer encoding
- *(swarm)* rarest-first piece scheduling state
- *(swarm)* segment piece model for swarm transfer
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- drop internal ids from search, replicate, swarm, wire and timeseries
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

- *(search)* index compound words in chinese text
- *(ci)* teach the changelog splitter the current heading layout
- *(swarm)* record per-piece transfer encoding in segment manifest
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Refactored

- extract unit tests into sibling files (swarm)
- extract unit tests into sibling test files

## v0.11.0 - 2026-12-03

### Added

- *(storage)* adopt lsm-tree 8.0 and expose its new settings

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

## v0.10.0 - 2026-11-19

### Added

- *(storage)* hold the database to a strict total footprint limit

### Documentation

- *(readme)* drop the archived Python SDK

## v0.8.0 - 2026-10-23

### Added

- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))

## v0.7.0 - 2026-10-06

### Added

- journal index writes, speed up the Raft path

### Documentation

- drop internal ids from search, replicate, swarm, wire and timeseries

## v0.6.0 - 2026-09-23

### Documentation

- fix broken links and stray tags in the API docs

### Fixed

- *(search)* index compound words in chinese text

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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
