# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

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

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- *(cluster)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
- *(license)* apache-2.0 for driver and proto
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

### Fixed

- *(ci)* teach the changelog splitter the current heading layout
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Refactored

- *(cluster)* one chunk table, shards numbered from 1
- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### Testing

- *(cluster)* online-during-rebuild policy threading
- *(cluster)* planner picks remote endpoint on full source
- *(cluster)* doctests + edge cases + ADR-028 helpers + benches + proptest

## v0.15.0 - 2026-12-18

### Added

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

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
- *(cluster)* drop internal ids and document paths
- fix broken links and stray tags in the API docs
- *(license)* apache-2.0 for driver and proto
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

### Fixed

- *(ci)* teach the changelog splitter the current heading layout
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Refactored

- *(cluster)* one chunk table, shards numbered from 1
- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

### Testing

- *(cluster)* online-during-rebuild policy threading
- *(cluster)* planner picks remote endpoint on full source
- *(cluster)* doctests + edge cases + ADR-028 helpers + benches + proptest

## v0.11.0 - 2026-12-03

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

## v0.7.3 - 2026-10-18

### Added

- *(embed)* replicated embedded database behind a feature

## v0.7.0 - 2026-10-06

### Added

- schema claims, event-driven background work

### Documentation

- *(cluster)* drop internal ids and document paths

### Refactored

- *(cluster)* one chunk table, shards numbered from 1

## v0.6.0 - 2026-09-23

### Documentation

- fix broken links and stray tags in the API docs

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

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

---

## 0.5.0 - 2026-06-27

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
