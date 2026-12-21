# Changelog

All notable changes to this crate are documented in this file.

## v0.18.0 - 2026-12-21

### Added

- *(access)* bind client entries to verified principals

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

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
