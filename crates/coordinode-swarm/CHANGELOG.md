# Changelog

All notable changes to this crate are documented in this file.

## v0.22.0 - 2027-01-02

### Documentation

- replace wallet links with foundation funding ([#160](https://github.com/structured-world/coordinode/pull/160))

### Fixed

- *(storage)* copy a rewritten record as last written

## v0.19.0 - 2026-12-22

### Testing

- name what each split-out test module takes from its parent

## v0.18.0 - 2026-12-21

### Added

- *(access)* bind client entries to verified principals

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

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
