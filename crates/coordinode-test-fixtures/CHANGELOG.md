# Changelog

All notable changes to this crate are documented in this file.

## v0.22.0 - 2027-01-02

### Fixed

- *(storage)* recover a lost manifest and keep a full member running ([#152](https://github.com/structured-world/coordinode/pull/152))
- *(storage)* commit columnar rows with their transaction
- *(storage)* prove closed namespaces across a journal purge

## v0.21.0 - 2026-12-29

### Testing

- *(raft)* bound what a call to a silent peer holds
- *(schema)* state what each refusal comes from

## v0.20.0 - 2026-12-26

### Fixed

- *(test-fixtures)* read the reservation at the event's position

## v0.18.0 - 2026-12-21

### Added

- *(access)* bind client entries to verified principals
- *(wire)* identify clients by verified certificate

### Fixed

- *(tls)* compile fixes and test helper wording
- *(tls)* separate the client and inter-node TLS profiles

### Testing

- *(tls)* tell a name mismatch and a node certificate apart on REST
- *(tls)* a member's REST port follows its reloaded certificate
- *(tls)* REST under the gRPC port's identity, RSA keys refused

## v0.13.0 - 2026-12-09

### Fixed

- *(test-fixtures)* keep a late event out of the next trace

## v0.11.0 - 2026-12-03

### Added

- *(server)* bind every client session to a named namespace
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(cluster)* a joining member brings no namespace and serves once caught up

## v0.10.1 - 2026-11-20

### Added

- *(wire)* probe idle client and peer connections with keepalive

### Fixed

- address the code analysis findings on main
- one-cut admin backup, exclusive bounded restore

### Testing

- *(fixtures)* leave out memory another thread frees from the work's held
- *(storage)* ask a refused barrier again under the raised limit
- *(embed)* kill crash-test children with SIGKILL, not abort

## v0.10.0 - 2026-11-19

### Added

- *(wire)* probe idle client and peer connections with keepalive

### Fixed

- address the code analysis findings on main
- one-cut admin backup, exclusive bounded restore

### Testing

- *(fixtures)* leave out memory another thread frees from the work's held
- *(storage)* ask a refused barrier again under the raised limit
- *(embed)* kill crash-test children with SIGKILL, not abort

## v0.9.0 - 2026-10-24

### Fixed

- *(raft)* separate entropy from tls selection

### Refactored

- *(crypto)* [**breaking**] share RustCrypto provider

## v0.7.3 - 2026-10-18

### Performance

- *(storage)* flush the device only where recovery needs it

## v0.7.2 - 2026-10-15

### Added

- *(cluster)* authenticate every inter-node call by node identity

### Fixed

- *(cluster)* admit foreign-domain SVIDs as clients

## v0.7.1 - 2026-10-13

### Fixed

- *(query)* store index unfitness when found and lift it only as proved

### Testing

- *(storage)* prove a persist after a failed one keeps its write

## v0.7.0 - 2026-10-06

### Documentation

- drop internal ids from search, replicate, swarm, wire and timeseries

### Fixed

- *(raft)* settle membership and shutdown under load
- *(raft)* resume and purge the raft log by per-tree apply coverage
- *(deps)* require the lsm-tree release the code needs

### Testing

- reserve test ports across processes and catch failed starts
- make the suites pass on any target dir and as root
- *(storage,raft)* cut power at every sync and write, and upgrade a v0.6.0 store

## 0.5.8 - 2026-09-05

#### Testing

- *(cluster)* stop handing two nodes the same port

---

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(test-fixtures)* new crate - engine_for_logic / engine_for_disk / engine_for_memory dual-FS test fixture

#### Performance

- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture

#### Testing

- *(test-fixtures)* audit closure - edge cases + doctest + CI matrix verification

---

## 0.5.0 - 2026-06-27

#### Added

- *(test-fixtures)* new crate - engine_for_logic / engine_for_disk / engine_for_memory dual-FS test fixture

#### Performance

- *(tests)* modality src + proptest + cross_store_flow migrated to in-memory matrix

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
- *(query/tests)* R166 migration - 4 query test files on dual-FS fixture

#### Testing

- *(test-fixtures)* audit closure - edge cases + doctest + CI matrix verification
