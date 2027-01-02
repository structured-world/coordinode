# Changelog

All notable changes to this crate are documented in this file.

## v0.22.0 - 2027-01-02

### Fixed

- *(storage)* check a repaired tree before serving it

## v0.10.1 - 2026-11-20

### Added

- *(storage)* use the io_uring backend by default
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime

### Documentation

- *(storage)* drop links to private items and stray table text

## v0.10.0 - 2026-11-19

### Added

- *(storage)* use the io_uring backend by default
- *(storage)* collect orphan blobs and return their space
- *(storage)* give blobs owners, a catalog and a guarded lifetime

### Documentation

- *(storage)* drop links to private items and stray table text

## v0.9.0 - 2026-10-24

### Fixed

- *(storage)* answer a blob write only once it is durable

## v0.8.0 - 2026-10-23

### Fixed

- *(storage)* answer a blob write only once it is durable

## v0.7.0 - 2026-10-06

### Fixed

- *(server,s3)* stop deleting chunks another blob still reads

## v0.6.0 - 2026-09-23

### Documentation

- fix broken links and stray tags in the API docs

## 0.5.2 - 2026-08-30

#### Fixed

- *(ci)* teach the changelog splitter the current heading layout

---

## 0.5.1 - 2026-08-29

#### Added

- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* R156 + R157 - multi-endpoint storage placement
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)

---

## 0.5.0 - 2026-06-27

#### Added

- *(storage)* io_uring filesystem backend behind --features io-uring
- *(storage)* R156 + R157 - multi-endpoint storage placement
- CoordiNode v0.1.0-alpha.1 - graph + vector + full-text engine

#### Refactored

- extract unit tests into sibling files (client, bench, cluster, s3, test-fixtures)
