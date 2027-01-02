# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## v0.22.0 - 2027-01-02

### Fixed

- *(migrate)* report node sizes beside copies of temporal nodes
- *(storage)* commit columnar rows with their transaction

## v0.21.0 - 2026-12-29

### Fixed

- *(schema)* keep implications whole across drops and loads

## v0.19.0 - 2026-12-22

### Refactored

- *(migrate)* tally the journal statistics record by record
- *(migrate)* read an unsealed segment without a nested match

## v0.18.0 - 2026-12-21

### Fixed

- *(storage)* share the open's pre-write checks with the offline tool
- *(storage)* refuse the pre-timeline temporal layout on open

## v0.14.0 - 2026-12-13

### Added

- *(storage)* verified copies of temporal node states
- *(storage)* keep temporal node versions in their timeline

### Fixed

- *(migrate)* refuse a history entry of no known shape before any change
- *(migrate)* a report only removes the copy it created
- *(migrate)* give every run its own backup directory
- *(migrate)* keep the store as it was and stream the 0.13 step
- *(migrate)* finish an interrupted 0.13 step and report untouched

### Refactored

- *(storage)* keep history block bounds internal

## v0.12.0 - 2026-12-07

### Added

- *(migrate)* give 0.10.1 records the version they can prove
- *(migrate)* bring a 0.10.1 data directory to this build
- *(core)* carry the acting principal in a log unit
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(document)* judge a nested write by what the document holds
- *(document)* never apply a nested write of release 0.10
- *(ci)* public docs, bench lockfile, platform paths in a test
- *(migrate)* prove a version only by a write the apply took
- *(storage)* refuse a caller's condition on a lost revision
- *(migrate)* prove a version by its unit and refuse unstamped stores
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

### Testing

- *(migrate)* track the data directories of the receipt fixtures

## v0.11.0 - 2026-12-03

### Added

- *(migrate)* give 0.10.1 records the version they can prove
- *(migrate)* bring a 0.10.1 data directory to this build
- *(core)* carry the acting principal in a log unit
- *(storage)* scope the change feed and fixed cuts to a namespace
- *(storage)* units name the namespace their data belongs to
- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(document)* judge a nested write by what the document holds
- *(document)* never apply a nested write of release 0.10
- *(ci)* public docs, bench lockfile, platform paths in a test
- *(migrate)* prove a version only by a write the apply took
- *(storage)* refuse a caller's condition on a lost revision
- *(migrate)* prove a version by its unit and refuse unstamped stores
- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

### Testing

- *(migrate)* track the data directories of the receipt fixtures

## v0.10.1 - 2026-11-20

### Added

- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.10.0 - 2026-11-19

### Added

- *(core)* carry the logical effect context in the unit frame
- *(schema)* give labels a catalog identity records store
- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.9.0 - 2026-10-24

### Added

- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.8.0 - 2026-10-23

### Added

- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once
- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(storage)* never copy a checkpoint over a file it holds
- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.7.2 - 2026-10-15

### Added

- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes

## v0.7.1 - 2026-10-13

### Added

- *(storage)* store index generations under local installations
- *(migrate)* add the node sizes report module
- *(migrate)* catalog record migrations, check and journal stats
- *(migrate)* offline tool to bring a data directory current

### Fixed

- *(migrate)* find every marked store, Raft snapshot captures too

### Performance

- *(query)* bound property delta chains with whole writes
