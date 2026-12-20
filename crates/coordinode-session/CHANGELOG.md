# Changelog

All notable changes to this crate are documented in this file.

## v0.17.0 - 2026-12-20

### Fixed

- *(docs)* check bench publication on the post-release chain

## v0.16.0 - 2026-12-20

### Added

- *(client)* read for update within a transaction
- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once
- *(session)* a session commit can wait its turn on its keys
- *(query)* a command waits for a slot within its time
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need
- *(server)* bind every client session to a named namespace
- *(session)* admit a statement before it takes a thread
- *(server)* one admission for every command a member runs
- *(replication)* typed causal bounds and receipts
- *(storage)* hold the database to a strict total footprint limit
- *(embed)* [**breaking**] publish embedded Rust libraries ([#70](https://github.com/structured-world/coordinode/pull/70))
- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner
- *(operation)* apply each client write once
- *(session)* cancel a running statement through its budget
- *(query)* add a per-statement memory and time budget
- *(session)* per-statement settings and source; driver on the session
- *(cluster)* serve a read-only member's reads as of its last commit
- schema claims, event-driven background work
- *(query)* a write reports the version it produced
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(txn)* [**breaking**] commit receipt, one seqno per proposal
- *(session)* tell a client what its connection can do, and let it configure one
- *(session)* ORDERED transactions with nonce reorder and commit-drain timeout
- *(session)* abort an interactive transaction on its first failed statement
- *(session)* real interactive transactions over the session stream
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* multiplexed bidi session protocol with server-side cursors
- *(temporal)* bitemporal edge types with valid-time semantics
- *(query)* ATTACH DOCUMENT — demote graph node to nested DOCUMENT property
- *(query)* DETACH DOCUMENT — promote nested property to graph node + edge
- CoordiNode v0.1.0-alpha.1 — graph + vector + full-text engine

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com
- *(readme)* drop the archived Python SDK
- point contributors at the organisation CLA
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

- *(session)* observe waiting places without taking one
- *(session)* take a rest out of its place before it runs
- *(server)* keep cancel and worker handover for reads in place
- *(routing)* end a settlement wait with its stream, decide it once
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(session)* end a read at its time while its answer waits
- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel
- *(server)* stop consensus before draining connections
- *(session)* reserve a command's last answer before its slot is freed
- *(session)* pass a cancelled command's place on in its lane
- *(session)* end a command's wait for its turn with its cancel
- *(session)* let a start's cancel and wait span its whole begin
- *(routing)* run a rollback on a member out of slots
- *(session)* open a commit's own transaction in the commit's slot
- *(session)* stop an autonomous statement when its stream closes
- *(session)* give a command's slot back before its last answer
- *(session)* answer a commit repeated while it resolves
- *(session)* a Cypher SET changes its own session, not the database
- *(session)* run statements under their settings on the unary path
- *(session)* answer a failed statement with its real status
- *(ci)* teach the changelog splitter the current heading layout
- *(session)* run blocking cursor work off the async worker pool
- *(ci)* fix cargo-deny config, update vulnerable deps, improve comparison table

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker
- *(session)* watch the closed stream in place of a task per command
- *(session)* answer held rows without the blocking pool
- *(session)* open a transaction with its first statement

### Refactored

- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement

### Testing

- *(server)* a hot key read's rest leaves its worker free
- *(session)* a rollback waits for the statement opening its txn
- *(session)* hold the cancelled statement to check its slot
- *(session)* open the gate however an unread-session setup ends
- *(session)* drive the unread-session cases by observed state
- *(session)* a commit in flight survives its stream going away
- pin the statement budget across index repair answers
- *(session)* cover ordered first-failure abort; document nonce contract

## v0.15.0 - 2026-12-17

### Fixed

- *(session)* take a rest out of its place before it runs
- *(server)* keep cancel and worker handover for reads in place
- *(routing)* end a settlement wait with its stream, decide it once
- *(routing)* answer a settlement by what it did
- *(routing)* settle a transaction statement's answer explicitly
- *(session)* hold a statement's turn until its answer settles
- *(session)* tell reads by their plan when cutting an answer
- *(session)* end a read at its time while its answer waits

### Performance

- *(server)* bound a read's step in place, hand its rest to the pool
- *(server)* run an admitted read in place on its worker

### Refactored

- *(session)* order a transaction's commands without admission
- *(session)* drop the answer settlement

### Testing

- *(server)* a hot key read's rest leaves its worker free
- *(session)* a rollback waits for the statement opening its txn

## v0.14.0 - 2026-12-13

### Added

- *(client)* read for update within a transaction

### Performance

- *(session)* watch the closed stream in place of a task per command
- *(session)* answer held rows without the blocking pool

### Testing

- *(session)* hold the cancelled statement to check its slot

## v0.13.0 - 2026-12-09

### Added

- *(consistency)* [**breaking**] a read waits within its deadline or refuses at once

## v0.12.0 - 2026-12-07

### Added

- *(session)* a session commit can wait its turn on its keys
- *(query)* a command waits for a slot within its time
- *(query)* a statement runs within its own timeout
- *(consistency)* ordinary commands wait for the state they need

### Fixed

- *(txn)* spend one deadline across slot and turn waits
- *(txn)* bound a waiting commit by one allowance and its cancel

## v0.11.0 - 2026-12-03

### Added

- *(server)* bind every client session to a named namespace

### Documentation

- *(readme)* point the commercial licence contact at coordinode.com

## v0.10.0 - 2026-11-19

### Added

- *(session)* admit a statement before it takes a thread
- *(server)* one admission for every command a member runs
- *(replication)* typed causal bounds and receipts

### Documentation

- *(readme)* drop the archived Python SDK

### Fixed

- *(server)* stop consensus before draining connections
- *(session)* reserve a command's last answer before its slot is freed
- *(session)* pass a cancelled command's place on in its lane
- *(session)* end a command's wait for its turn with its cancel
- *(session)* let a start's cancel and wait span its whole begin
- *(routing)* run a rollback on a member out of slots
- *(session)* open a commit's own transaction in the commit's slot
- *(session)* stop an autonomous statement when its stream closes
- *(session)* give a command's slot back before its last answer

### Testing

- *(session)* open the gate however an unread-session setup ends
- *(session)* drive the unread-session cases by observed state

## v0.9.0 - 2026-10-24

### Added

- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner

### Performance

- *(session)* open a transaction with its first statement

### Testing

- *(session)* a commit in flight survives its stream going away

## v0.8.0 - 2026-10-23

### Added

- *(session)* run transactions on the session in arrival order
- *(transactions)* client-drawn UUID transaction IDs
- *(txn)* hold interactive transactions on their owner

### Performance

- *(session)* open a transaction with its first statement

### Testing

- *(session)* a commit in flight survives its stream going away

## v0.7.3 - 2026-10-18

### Added

- *(operation)* apply each client write once

### Fixed

- *(session)* answer a commit repeated while it resolves

## v0.7.1 - 2026-10-13

### Added

- *(session)* cancel a running statement through its budget
- *(query)* add a per-statement memory and time budget

### Testing

- pin the statement budget across index repair answers

## v0.7.0 - 2026-10-06

### Added

- *(session)* per-statement settings and source; driver on the session
- *(cluster)* serve a read-only member's reads as of its last commit
- schema claims, event-driven background work

### Fixed

- *(session)* a Cypher SET changes its own session, not the database
- *(session)* run statements under their settings on the unary path
- *(session)* answer a failed statement with its real status

## v0.6.0 - 2026-09-23

### Added

- *(query)* a write reports the version it produced
- *(txn)* [**breaking**] write concern as two axes, w and journal
- *(txn)* [**breaking**] commit receipt, one seqno per proposal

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

- *(session)* ORDERED transactions with nonce reorder and commit-drain timeout
- *(session)* abort an interactive transaction on its first failed statement
- *(session)* real interactive transactions over the session stream
- *(session)* SHOW SESSIONS / SHOW TRANSACTIONS introspection
- *(session)* multiplexed bidi session protocol with server-side cursors

#### Fixed

- *(session)* run blocking cursor work off the async worker pool

#### Testing

- *(session)* cover ordered first-failure abort; document nonce contract
