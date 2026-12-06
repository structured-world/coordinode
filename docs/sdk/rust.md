---
title: Rust client
description: The official Rust client for CoordiNode over the network: interactive transactions, conditional commits, operation identity and recovery, schema publication and typed errors.
---

# Rust client

`coordinode-client` is the official Rust client. It talks to a CoordiNode
server over native gRPC, on one persistent session per client, and links no
database engine. It covers the application surface: queries with parameters,
causal reads, interactive transactions with conditional commits, operation
identity with recovery after a lost answer, schema publication, change streams
and typed refusals.

## Installation

The client ships with each CoordiNode CE release and is taken from the
repository at its release tag; the build fetches the protocol definitions
with it and needs `protoc` installed.

```toml
[dependencies]
coordinode-client = { git = "https://github.com/structured-world/coordinode", tag = "<release tag>" }
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

A runnable application using every part below is in
[`examples/rust-client`](https://github.com/structured-world/coordinode/tree/main/examples/rust-client).

## Connecting

```rust
use coordinode_client::CoordinodeClient;

let mut client = CoordinodeClient::builder("http://localhost:7080")
    .namespace("default")
    .build()
    .await?;
let rows = client.execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 5").await?;
```

A server serves tenant data only to a client that names its namespace.
`statement_timeout`, `readiness_probe`, `endpoints` (nearest reads across a
group) and `transport` (`Session`, the default, or `Unary` where a proxy cannot
carry a bidirectional stream) are set on the builder.

## Interactive transactions

```rust
use coordinode_client::{BeginOptions, CommitOptions};

let mut tx = client.begin().await?;
let rows = tx
    .execute("CREATE (a:Account {email: 'a@example.com'}) RETURN id(a) AS id")
    .await?;              // rows arrive before the transaction is decided
let committed = tx.commit(CommitOptions::default()).await?;
```

- Statements run in the order they are sent and read the transaction's view,
  its own writes included; writes stay buffered until the commit.
- A statement that fails ends the transaction on the server. The client then
  accepts only `rollback`.
- `rollback` discards the transaction. A transaction dropped before its commit
  was sent asks the server to roll it back without waiting; nothing of it is
  applied either way.
- Without a causal bound a transaction may read an older closed view. Pass a
  write's receipt (a `CausalToken`, a commit's `Committed::token`) as
  `BeginOptions::after` to read at or after it. The bound is raised on the
  client's session, which then reads at `MAJORITY` at or after it.

### Conditional commits

A commit can hold to node versions read earlier, so a change built on a read
does not overwrite a write that landed in between:

```rust
use coordinode_client::{CommitOptions, Expect, Reason};

let version = client.node_version(node_id).await?.expect("the node exists");
let mut tx = client.begin().await?;
tx.execute_with_params("MATCH (a) WHERE id(a) = $id SET a.level = 2", params).await?;
match tx
    .commit(CommitOptions {
        expect: vec![Expect::version(node_id, version)],
        ..CommitOptions::default()
    })
    .await
{
    Ok(committed) => { /* the node is now at committed.commit_ts */ }
    Err(e) if e.reason() == Some(Reason::RevisionMismatch) => {
        let refusal = e.server().unwrap();
        // refusal.expected_version(), refusal.current_version(); nothing applied
    }
    Err(e) => return Err(e.into()),
}
```

`Expect::absent(node_id)` commits only while the node does not exist.
`CommitOptions::overlap_wait` lets a commit wait for commits already being
written on its keys instead of being refused by them, within its statement
time.

## Operation identity and recovery

An `Issuer` is one logical client. It numbers its writes itself, so each takes
effect at most once however it is retried, and a lost answer is resolved
rather than guessed.

```rust
use coordinode_client::{ClientError, CommitOptions};

// Once per incarnation; `store` records the issuer's state before each
// allocation is used, so a restart never reuses a number.
let issuer = client.enroll_issuer(*b"my-service-id-01", Some(store)).await?;

let op = issuer.allocate()?;          // persist op.to_bytes() first if the
                                      // process must survive its own crash
match tx.commit(CommitOptions { operation: Some(op), ..Default::default() }).await {
    Ok(committed) => {}
    Err(ClientError::OutcomeUnknown { operation, .. }) => {
        // The answer was lost after the commit may have been submitted.
        let outcome = client.resolve_operation(&operation, true).await?;
    }
    Err(e) => {}
}
```

- `execute_operation` runs an autonomous write as an operation.
- `resolve_operation(op, exclude)` answers `Committed { commit_ts }`, `Aborted`,
  `Unknown` or `Retired`. With `exclude`, an operation nothing is recorded of is
  first excluded, so the answer is final: the proof needed before running the
  work again under a new reference.
- A retry of a settled operation runs nothing and fails with
  `ClientError::OperationSettled`, naming the outcome.
- After a restart, `resume_issuer` continues the incarnation from the state its
  store recorded.
- `acknowledge_operations` and `retire_operations` release outcomes the client
  no longer needs.
- A lost answer is never a refusal and never proof that nothing was applied.
  `ClientError::outcome_unknown()` tells the cases apart.

## Schema publication

```rust
use std::time::Duration;
use coordinode_client::schema::{self, ScalarType, SchemaMode, SchemaPackage};

let publication = client
    .publish_schema(SchemaPackage {
        labels: vec![schema::label(
            "Account",
            SchemaMode::Strict,
            vec![schema::property("email", ScalarType::String, true)],
        )],
        constraints: vec![schema::unique("account_email", "Account", ["email"])],
        ..SchemaPackage::default()
    })
    .await?;
let readiness = client
    .await_schema(&publication.operations(), Duration::from_secs(30))
    .await?;
```

The package is published in one catalog change or none; an equal package
changes nothing. Acceptance is not readiness: a uniqueness is enforced on
every write from publication and proved over the stored data by its index
build, which `await_schema` waits for. The declaration messages are the
protocol's own, re-exported from `coordinode_client::schema`.

## Typed errors

Every refusal, from a unary call or a session frame, is a
`ClientError::Server(ServerError)` with its `ErrorInfo` decoded:

| Accessor | Meaning |
|---|---|
| `reason()` | `Reason::DuplicateKey`, `ConstraintViolation`, `RevisionMismatch`, `TransactionConflict`, `UnknownTransaction`, `ReadNotReady`, `OperationSettled`, ...; any other as `Reason::Other` |
| `index()`, `constraint()` | the unique index a duplicate collided in, the constraint a write broke |
| `expected_version()`, `current_version()` | the versions of a revision mismatch |
| `settled_outcome()` | how a settled operation settled |
| `retry_delay()` | the `RetryInfo` delay, when sent |
| `metadata()`, `domain()`, `status()` | everything as it arrived |

A uniqueness inside a transaction is admitted by its commit: the commit is
refused with `Reason::DuplicateKey` and applies nothing, whether or not a
statement refused it earlier.

## Change streams

`subscribe` opens a change-stream subscription on the client's session, with
credit-based delivery, acknowledgement and resumption of a registration from
its last acknowledged position. See the crate documentation of
`coordinode_client::subscription`.
