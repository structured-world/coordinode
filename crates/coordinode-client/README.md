# coordinode-client

The official Rust client for [CoordiNode](https://github.com/structured-world/coordinode)
over the network. It talks to a CoordiNode server over native gRPC on one
persistent session per client and links no database engine.

- Queries with parameters and causal reads; one client is one causal session.
- Interactive transactions with conditional commits (`Expect::version`, `Expect::absent`).
- Operation identity: each write takes effect at most once, and a lost answer is
  resolved rather than guessed.
- Schema publication with per-object readiness and a bounded readiness wait.
- Change-stream subscriptions with acknowledgement and resumption.
- Typed refusals decoded from the canonical gRPC error details.

```toml
[dependencies]
coordinode-client = "0.13"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

The crate ships the Rust bindings generated from the protocol revision of its
release, so building it needs neither `protoc` nor the protocol definitions.
The client version follows the CoordiNode release it was built with.

```rust
use coordinode_client::CoordinodeClient;

let mut client = CoordinodeClient::builder("http://localhost:7080")
    .namespace("default")
    .build()
    .await?;
let rows = client.execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 5").await?;
```

Guide: [docs/sdk/rust.md](https://github.com/structured-world/coordinode/blob/main/docs/sdk/rust.md).
Example application: [examples/rust-client](https://github.com/structured-world/coordinode/tree/main/examples/rust-client).

Licensed under the Apache License, version 2.0 (see `LICENSE`).
