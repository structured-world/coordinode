---
description: "Install and run CoordiNode as a single native binary without Docker, including the serve, backup, restore, verify, compact and checkpoint subcommands and their options."
---

# Binary Installation

Run CoordiNode directly on your machine — no Docker required.

## Download a Release Binary

Every [GitHub release](https://github.com/structured-world/coordinode/releases)
carries a static Linux binary for `amd64` and `arm64`, a single executable
named `coordinode-<tag>-coordinode-linux-<arch>` with nothing to unpack. It
runs on any Linux distribution. For macOS, [build from source](#build-from-source).

```bash
# The newest release's tag, for example v0.14.0
tag=$(curl -fsSL https://api.github.com/repos/structured-world/coordinode/releases/latest \
  | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')
# amd64 or arm64
arch=amd64
curl -fL -o coordinode \
  "https://github.com/structured-world/coordinode/releases/download/$tag/coordinode-$tag-coordinode-linux-$arch"
chmod +x coordinode
sudo mv coordinode /usr/local/bin/
```

On Fedora, Debian and Ubuntu the release is also packaged, with a systemd
unit and a default configuration: see
[the package repository](https://repo.sw.foundation), or take the `.rpm` or
`.deb` for your distribution from the release's assets.

Verify:

```bash
coordinode --version
```

## Build from Source

Requirements: [rustup](https://rustup.rs/) with stable Rust (the channel
`rust-toolchain.toml` selects), and protoc 3.21+.

```bash
git clone --recurse-submodules https://github.com/structured-world/coordinode.git
cd coordinode
cargo build --release -p coordinode-server
```

The binary is at `target/release/coordinode`.

### Production optimization profile

Build from the workspace root with `--release`. The checked-in
`[profile.release]` applies to the server and its Rust dependencies:

| Setting | Value | Purpose |
| --- | --- | --- |
| `opt-level` | `3` | Optimize execution speed (O3). |
| `lto` | `"fat"` | Optimize across crate boundaries. |
| `codegen-units` | `1` | Compile each crate as one code-generation unit. |
| `panic` | `"abort"` | Abort on panic instead of unwinding. |
| `strip` | `true` | Strip symbols from the shipped binary. |

The command above includes the server's default features. For an embedded
application, set its own workspace release profile: Cargo does not inherit
the dependency repository's profile. `cargo build` without `--release`
selects the development profile and is not a production performance build.

O2 is an alternative to measure, not the current production default:

```bash
CARGO_PROFILE_RELEASE_OPT_LEVEL=2 cargo build --release -p coordinode-server
```

Compare the same workload, features, hardware, throughput and tail latency
before selecting an override. O3 does not guarantee a faster result than O2;
see the [Cargo profile reference](https://doc.rust-lang.org/cargo/reference/profiles.html).
Environment variables, Cargo configuration and `RUSTFLAGS` can override
build settings, so record them with benchmark results. Do not ship a binary
built with `target-cpu=native` to machines whose instruction sets differ;
portable builds preserve runtime CPU detection.

## Start the Server

For development on this machine, every caller trusted and every port on
loopback:

```bash
coordinode serve --data /var/lib/coordinode --addr 127.0.0.1:7080 \
  --rest-addr 127.0.0.1:7081 --ops-addr 127.0.0.1:7084 --client-access trusted
```

The server starts only once you choose who its clients act as
(`--client-access`, or `client_access` in the config file). A server other
networks reach runs `principals`, with client TLS and client certificates or
API keys, from a config file (see [Client access](configuration.md#client-access)).

Key flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--addr` | `[::]:7080` | gRPC listen address |
| `--ops-addr` | `[::]:7084` | Health + metrics endpoint |
| `--data` | `./data` | Data directory |
| `--client-access` | (none: required) | `principals` or `trusted`; see [Client access](configuration.md#client-access) |
| `--peers` | (none) | Peer addresses for cluster mode; the node then needs a [node identity](configuration.md#node-identity) |

See [Configuration](/guide/configuration) for the full flag and environment reference, the packaged config file, and the open-file-descriptor limit.

The binary exposes **gRPC only** on port 7080. For REST/JSON, run [structured-proxy](https://github.com/structured-world/structured-proxy) in front of it (see `docker-compose.yml` for a reference setup).

## Verify

```bash
curl http://localhost:7084/health
# → {"status":"serving"}
```

## Compact After a Bulk Import

After loading a large dataset, run an offline compaction to collapse the
accumulated merge operands (adjacency lists, counters) into single values.
This keeps traversal reads fast. The server must be stopped first.

```bash
coordinode compact --data /var/lib/coordinode
```

## systemd Service (Linux)

```ini
[Unit]
Description=CoordiNode graph database
After=network.target

[Service]
# The config file sets client_access (required before the first start).
ExecStart=/usr/local/bin/coordinode serve --config /etc/coordinode/coordinode.conf
Restart=on-failure
User=coordinode

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now coordinode
```

## Next Step

See [Quick Start](../QUICKSTART) to seed data and run your first hybrid query.
