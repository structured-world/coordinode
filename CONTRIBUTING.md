# Contributing to CoordiNode

We welcome contributions from everyone. This document explains how to get involved.

## Ways to Contribute

- **Bug reports** — found something broken? [Open an issue](https://github.com/structured-world/coordinode/issues/new?template=bug_report.yml)
- **Feature requests** — have an idea? [Suggest it](https://github.com/structured-world/coordinode/issues/new?template=feature_request.yml)
- **Code** — fix a bug or implement a feature (see below)
- **Documentation** — improve docs, fix typos, add examples

## Development Setup

```bash
# Clone
git clone https://github.com/structured-world/coordinode.git
cd coordinode

# Build
cargo build

# Run the common gate: the short scenarios of critical behaviour every pull
# request and every push to main runs (the same selection CI runs, so local
# builds reuse its artefacts).
cargo nextest run --workspace --all-features
cargo test --doc --all-features

# Run what only the release PR runs on its own: every case the common gate
# leaves out (cluster schemes with partitions and churn, process kills, power
# cuts and journal replay, stress and large recall sweeps). The cluster
# schemes time Raft elections; the generous timeouts keep them from electing
# spuriously on a busy machine.
COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS=1 cargo nextest run --workspace --all-features \
  --ignore-default-filter -E 'not default()'

# Or one part of it, to reproduce a failure or check a change to it:
COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS=1 cargo nextest run -P cluster --workspace --all-features
cargo nextest run -P slow --workspace --all-features
cargo nextest run --workspace --all-features --ignore-default-filter -E 'test(=<name>)'

# Run with Clippy (must pass with zero warnings)
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

Requires stable Rust (`rust-toolchain.toml` selects the stable channel) and
[cargo-nextest](https://nexte.st).

**After adding, removing or changing a dependency**, regenerate the
workspace-hack crate and commit the result; CI fails when it is stale:

```bash
cargo install cargo-hakari --locked   # once
cargo hakari generate
cargo hakari manage-deps
```

`crates/coordinode-workspace-hack` pins the features of third-party
dependencies so that building one crate (`-p`) and building the workspace
compile the same artefacts instead of a second copy of each.

The hack crate also pins versions, so moving a dependency to a
semver-incompatible release (any new `0.0.x`, for one) cannot go through
`cargo update` alone. Empty the hack first, update, then regenerate:

```bash
cargo hakari disable
cargo update -p <crate>@<old version> --precise <new version>
cargo hakari generate
```

**After changing the Cypher grammar** (`crates/coordinode-query/src/cypher/cypher.pest`),
regenerate its parser and commit the result; CI fails while the two disagree:

```bash
cargo run --manifest-path tools/pest-codegen/Cargo.toml
```

The parser is generated ahead of time so that a build compiles it against
pest's runtime alone, without the parser generator.

**Windows.** File locking, path handling and socket teardown differ on
Windows. To run the same gate there before pushing, point the script at a
Windows machine reachable over SSH (PowerShell as the default shell, with git,
Rust, cargo-nextest and protoc installed):

```bash
COORDINODE_WINDOWS_HOST=<ssh target> scripts/windows/check.sh
```

It ships the working tree as it is, uncommitted changes included, without
touching your index or branches, and leaves the logs in
`target/windows-check/` and nothing on the machine.

**Debugging.** The everyday `dev` profile keeps file and line information for
panics and backtraces but leaves out what a debugger needs. To step through
code, build with the `debugger` profile; it goes to `target/debugger` and does
not replace the everyday build:

```bash
cargo build --profile debugger
cargo nextest run --cargo-profile debugger -E 'test(name)'
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`feat/description` or `fix/description`)
3. Make your changes
4. Ensure all checks pass:
   - `cargo fmt -- --check` (without `--all`, which would also reformat the vendored sources under `vendor/`)
   - `cargo clippy --workspace --all-targets --all-features -- -D warnings` (zero warnings)
   - `cargo nextest run --workspace --all-features` and `cargo test --doc --all-features` (all tests pass); the release PR runs the rest of the suite, and a change to clustering, recovery or scale is worth the part of it that covers the change (see above)
   - `cargo hakari generate --diff` and `cargo hakari manage-deps --dry-run` (workspace-hack up to date)
5. Write a clear commit message following [Conventional Commits](https://www.conventionalcommits.org/)
6. Open a pull request with a description of what changed and why

## Code Style

- **Rust** — follow `rustfmt` defaults and Clippy recommendations
- `pub(crate)` by default — explicit `pub` only for public API
- `Result<T, E>` everywhere — no `unwrap()` on I/O paths
- Tests for every function — happy path + error path at minimum

## Contributor License Agreement (CLA)

CoordiNode is dual-licensed. The Community Edition is AGPL-3.0-only, and the same code base is also distributed under a commercial licence as the Enterprise Edition. For that to stay possible, a contribution has to arrive with more than "the same licence as the project": the copyright holder needs the right to distribute it under both.

Before your first pull request, you sign the Structured World [Contributor License Agreement](https://sw.foundation/cla) once at https://sw.foundation/cla; the `CLA` status on your pull requests updates by itself. One signature covers every Structured World project.

In short, the CLA says:

- You keep the copyright in your contribution; the agreement is a licence, not a transfer.
- You grant the maintainer (and any successor the agreement is assigned to) a perpetual, worldwide, non-exclusive, royalty-free, irrevocable licence to use, modify, distribute and sublicense your contribution under any terms, including AGPL-3.0-only and the commercial Enterprise Edition licence.
- You grant a patent licence covering your contribution to the same extent.
- You confirm you are entitled to make the grant: the work is yours, or your employer has authorised it.

Separately from the CLA, this project commits (see [COPYRIGHT](COPYRIGHT)) that the Community Edition is never narrowed to create the Enterprise Edition: what is published here under AGPL-3.0-only stays published, and you remain free to use, license and redistribute your own contribution however you like.

If your employer owns what you write, ask them to confirm they permit the contribution before you sign.

## Code of Conduct

Be respectful. We don't have a formal code of conduct document, but we expect professional behavior. Harassment, discrimination, and bad faith arguments are not tolerated.

## Questions?

Open a [question issue](https://github.com/structured-world/coordinode/issues/new?template=question.yml) or reach out at oss@sw.foundation.
