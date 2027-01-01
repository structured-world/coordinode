# Registry library releases

`.config/registry-packages.toml` names the registry libraries: the complete
dependency closure of each entrypoint, including optional replication. The
embedded API and the network client (`coordinode-client`) are separate roots;
the client links no engine crate, so its closure is the client alone. These
packages and the server share a version. The remaining workspace packages are
not registry libraries.

The `Embedded registry packages` workflow tests the actual archives before a PR
lands. `Release PLZ` runs on a push to main and publishes only a merged release
PR. Before uploading any package it requires successful CI, registry
qualification and HNSW verification on the final PR head, plus successful CI
and HNSW verification on the exact merge commit. The merge must have the
same Git tree as the qualified PR head, including after a squash merge.
A manual retry on main
can select the merged release PR; the workflow resolves its immutable merge
commit, verifies that it belongs to main, and requires the same source-CI
evidence. Release-PR preparation runs separately on
clean main. Publication does not use `workflow_run`, which crates.io rejects for
Trusted Publishing.

The scripts are TypeScript run by Node directly (`node scripts/release/<name>.ts`,
no compile step), with one dependency, `smol-toml`, installed by
`npm ci --prefix scripts/release`. `node --test` in `scripts/release` runs their
tests.

The changelog template in `.release-plz.toml` is tested by what release-plz
writes from it: `changelog_render.test.ts` versions a throwaway repository of a
few crates and compares the entries. A breaking entry ends with the text of its
`BREAKING CHANGE:` footer, on the same line, so the footer is written for whoever
upgrades. The test is skipped where release-plz is not installed, except in CI,
which installs it.

`pr_config.ts` derives an ignored configuration for release-PR calculation.
Before a library's first upload, it uses the existing coordinated Git baseline
with publishing disabled in that calculation only. A published library retains
its registry baseline and semantic-version checks, except when any library's
copy of the newest coordinated version is yanked: the libraries require each
other exactly, so that release cannot be built as a baseline, and the calculation
skips the API comparison for the set and says so in its log. Registry failures stop the
calculation. Upload targets come directly from the checked-in `.release-plz.toml`.
The PR configuration has no effect on publication.

When no registry baseline can be built and main still carries the version
of the withdrawn merge in `registry-packages.toml`, the PR calculation
compares against that merge's sources. Eligible changes advance the shared
minor through release-plz. This neither tags the merge nor presents it as
a published API. A manual retry cannot select that merge. Once the workspace
version advances, the override no longer applies.

`examples/embedded-quickstart` and `examples/rust-client` build from registry
packages, as an application does, so they are not workspace members and
release-plz leaves their manifests alone. `example_requirements.ts` sets each
example's requirement on every registry package to the release's caret
requirement (`0.10` for `0.10.0`), does the same for the
`coordinode-client = "…"` snippet of the client's README and guide, and brings
the lockfiles of the benchmarks and the client example to the new versions.
It does this before the PR is prepared, so each update of the release PR is
one whole revision: `release-plz update` versions a copy of the clean source
with the release PR's final configuration and baseline, the script brings
those files up in the copy, and they are left uncommitted in the checkout,
where `release-plz release-pr --allow-dirty` takes them into its commit; any
other change in the checkout stops the step. After the PR is prepared, the
script checks in a worktree of the PR's commit that it carries them at the
version the PR took; a disagreement fails the job by name and pushes nothing,
so the release PR never gets a second revision from this step. The package
check refuses a release the examples' requirements do not admit.

## Preparation and qualification

Run `prepare.ts` only in a disposable, clean checkout. It removes the workspace
feature-unification dependency, generates bindings from the pinned proto
submodule, and prepares manifests, build scripts and attribution files. Generated
bindings belong in archives, not in Git. The published build scripts copy those
bindings; they do not require protoc, a submodule or network generation.

`check_packages.ts` inspects every archive and installs them into an independent
disk-backed Rust consumer. Cargo's local registry contains the unpublished
archives and their registry dependencies; there are no path patches. Stable Rust
exercises the default and replication feature configurations. The fixture checks transactions, schema publication,
uniqueness under concurrent writers, CAS and lease-epoch fencing, rollback,
reopen, a non-idempotent increment retried after a process exits without closing
the database and again across a checkpoint and repair, a logical backup restored
into a new domain (which refuses earlier operation descriptors), and the
owned-footprint limit (typed refusal, reads, a raised limit, reopen). The
replication-enabled fixture is not a multi-member failure qualification, and
process exit is not a power-loss simulation.

The checker then builds `examples/rust-client` as published, pinned to exactly
the qualified client, with `PROTOC` naming a file that does not exist: any code
generation in the consumer's build fails it. The resolved lock must name the
qualified version from the registry with the archive's checksum, and no engine
crate. The example needs a server to run, so it is built, not run; the source
suite exercises the client against a live server. Its dependency graph gets
its own `…-client-licenses.json` and SBOM.

For each toolchain and feature set the checker records the graph Cargo resolved
for the host target and its lock: `target/<source>-<toolchain>-<features>-licenses.json`
lists every package the consumer builds (normal and build edges, never dev) with
its license expression, registry checksum and the license or notice files it
ships, and refuses a package without a license declaration;
`…-sbom.cdx.json` is the same graph as a CycloneDX 1.5 SBOM. The release job
attaches the crates.io evidence to the GitHub release of that version. A package
that ships no license file is listed with none: its attribution comes from its
declared license.

Before compiling a consumer, the checker resolves fresh allowed dependencies
for each toolchain. Unpacked archives are path-patched only for this discovery,
so unpublished versions can participate in registry resolution. Their external
dependencies are mirrored into the local registry; the actual consumer still
builds exclusively from registry archives without patches. The source lockfile
does not constrain this check, and native stack helpers stop qualification
before compilation. The source suite separately qualifies its locked graph.

The release job runs the same qualification before upload. It selects the commit
release-plz will actually publish: an ancestor release-PR head is eligible only
when its complete Git tree matches the source-CI commit. A different tree stops
publication. The preparation report records both revisions.

The workflow pins its preparation tools in `.github/actions/prepare-registry`.
For local checks, use that same environment and run the tests before
`prepare.ts` and `check_packages.ts`. The latter accepts repeated
`--consumer-toolchain` arguments. Source builds and their full test suite are
separate gates; stripping source-only tests from an archive does not replace them.

## Publication credentials and recovery

The workflow obtains a temporary credential through the official
`rust-lang/crates-io-auth-action` with `id-token: write` and passes it to
release-plz. The action revokes it when the job finishes, including on failure.
Authentication runs even when all versions were already uploaded by an earlier
attempt; reconciliation cannot silently skip checking the OIDC binding.
Provision the `crates-io` GitHub environment for main before publishing. Register
each crate's Trusted Publisher in crates.io for `structured-world/coordinode`,
workflow `coordinode-release.yml`, environment `crates-io`. CI consumes these
bindings; it never creates or changes them and has no bootstrap token path.

A previously unpublished crate requires an initial owner upload before its
publisher can be registered. Use an existing managed Cargo credential or a
short-lived crate-scoped token, outside CI. Use the exact qualified version and
prepared archive from the failed publication, verify the registry checksum,
and register its publisher in the browser. Revoke any temporary credential
created for setup. Observe crates.io's publishing limits and `Retry-After`.

To retry publication after main has advanced, dispatch `coordinode-release.yml`
on main with `release_pr` set to the original merged release PR number. This
uses the current publishing workflow with that approved source revision:

```sh
gh workflow run coordinode-release.yml --repo structured-world/coordinode \
  --ref main -f release_pr=PR_NUMBER
```

The workflow derives the commit from GitHub rather than accepting a branch or
an arbitrary SHA. It checks the existing source-suite result; do not rerun that
suite solely to retry registry authentication.

GitHub App authentication is separate: the standalone CLI reads `GIT_TOKEN`.
The publication token requests workflow write access for this repository so
the app can tag the verified revision even if workflows changed on main.
The pull request token omits that permission. The token for dispatching
packages to the distribution repository requests only contents write access.
Git tags, GitHub releases and subsequent registry versions are created only by
release-plz.

An interrupted publication can be retried only with the same qualified archives.
`registry.ts preflight` rejects an existing tag belonging to another revision,
an immutable registry version with another checksum, or a yanked version.
Successful uploads are not repeated; missing packages remain required. An old
server-only version is not a valid source revision for new library contents:
prepare a new coordinated release PR instead.

Preflight derives both release-plz configurations from `.release-plz.toml`.
The upload phase disables tags and GitHub releases because an independent
library can follow the server in publication order. After upload,
`registry.ts verify` checks every published checksum and the consumer runs again with a
fresh Cargo home against crates.io itself. Only then does release-plz create
the server tag and GitHub release with registry uploads disabled. The
workflow retains its preparation report and consumer dependency graphs as
artifacts, including failure evidence. A registered publisher or a no-op OIDC
run alone does not prove a successful OIDC publication; verify an actual release
through that path before declaring the publication flow qualified.
