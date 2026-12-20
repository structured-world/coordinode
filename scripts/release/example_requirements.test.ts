// The release PR carries the builds outside the workspace up to the release.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { describe, test } from "node:test";
import { admits } from "./check_packages.ts";
import {
  copyInto,
  dirtyPaths,
  refreshLock,
  releaseBranch,
  requirementFor,
  updateExampleLinks,
  updateManifest,
  updateSnippets,
} from "./example_requirements.ts";

const MANIFEST =
  '[package]\nname = "quickstart"\n\n[workspace]\n\n' +
  '[dependencies]\ncoordinode-embed = "0.9"\ncoordinode-core = "0.9"\ntempfile = "3"\n';
const NAMES = new Set(["coordinode-embed", "coordinode-core"]);

describe("requirement", () => {
  test("the requirement admits the release and no breaking one", () => {
    for (const [version, wanted] of [
      ["0.10.0", "0.10"],
      ["0.9.3", "0.9"],
      ["1.4.2", "1.4"],
      ["0.11.0-rc.1", "0.11"],
    ]) {
      assert.equal(requirementFor(version), wanted);
      assert.equal(admits(wanted, version), true);
    }
  });

  test("registry requirements move and nothing else changes", () => {
    // The example the release qualifies is the one in the PR: after the update
    // the release's own check admits the version.
    const updated = updateManifest(MANIFEST, NAMES, "0.10.0");
    assert.equal(updated, MANIFEST.replaceAll('"0.9"', '"0.10"'));
    assert.ok(updated.includes('tempfile = "3"'));
  });

  test("an example already on the release is left as it is", () => {
    const current = MANIFEST.replaceAll('"0.9"', '"0.10"');
    assert.equal(updateManifest(current, NAMES, "0.10.4"), current);
  });

  test("a requirement in table form is refused, not guessed", () => {
    const manifest = '[dependencies]\ncoordinode-embed = { version = "0.9" }\n';
    assert.throws(() => updateManifest(manifest, NAMES, "0.10.0"), /plain version requirement/);
  });

  test("the installation snippets move with the release", () => {
    // The READMEs, guides and rustdoc tell an application which version to
    // depend on; left behind, they would install the previous release.
    const doc = 'Install:\n\n```toml\ncoordinode-client = "0.9"\ntokio = { version = "1" }\n```\n';
    const client = new Set(["coordinode-client"]);
    assert.equal(updateSnippets(doc, client, "0.10.0", "README.md"), doc.replace('"0.9"', '"0.10"'));
    assert.throws(() => updateSnippets("no snippet here\n", client, "0.10.0", "README.md"), /README\.md: no/);
  });

  test("links into the examples point at the release's own tag", () => {
    // Followed from a release's documentation, a link on main reaches an
    // example already requiring a later, unpublished version.
    const doc = [
      "[app](https://github.com/structured-world/coordinode/tree/main/examples/rust-client).",
      "[watch](https://github.com/structured-world/coordinode/tree/main/examples/rust-client/src/bin/watch.rs)",
      "[old](https://github.com/structured-world/coordinode/blob/v0.14.0/examples/embedded-quickstart)",
      "[guide](https://github.com/structured-world/coordinode/blob/main/docs/sdk/rust.md)",
      "[license](https://github.com/structured-world/coordinode/blob/main/LICENSE)",
    ].join("\n");
    assert.equal(
      updateExampleLinks(doc, "0.17.1", "rust.md"),
      [
        "[app](https://github.com/structured-world/coordinode/tree/v0.17.1/examples/rust-client).",
        "[watch](https://github.com/structured-world/coordinode/blob/v0.17.1/examples/rust-client/src/bin/watch.rs)",
        "[old](https://github.com/structured-world/coordinode/tree/v0.17.1/examples/embedded-quickstart)",
        // The client's guide installs the same release as its example.
        "[guide](https://github.com/structured-world/coordinode/blob/v0.17.1/docs/sdk/rust.md)",
        // Anything else stays where it points.
        "[license](https://github.com/structured-world/coordinode/blob/main/LICENSE)",
      ].join("\n"),
    );
    assert.throws(() => updateExampleLinks("no links\n", "0.17.1", "rust.md"), /rust\.md: no link/);
  });

  test("every form a snippet states a registry package in moves, and nothing else", () => {
    const doc = [
      "//! coordinode-embed = \"0.5\"",
      "//! add `coordinode-core = \"0.9\"` to read values",
      '  coordinode-embed = { version = "0.9", default-features = false }',
      'my-coordinode-embed = "0.9"',
      'coordinode-embed-extra = "0.9"',
      'serde = "1"',
    ].join("\n");
    assert.equal(
      updateSnippets(doc, NAMES, "0.17.0", "lib.rs"),
      [
        "//! coordinode-embed = \"0.17\"",
        "//! add `coordinode-core = \"0.17\"` to read values",
        '  coordinode-embed = { version = "0.17", default-features = false }',
        'my-coordinode-embed = "0.9"',
        'coordinode-embed-extra = "0.9"',
        'serde = "1"',
      ].join("\n"),
    );
  });
});

describe("path lock", () => {
  // A standalone workspace locked on a path crate builds `--locked` again once
  // the release bumped that crate.
  const write = (root: string, path: string, text: string) => {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), text);
  };
  const lockedBuild = (root: string) =>
    spawnSync(
      "cargo",
      ["tree", "--quiet", "--locked", "--offline", "--depth", "0", "--manifest-path", join(root, "bench/Cargo.toml")],
      { encoding: "utf8" },
    ).status;

  test("a bumped path crate is recorded in the lock", () => {
    const root = mkdtempSync(join(tmpdir(), "coordinode-release-test-"));
    try {
      const crate = (version: string) => `[package]\nname = "lib"\nversion = "${version}"\nedition = "2024"\n`;
      write(root, "lib/Cargo.toml", crate("0.1.0"));
      write(root, "lib/src/lib.rs", "");
      write(
        root,
        "bench/Cargo.toml",
        '[workspace]\n\n[package]\nname = "bench"\nversion = "0.1.0"\n' +
          'edition = "2024"\n\n[dependencies]\nlib = { path = "../lib" }\n',
      );
      write(root, "bench/src/main.rs", "fn main() {}\n");
      // The committed lock, on the version before the release.
      execFileSync("cargo", ["generate-lockfile", "--offline", "--manifest-path", join(root, "bench/Cargo.toml")]);
      assert.equal(lockedBuild(root), 0);
      assert.equal(refreshLock(root, "bench"), false, "a lock that matches stays");

      // The release bumps the crate: the committed lock no longer builds.
      write(root, "lib/Cargo.toml", crate("0.2.0"));
      assert.notEqual(lockedBuild(root), 0);

      assert.equal(refreshLock(root, "bench"), true);
      assert.ok(readFileSync(join(root, "bench/Cargo.lock"), "utf8").includes('name = "lib"\nversion = "0.2.0"'));
      assert.equal(lockedBuild(root), 0);
      assert.equal(refreshLock(root, "bench"), false, "nothing left to bring");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  test("a crate patched in over its registry package is recorded under the patch", () => {
    // The client example takes the client by registry version and CI builds it
    // `--locked` with the source patched in. The release bumps both the crate
    // and the example's requirement; a lock left on the previous version
    // refuses the build, as it did on a release PR.
    const root = mkdtempSync(join(tmpdir(), "coordinode-release-test-"));
    const offline = process.env.CARGO_NET_OFFLINE;
    process.env.CARGO_NET_OFFLINE = "true";
    try {
      const crate = (version: string) => `[package]\nname = "lib"\nversion = "${version}"\nedition = "2024"\n`;
      const example = (requirement: string) =>
        '[workspace]\n\n[package]\nname = "example"\nversion = "0.1.0"\n' +
        `edition = "2024"\n\n[dependencies]\nlib = "${requirement}"\n`;
      const patch = { name: "lib", path: "lib" };
      const patchConfig = `patch.crates-io.lib.path='${join(root, "lib")}'`;
      const lockedBuild = () =>
        spawnSync(
          "cargo",
          [
            "tree",
            "--quiet",
            "--locked",
            "--offline",
            "--depth",
            "0",
            "--manifest-path",
            join(root, "example/Cargo.toml"),
            "--config",
            patchConfig,
          ],
          { encoding: "utf8" },
        ).status;
      write(root, "lib/Cargo.toml", crate("0.1.0"));
      write(root, "lib/src/lib.rs", "");
      write(root, "example/Cargo.toml", example("0.1"));
      write(root, "example/src/main.rs", "fn main() {}\n");
      execFileSync("cargo", [
        "generate-lockfile",
        "--offline",
        "--manifest-path",
        join(root, "example/Cargo.toml"),
        "--config",
        patchConfig,
      ]);
      assert.equal(lockedBuild(), 0);
      assert.equal(refreshLock(root, "example", patch), false, "a lock that matches stays");

      // The release: the crate and the example's requirement move together.
      write(root, "lib/Cargo.toml", crate("0.2.0"));
      write(root, "example/Cargo.toml", example("0.2"));
      assert.notEqual(lockedBuild(), 0);

      assert.equal(refreshLock(root, "example", patch), true);
      assert.ok(readFileSync(join(root, "example/Cargo.lock"), "utf8").includes('name = "lib"\nversion = "0.2.0"'));
      assert.equal(lockedBuild(), 0);
      assert.equal(refreshLock(root, "example", patch), false, "nothing left to bring");
    } finally {
      if (offline === undefined) delete process.env.CARGO_NET_OFFLINE;
      else process.env.CARGO_NET_OFFLINE = offline;
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("preparation before the release PR", () => {
  // The release PR takes every uncommitted change of the checkout, so the
  // files brought up in the versioned copy are the only changes it may hold.
  const repo = () => {
    const root = mkdtempSync(join(tmpdir(), "coordinode-release-test-"));
    execFileSync("git", ["init", "--quiet", root]);
    writeFileSync(join(root, ".gitignore"), "/target/\n");
    mkdirSync(join(root, "examples"));
    writeFileSync(join(root, "examples/Cargo.toml"), 'lib = "0.1"\n');
    writeFileSync(join(root, "README.md"), "readme\n");
    execFileSync("git", ["add", "."], { cwd: root });
    execFileSync(
      "git",
      ["-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--quiet", "-m", "base"],
      { cwd: root },
    );
    return root;
  };

  test("the prepared files reach the checkout and nothing else changes", () => {
    const [checkout, copy] = [repo(), repo()];
    try {
      writeFileSync(join(copy, "examples/Cargo.toml"), 'lib = "0.2"\n');
      writeFileSync(join(copy, "README.md"), "changed in the copy only\n");
      assert.deepEqual(dirtyPaths(checkout), [], "a clean checkout");
      copyInto(copy, checkout, ["examples/Cargo.toml"]);
      assert.equal(readFileSync(join(checkout, "examples/Cargo.toml"), "utf8"), 'lib = "0.2"\n');
      assert.equal(readFileSync(join(checkout, "README.md"), "utf8"), "readme\n", "only the listed files move");
      assert.deepEqual(dirtyPaths(checkout), ["examples/Cargo.toml"]);
    } finally {
      rmSync(checkout, { recursive: true, force: true });
      rmSync(copy, { recursive: true, force: true });
    }
  });

  test("an untracked file is a change, an ignored one is not", () => {
    // An untracked file left by an earlier step would be committed into the
    // release PR; build output under an ignored directory would not.
    const root = repo();
    try {
      mkdirSync(join(root, "target"));
      writeFileSync(join(root, "target/release-pr.json"), "{}\n");
      assert.deepEqual(dirtyPaths(root), []);
      writeFileSync(join(root, "stray.txt"), "left behind\n");
      assert.deepEqual(dirtyPaths(root), ["stray.txt"]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("release PR", () => {
  test("the branch comes from release-plz output", () => {
    const output = '{"prs":[{"head_branch":"release-plz-2026-10-25","number":80}]}';
    assert.equal(releaseBranch(output), "release-plz-2026-10-25");
  });

  test("no release PR means nothing to update", () => {
    assert.equal(releaseBranch('{"prs":[]}'), null);
    assert.equal(releaseBranch(""), null);
  });
});
