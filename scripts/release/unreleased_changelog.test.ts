// A release candidate's changelog covers everything since the last release,
// once: entries of versions that never shipped are folded back, released ones
// stay as they are.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { main, newestRelease, withoutUnreleased } from "./unreleased_changelog.ts";

const CHANGELOG = `# Changelog

## v0.17.0 - 2026-12-20

### Fixed

- a candidate whose publication did not complete

## v0.16.0 - 2026-12-20

### Added

- a version that never shipped

## v0.14.0 - 2026-12-13

### Added

- the last release
`;

test("the newest release tag decides, by version precedence and not by name", () => {
  assert.equal(newestRelease(["v0.9.0", "v0.14.0", "v0.10.1", "v0.1.0-alpha.1", "coordinode-x-v9.0.0"]), "0.14.0");
  assert.equal(newestRelease([]), null);
});

test("sections above the last release go, the released ones and the preamble stay", () => {
  assert.equal(
    withoutUnreleased(CHANGELOG, "0.14.0"),
    `# Changelog

## v0.14.0 - 2026-12-13

### Added

- the last release
`,
  );
});

test("a changelog with nothing unreleased is left byte for byte", () => {
  const released = withoutUnreleased(CHANGELOG, "0.17.0");
  assert.equal(released, CHANGELOG);
});

test("before any release every version section is unreleased", () => {
  assert.equal(withoutUnreleased(CHANGELOG, null), "# Changelog\n");
});

test("the checkout's tracked changelogs are folded against its release tags", () => {
  const root = mkdtempSync(join(tmpdir(), "unreleased-changelog-"));
  const git = (...args: string[]) =>
    execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", ...args], { cwd: root, stdio: "pipe" });
  git("init", "-q");
  mkdirSync(join(root, "crates", "lib"), { recursive: true });
  writeFileSync(join(root, "CHANGELOG.md"), CHANGELOG);
  writeFileSync(join(root, "crates", "lib", "CHANGELOG.md"), CHANGELOG);
  git("add", ".");
  git("commit", "-q", "-m", "init");
  git("tag", "v0.14.0");
  // Untracked: not a changelog of the repository.
  mkdirSync(join(root, "scratch"));
  writeFileSync(join(root, "scratch", "CHANGELOG.md"), CHANGELOG);

  main(["--checkout", root]);

  for (const file of ["CHANGELOG.md", join("crates", "lib", "CHANGELOG.md")]) {
    assert.doesNotMatch(readFileSync(join(root, file), "utf8"), /v0\.1[67]\.0/, file);
  }
  assert.equal(readFileSync(join(root, "scratch", "CHANGELOG.md"), "utf8"), CHANGELOG);
});
