// What release-plz itself writes from the checked-in changelog template: a
// breaking entry says what breaks, a merged pull request is linked once, and a
// crate without commits gets no entry.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { parse, stringify } from "smol-toml";
import type { ReleaseConfig } from "./pr_config.ts";

const SERVER = "coordinode-server";
const CRATES = [SERVER, "first", "second", "idle"];
const PULL = "https://github.com/example/product/pull";
const RELEASED = `# Changelog

## v0.1.0 - 2026-01-01

### Added

- an entry of the last release
`;

// release-plz is not an npm dependency. CI installs it, and there a missing
// one is a failure: the template would go unchecked.
const missing = spawnSync("release-plz", ["--version"]).status !== 0 && process.env.CI === undefined;

const changelogPath = (crate: string) => (crate === SERVER ? "CHANGELOG.md" : `crates/${crate}/CHANGELOG.md`);

/** The checked-in configuration over the crates of this test. */
function config(): string {
  const source = parse(
    readFileSync(join(import.meta.dirname, "../../.release-plz.toml"), "utf8"),
  ) as unknown as ReleaseConfig;
  const server = source.package.find((p) => p.name === SERVER);
  assert.ok(server);
  const shared = { version_group: server.version_group };
  return stringify({
    ...source,
    package: [
      { ...server, changelog_include: CRATES.slice(1) },
      ...CRATES.slice(1).map((name) => ({ name, ...shared })),
    ],
  });
}

test("release-plz writes what breaks and links each pull request once", { skip: missing }, () => {
  const root = mkdtempSync(join(tmpdir(), "changelog-render-"));
  try {
    const git = (...args: string[]) => execFileSync("git", args, { cwd: root, stdio: "pipe" });
    const write = (path: string, text: string) => writeFileSync(join(root, path), text);
    git("init", "-q", "-b", "main");
    git("config", "user.name", "Release Test");
    git("config", "user.email", "release@example.com");
    git("config", "commit.gpgsign", "false");
    git("remote", "add", "origin", "https://github.com/example/product.git");
    write(
      "Cargo.toml",
      '[workspace]\nmembers = ["crates/*"]\nresolver = "3"\n[workspace.package]\nversion = "0.1.0"\nedition = "2024"\n',
    );
    write(".gitignore", "/target/\n");
    write(".release-plz.toml", config());
    for (const crate of CRATES) {
      mkdirSync(join(root, "crates", crate, "src"), { recursive: true });
      write(
        `crates/${crate}/Cargo.toml`,
        `[package]\nname = "${crate}"\nversion.workspace = true\nedition.workspace = true\ndescription = "x"\nlicense = "MIT"\n`,
      );
      write(`crates/${crate}/src/lib.rs`, "");
      write(changelogPath(crate), RELEASED);
    }
    execFileSync("cargo", ["generate-lockfile", "--offline"], { cwd: root, stdio: "pipe" });
    git("add", ".");
    git("commit", "-q", "-m", "chore: release v0.1.0");
    git("tag", "v0.1.0");

    let change = 0;
    const commit = (crates: string[], ...paragraphs: string[]) => {
      change += 1;
      for (const crate of crates) write(`crates/${crate}/src/lib.rs`, `// ${change}\n`);
      git("add", ".");
      git("commit", "-q", ...paragraphs.flatMap((p) => ["-m", p]));
    };
    commit(
      ["first", "second"],
      "feat(api)!: replace the key (#11)",
      "The body of the change.",
      "BREAKING CHANGE: callers pass the new key\nand drop the old one.",
      "Closes #7",
    );
    commit(["first"], "feat!: remove the old flag (#12)");
    commit(["second"], "fix: keep the order (#13)");
    commit(["second"], "fix(store): close the file");
    commit([SERVER], "perf: start faster", "BREAKING CHANGE: the cache directory moves.");

    execFileSync("release-plz", ["update", "--forge", "github", "--config", ".release-plz.toml"], {
      cwd: root,
      stdio: ["ignore", "inherit", "inherit"],
    });

    const key = `- *(api)* [**breaking**] replace the key ([#11](${PULL}/11)): callers pass the new key and drop the old one.`;
    const flag = `- [**breaking**] remove the old flag ([#12](${PULL}/12))`;
    const order = `- keep the order ([#13](${PULL}/13))`;
    const file = "- *(store)* close the file";
    const start = "- [**breaking**] start faster: the cache directory moves.";
    const expected: Record<string, string[]> = {
      [SERVER]: [key, flag, order, file, start],
      first: [key, flag],
      second: [key, order, file],
      idle: [],
    };
    for (const crate of CRATES) {
      const text = readFileSync(join(root, changelogPath(crate)), "utf8");
      // An entry is one line: everything but headings and blank lines is
      // compared. Order within a group is release-plz's own.
      const entries = text.split("\n").filter((line) => line !== "" && !line.startsWith("#"));
      assert.deepEqual(entries.sort(), [...expected[crate], "- an entry of the last release"].sort(), `${crate}:\n${text}`);
    }
    assert.match(
      readFileSync(join(root, "CHANGELOG.md"), "utf8"),
      /^## v0\.2\.0 - \d{4}-\d{2}-\d{2}$/m,
      "the heading the release notes are found by",
    );
    // The crate without commits takes the shared version all the same.
    assert.match(readFileSync(join(root, "Cargo.toml"), "utf8"), /version = "0\.2\.0"/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
