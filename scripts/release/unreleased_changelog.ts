// Fold the changelog entries of versions that never shipped back into the
// next release. A merged release PR whose publication did not complete leaves
// its `## v<version>` sections behind; release-plz takes a file that already
// names the version as done and writes nothing new into it, so the next
// candidate of that version would omit every commit since, and a later
// version would repeat what the unreleased sections already list. Removing
// those sections lets release-plz write one entry covering everything since
// the last release, the entry the release notes are taken from.
import { spawnSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { compareVersions } from "./pr_config.ts";

const HEADER = /^## v(\S+)/;
const SEMVER = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+.*)?$/;

/** The newest version among release tags `v<version>`; `null` when there is none. */
export function newestRelease(tags: string[]): string | null {
  return tags
    .filter((t) => t.startsWith("v") && SEMVER.test(t.slice(1)))
    .map((t) => t.slice(1))
    .reduce<string | null>((max, v) => (max === null || compareVersions(v, max) > 0 ? v : max), null);
}

/**
 * `text` without the sections of versions above `released`: each runs from
 * its `## v<version>` header to the next such header or the end. With no
 * release yet every version section goes.
 */
export function withoutUnreleased(text: string, released: string | null): string {
  const lines = text.split("\n");
  const kept: string[] = [];
  let dropping = false;
  for (const line of lines) {
    const header = HEADER.exec(line);
    if (header !== null && SEMVER.test(header[1])) {
      dropping = released === null || compareVersions(header[1], released) > 0;
    }
    if (!dropping) kept.push(line);
  }
  return kept.join("\n");
}

function git(root: string, args: string[]): string {
  const run = spawnSync("git", args, { cwd: root, encoding: "utf8" });
  if (run.status !== 0) throw new Error(`git ${args.join(" ")}: ${run.stderr.trim()}`);
  return run.stdout;
}

export function main(argv: string[] = process.argv.slice(2)): void {
  const { values } = parseArgs({ args: argv, options: { checkout: { type: "string" } } });
  if (values.checkout === undefined) throw new Error("--checkout is required");
  const root = resolve(values.checkout);
  const released = newestRelease(git(root, ["tag", "--list", "v*"]).split("\n").filter(Boolean));
  const files = git(root, ["ls-files", "CHANGELOG.md", "*/CHANGELOG.md"]).split("\n").filter(Boolean);
  let changed = 0;
  for (const file of files) {
    const path = join(root, file);
    const before = readFileSync(path, "utf8");
    const after = withoutUnreleased(before, released);
    if (after !== before) {
      writeFileSync(path, after);
      changed += 1;
      console.log(`${file}: entries above ${released ?? "the first release"} folded into the next release`);
    }
  }
  console.log(`${changed} of ${files.length} changelogs held unreleased entries`);
}

if (import.meta.main) main();
