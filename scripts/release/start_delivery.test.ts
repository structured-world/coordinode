// Running the publication again continues the delivery already started and
// never starts a second one on a list it could not read.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "start_delivery.sh");

/**
 * Run the script with a `gh` that answers `run list` with `list` (or fails
 * when `list` is null) and records every other call; the calls it recorded
 * and the script's exit status.
 */
function deliver(list: string | null): { status: number | null; calls: string[] } {
  const dir = mkdtempSync(join(tmpdir(), "start-delivery-"));
  const log = join(dir, "calls");
  const gh = join(dir, "gh");
  writeFileSync(
    gh,
    `#!/usr/bin/env bash
if [ "$1 $2" = "run list" ]; then
  ${list === null ? 'echo "HTTP 502: Bad Gateway" >&2; exit 1' : `printf '%s' '${list}'; exit 0`}
fi
echo "$*" >> "${log}"
`,
  );
  chmodSync(gh, 0o755);
  const run = spawnSync("bash", [SCRIPT, "v0.17.0"], {
    env: { ...process.env, PATH: `${dir}:${process.env.PATH}`, GITHUB_REPOSITORY: "o/r" },
    encoding: "utf8",
  });
  const calls = existsSync(log) ? readFileSync(log, "utf8").trim().split("\n") : [];
  return { status: run.status, calls };
}

test("a list that cannot be read fails the step and starts nothing", () => {
  assert.deepEqual(deliver(null), { status: 1, calls: [] });
});

test("with no run on the tag the delivery starts once", () => {
  assert.deepEqual(deliver("[]"), {
    status: 0,
    calls: ["workflow run release.yml --repo o/r --ref v0.17.0"],
  });
});

test("a failed delivery runs only its failed jobs again", () => {
  const failed = JSON.stringify([{ databaseId: 42, status: "completed", conclusion: "failure" }]);
  assert.deepEqual(deliver(failed), { status: 0, calls: ["run rerun 42 --repo o/r --failed"] });
});

test("a delivery running or done is left alone", () => {
  for (const run of [
    { databaseId: 7, status: "in_progress", conclusion: "" },
    { databaseId: 7, status: "completed", conclusion: "success" },
  ]) {
    assert.deepEqual(deliver(JSON.stringify([run])), { status: 0, calls: [] });
  }
});
