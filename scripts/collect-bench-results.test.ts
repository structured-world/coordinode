// Two cells of one run writing one report name both reach publication, the
// release matrix is checked whole, and a run with no results publishes none.
// Run: node --test scripts/collect-bench-results.test.ts

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

import { RELEASE_CELLS, collect, releaseGaps } from "./collect-bench-results.ts";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "collect-bench-results.ts");
const SHA = "0123456789abcdef0123456789abcdef01234567";

/** An artifact of `cell` holding `names` under vector/<dataset>/. */
function artifact(root: string, cell: string, dataset: string, names: string[]): void {
  const dir = join(root, `bench-${SHA}-${cell}`, "vector", dataset);
  mkdirSync(dir, { recursive: true });
  for (const name of names) {
    writeFileSync(join(dir, name), JSON.stringify({ schema_version: 1, cell, name }));
  }
}

/** The whole release matrix, every cell writing the same report names. */
function releaseRun(root: string): void {
  for (const threads of [1, 4]) {
    artifact(root, `vector-sift-t${threads}-s1`, "sift-128-euclidean", [
      `${SHA}-coordinode-M16-1780000000.json`,
      `${SHA}-coordinode-M24-1780000000.json`,
    ]);
    artifact(root, `vector-glove-t${threads}-s1`, "glove-100-angular", [
      `${SHA}-coordinode-M16-1780000000.json`,
    ]);
  }
}

test("two cells writing one name both stay", () => {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  const [downloaded, out] = [join(work, "downloaded"), join(work, "out")];
  const name = `${SHA}-coordinode-M16-1780000000.json`;
  artifact(downloaded, "vector-sift-t1-s1", "sift-128-euclidean", [name]);
  artifact(downloaded, "vector-sift-t4-s1", "sift-128-euclidean", [name]);

  const kept = collect(downloaded, out, SHA);

  assert.deepEqual(Object.fromEntries(kept), { "vector-sift-t1-s1": 1, "vector-sift-t4-s1": 1 });
  assert.deepEqual(readdirSync(join(out, "vector", "sift-128-euclidean")).sort(), [
    `${SHA}-coordinode-M16-1780000000--vector-sift-t1-s1.json`,
    `${SHA}-coordinode-M16-1780000000--vector-sift-t4-s1.json`,
  ]);
});

test("the whole release matrix keeps all six results", () => {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  const [downloaded, out] = [join(work, "downloaded"), join(work, "out")];
  releaseRun(downloaded);

  const kept = collect(downloaded, out, SHA);

  assert.deepEqual(releaseGaps(kept), []);
  assert.equal([...kept.values()].reduce((a, b) => a + b, 0), 6);
  assert.equal(
    Object.values(RELEASE_CELLS).reduce((a, b) => a + b, 0),
    6,
    "sift M16 and M24 and glove M16, at one and four threads",
  );
});

test("a release run missing a cell or a result is refused", () => {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  const [downloaded, out] = [join(work, "downloaded"), join(work, "out")];
  artifact(downloaded, "vector-sift-t1-s1", "sift-128-euclidean", [`${SHA}-a.json`]);
  artifact(downloaded, "vector-glove-t1-s1", "glove-100-angular", [`${SHA}-b.json`]);

  const kept = collect(downloaded, out, SHA);

  assert.deepEqual(releaseGaps(kept).sort(), [
    "vector-glove-t4-s1: 0 of 1",
    "vector-sift-t1-s1: 1 of 2",
    "vector-sift-t4-s1: 0 of 2",
  ]);
  assert.throws(
    () => execFileSync("node", [SCRIPT, downloaded, join(work, "again"), SHA, "--release"], { stdio: "pipe" }),
    /release matrix is not whole/,
  );
});

test("a run without results publishes nothing", () => {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  mkdirSync(join(work, "downloaded"));
  assert.throws(
    () => execFileSync("node", [SCRIPT, join(work, "downloaded"), join(work, "out"), SHA], { stdio: "pipe" }),
    /held no result/,
  );
});

test("files outside a result path, or of another revision, stay out", () => {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  const [downloaded, out] = [join(work, "downloaded"), join(work, "out")];
  artifact(downloaded, "vector-sift-t1-s1", "sift-128-euclidean", [`${SHA}-a.json`]);
  writeFileSync(join(downloaded, `bench-${SHA}-vector-sift-t1-s1`, "extra.sh"), "echo");
  const stray = join(downloaded, "bench-feedfacefeedfacefeedfacefeedfacefeedface-vector-sift-t1-s1", "vector", "x");
  mkdirSync(stray, { recursive: true });
  writeFileSync(join(stray, "y.json"), "{}");

  const kept = collect(downloaded, out, SHA);

  assert.deepEqual(Object.fromEntries(kept), { "vector-sift-t1-s1": 1 });
});
