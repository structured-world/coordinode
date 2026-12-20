// Two cells of one run writing one report name both reach publication; the
// release matrix is checked against what the reports themselves measured; a
// report of another revision fails; a run with no results publishes none.
// Run: node --test scripts/collect-bench-results.test.ts

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

import { RELEASE_MATRIX, collect, releaseGaps, type Measurement } from "./collect-bench-results.ts";

const HERE = dirname(fileURLToPath(import.meta.url));
const SCRIPT = join(HERE, "collect-bench-results.ts");

/**
 * The release candidate's required check, as the `Test` verdict in ci.yml
 * runs it over the run's artifacts; throws when it refuses.
 */
function requiredCheck(downloaded: string, out: string): void {
  execFileSync("node", [SCRIPT, downloaded, out, SHA, "--release"], { stdio: "pipe" });
}

test("the required Test verdict runs this check on the release candidate", () => {
  const ci = readFileSync(join(HERE, "..", ".github", "workflows", "ci.yml"), "utf8");
  const step = ci.slice(ci.indexOf("  test-result:"), ci.indexOf("  test-windows:"));
  assert.ok(step.includes("- name: Every part passed"));
  assert.ok(step.indexOf("- name: Every part passed") < step.indexOf("actions/download-artifact"));
  assert.match(step, /name: Test\n/);
  assert.match(step, /node scripts\/collect-bench-results\.ts "\$RUNNER_TEMP\/downloaded" "\$RUNNER_TEMP\/results"\s+"\$HEAD_SHA" --release/);
  assert.match(step, /pattern: bench-\$\{\{ github\.event\.pull_request\.head\.sha \}\}-\*/);
});
const SHA = "0123456789abcdef0123456789abcdef01234567";
const OLD = "feedfacefeedfacefeedfacefeedfacefeedface";
const SIFT = "sift-128-50k-euclidean";
const GLOVE = "glove-100-50k-angular";

/** A report as the vector bench writes it. */
function report(m: Measurement, sha = SHA): string {
  return JSON.stringify({
    schema_version: 1,
    git: { sha },
    modality: "vector",
    dataset: m.dataset,
    subject: "coordinode",
    metrics: {
      hnsw_m: m.m,
      quantization: m.quantization,
      search_threads: m.threads,
      n_shards: m.shards,
    },
  });
}

/** Files `name` holding `body` in the artifact of `cell`. */
function put(root: string, cell: string, dataset: string, name: string, body: string): void {
  const dir = join(root, `bench-${SHA}-${cell}`, "vector", dataset);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, name), body);
}

function at(dataset: string, m: number, threads: number): Measurement {
  return { dataset, m, quantization: "none", threads, shards: 1 };
}

/** The bench workflow's release run: every cell writes its reports. */
function releaseRun(root: string, sift = (threads: number) => [16, 24].map((m) => at(SIFT, m, threads))): void {
  for (const threads of [1, 4]) {
    // Each run of the bench stamps its own second into the name.
    sift(threads).forEach((m, i) => {
      put(root, `vector-sift-t${threads}-s1`, SIFT, `${SHA}-coordinode-M${m.m}-178000000${i}.json`, report(m));
    });
    put(root, `vector-glove-t${threads}-s1`, GLOVE, `${SHA}-coordinode-M16-1780000000.json`, report(at(GLOVE, 16, threads)));
  }
}

function dirs(): { downloaded: string; out: string; work: string } {
  const work = mkdtempSync(join(tmpdir(), "bench-collect-"));
  return { work, downloaded: join(work, "downloaded"), out: join(work, "out") };
}

test("two cells writing one name both stay", () => {
  const { downloaded, out } = dirs();
  const name = `${SHA}-coordinode-M16-1780000000.json`;
  put(downloaded, "vector-sift-t1-s1", SIFT, name, report(at(SIFT, 16, 1)));
  put(downloaded, "vector-sift-t4-s1", SIFT, name, report(at(SIFT, 16, 4)));

  const kept = collect(downloaded, out, SHA);

  assert.equal(kept.length, 2);
  assert.deepEqual(readdirSync(join(out, "vector", SIFT)).sort(), [
    `${SHA}-coordinode-M16-1780000000--vector-sift-t1-s1.json`,
    `${SHA}-coordinode-M16-1780000000--vector-sift-t4-s1.json`,
  ]);
});

test("the release run keeps all six measurements", () => {
  const { downloaded, out } = dirs();
  releaseRun(downloaded);

  const kept = collect(downloaded, out, SHA);

  assert.equal(RELEASE_MATRIX.length, 6, "sift M16 and M24 and glove M16, at one and four threads");
  assert.equal(kept.length, 6);
  assert.deepEqual(releaseGaps(kept), []);
});

test("a second M16 in place of M24 is no release run", () => {
  const { work, downloaded, out } = dirs();
  // Two files, both M16: the count of files matches, the measurements do not.
  releaseRun(downloaded, (threads) => [at(SIFT, 16, threads), at(SIFT, 16, threads)]);

  const kept = collect(downloaded, out, SHA);

  assert.equal(kept.length, 6);
  assert.deepEqual(releaseGaps(kept), [
    `${SIFT} M16 none threads=1 shards=1: 2 results, expected 1`,
    `${SIFT} M16 none threads=4 shards=1: 2 results, expected 1`,
    `${SIFT} M24 none threads=1 shards=1: 0 results, expected 1`,
    `${SIFT} M24 none threads=4 shards=1: 0 results, expected 1`,
  ]);
  assert.throws(() => requiredCheck(downloaded, join(work, "again")), /release matrix is not exact/);
});

test("the required check passes the whole release run", () => {
  const { downloaded, out } = dirs();
  releaseRun(downloaded);

  requiredCheck(downloaded, out);
});

test("a report of another revision in a rightly named artifact fails", () => {
  const { work, downloaded, out } = dirs();
  releaseRun(downloaded);
  put(downloaded, "vector-glove-t4-s1", GLOVE, `${SHA}-coordinode-M16-1780000000.json`, report(at(GLOVE, 16, 4), OLD));

  assert.throws(() => collect(downloaded, out, SHA), new RegExp(`measured ${OLD}, not ${SHA}`));
  assert.throws(() => requiredCheck(downloaded, join(work, "again")), new RegExp(`measured ${OLD}`));
});

test("a report filed under another dataset fails", () => {
  const { downloaded, out } = dirs();
  put(downloaded, "vector-sift-t1-s1", SIFT, `${SHA}-a.json`, report(at(GLOVE, 16, 1)));

  assert.throws(() => collect(downloaded, out, SHA), /filed under/);
});

test("a run without results publishes nothing", () => {
  const { work, downloaded, out } = dirs();
  mkdirSync(downloaded);
  assert.throws(
    () => execFileSync("node", [SCRIPT, downloaded, out, SHA], { stdio: "pipe" }),
    /held no result/,
  );
  assert.deepEqual(readdirSync(work), ["downloaded"]);
});

test("the output must start empty", () => {
  const { downloaded, out } = dirs();
  put(downloaded, "vector-sift-t1-s1", SIFT, `${SHA}-a.json`, report(at(SIFT, 16, 1)));
  mkdirSync(out);
  writeFileSync(join(out, "README.md"), "tracked");

  assert.throws(() => collect(downloaded, out, SHA), /is not empty/);
});

test("files outside a result path, or artifacts of another revision, stay out", () => {
  const { downloaded, out } = dirs();
  put(downloaded, "vector-sift-t1-s1", SIFT, `${SHA}-a.json`, report(at(SIFT, 16, 1)));
  writeFileSync(join(downloaded, `bench-${SHA}-vector-sift-t1-s1`, "extra.sh"), "echo");
  const stray = join(downloaded, `bench-${OLD}-vector-sift-t1-s1`, "vector", SIFT);
  mkdirSync(stray, { recursive: true });
  writeFileSync(join(stray, "y.json"), report(at(SIFT, 16, 1), OLD));

  const kept = collect(downloaded, out, SHA);

  assert.equal(kept.length, 1);
});
