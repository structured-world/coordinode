// One report per (dataset, M), the ef_search values as its sweep, recall
// scored against the dataset's own neighbours and the operating point the
// fastest configuration at recall >= 0.95.
// Run: node --test scripts/ann-benchmarks-to-json.test.ts

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import h5wasm from "h5wasm/node";

const HERE = dirname(fileURLToPath(import.meta.url));
const SCRIPT = join(HERE, "ann-benchmarks-to-json.ts");
const REPO = join(HERE, "..");

interface Point {
  ef_search: number;
  qps: number;
  recall_at_k: number;
  latency_us_mean: number;
  latency_us_p50: number;
}

test("groups the ef sweep per M and picks the operating point", async () => {
  const root = mkdtempSync(join(tmpdir(), "annb-"));
  try {
    await h5wasm.ready;
    const ds = "sift-128-euclidean";
    mkdirSync(join(root, "data"), { recursive: true });
    // Two queries, k = 2: the exact neighbours are {0, 1} and {2, 3}.
    const data = new h5wasm.File(join(root, "data", `${ds}.hdf5`), "w");
    data.create_dataset({ name: "neighbors", data: Int32Array.from([0, 1, 9, 2, 3, 9]), shape: [2, 3], dtype: "<i" });
    data.close();

    const results = join(root, "results", ds, "2", "alg");
    mkdirSync(results, { recursive: true });
    const write = (name: string, found: number[], times: number[], build: number): void => {
      const f = new h5wasm.File(join(results, name), "w");
      f.create_dataset({ name: "neighbors", data: Int32Array.from(found), shape: [2, 2], dtype: "<i" });
      f.create_dataset({ name: "times", data: Float64Array.from(times), shape: [2], dtype: "<d" });
      f.create_attribute("build_time", build);
      f.close();
    };
    // M=16: ef 10 finds half (recall 0.5), ef 40 finds all (recall 1.0).
    write("euclidean_M_16_efConstruction_200_10.hdf5", [0, 7, 2, 7], [0.001, 0.001], 12.5);
    write("euclidean_M_16_efConstruction_200_40.hdf5", [1, 0, 3, 2], [0.002, 0.002], 12.5);
    // M=8: one point that never reaches 0.95.
    write("euclidean_M_8_efConstruction_100_20.hdf5", [0, 7, 7, 7], [0.004, 0.001], 3);

    const out = join(root, "out");
    const sha = execFileSync("git", ["-C", REPO, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
    execFileSync(
      "node",
      [SCRIPT, "--annb-root", root, "--algorithm", "alg", "--coordinode-repo", REPO, "--sha", sha,
        "--datasets", ds, "--k", "2", "--out-dir", out, "--version", "1.2.3"],
      { stdio: "pipe" },
    );

    const dir = join(out, "vector", ds);
    const files = readdirSync(dir).sort();
    assert.equal(files.length, 2);
    const byM = new Map(
      files.map((f) => {
        const r = JSON.parse(readFileSync(join(dir, f), "utf8"));
        return [r.metrics.hnsw_m as number, r];
      }),
    );

    const m16 = byM.get(16);
    assert.equal(m16.subject, "alg");
    assert.equal(m16.version, "1.2.3");
    assert.equal(m16.git.sha, sha);
    assert.equal(m16.metrics.hnsw_ef_construction, 200);
    assert.equal(m16.metrics.build_secs, 12.5);
    const sweep: Point[] = m16.metrics.sweep;
    assert.deepEqual(sweep.map((p) => [p.ef_search, p.recall_at_k, p.qps]), [[10, 0.5, 1000], [40, 1, 500]]);
    assert.equal(sweep[0]?.latency_us_mean, 1000);
    // Only ef 40 reaches 0.95, so it is the operating point.
    assert.equal(m16.metrics.recall_at_k_peak, 1);
    assert.equal(m16.metrics.qps_at_recall_peak, 500);

    const m8 = byM.get(8);
    const p: Point = m8.metrics.sweep[0];
    assert.equal(p.recall_at_k, 0.25);
    assert.equal(p.qps, 400);
    // Median of 1000 us and 4000 us, interpolated.
    assert.equal(p.latency_us_p50, 2500);
    assert.equal(m8.metrics.recall_at_k_peak, 0.25);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
