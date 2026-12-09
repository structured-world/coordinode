// A VDBBench result becomes one report under its case's dataset, latencies
// in microseconds and the concurrency lists zipped into the sweep; an
// unknown case is refused by name.
// Run: node --test scripts/vdbbench-to-json.test.ts

import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const HERE = dirname(fileURLToPath(import.meta.url));
const SCRIPT = join(HERE, "vdbbench-to-json.ts");
const REPO = join(HERE, "..");

function result(caseId: number): object {
  return {
    timestamp: 1_780_000_000,
    results: [
      {
        metrics: {
          insert_duration: 41.5,
          recall: 0.97,
          ndcg: 0.98,
          qps: 1200,
          serial_latency_p99: 0.004,
          serial_latency_p95: 0.003,
          conc_num_list: [1, 4],
          conc_qps_list: [300, 1100],
          conc_latency_p99_list: [0.005, 0.006],
          conc_latency_p95_list: [0.004, 0.005],
          conc_latency_avg_list: [0.003, 0.0035],
        },
        task_config: {
          case_config: { case_id: caseId, k: 100 },
          db_case_config: { M: 16, ef_construction: 200 },
        },
      },
    ],
  };
}

test("converts a result into a report under its dataset", () => {
  const root = mkdtempSync(join(tmpdir(), "vdbbench-"));
  try {
    writeFileSync(join(root, "result_20260101_abc_coordinode.json"), JSON.stringify(result(50)));
    const out = join(root, "out");
    execFileSync(
      "node",
      [SCRIPT, "--src", root, "--sha", "0123456789abcdef", "--coordinode-repo", REPO, "--out-dir", out, "--version", "v9"],
      { stdio: "pipe" },
    );
    const dir = join(out, "vector", "openai-1536-50K");
    const [file] = readdirSync(dir);
    assert.ok(file !== undefined && file.startsWith("0123456-coordinode-vdbbench-"), `report file ${file}`);
    const r = JSON.parse(readFileSync(join(dir, file), "utf8"));
    assert.equal(r.benchmark, "vdbbench");
    assert.equal(r.version, "v9");
    assert.equal(r.timestamp, new Date(1_780_000_000_000).toISOString());
    assert.equal(r.metrics.dataset_dim, 1536);
    assert.equal(r.metrics.hnsw_m, 16);
    assert.equal(r.metrics.latency_us_p99, 4000);
    assert.deepEqual(
      r.metrics.concurrent_sweep.map((p: { workers: number; qps: number; latency_us_p99: number }) => [
        p.workers,
        p.qps,
        Math.round(p.latency_us_p99),
      ]),
      [[1, 300, 5000], [4, 1100, 6000]],
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("refuses an unknown case by its id", () => {
  const root = mkdtempSync(join(tmpdir(), "vdbbench-"));
  try {
    const src = join(root, "result_x_coordinode.json");
    writeFileSync(src, JSON.stringify(result(999)));
    assert.throws(
      () =>
        execFileSync("node", [SCRIPT, "--src", src, "--sha", "abc", "--coordinode-repo", REPO, "--out-dir", root], {
          stdio: "pipe",
        }),
      /unknown VDBBench case_id=999/,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
