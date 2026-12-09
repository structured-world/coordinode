// Convert VDBBench result files into bench reports.
//
// VDBBench writes one JSON per task at
// vectordb_bench/results/CoordiNode/result_<date>_<task>_coordinode.json
// with the full metric set (serial QPS, recall, latencies, the concurrency
// sweep). Each becomes one report:
//
//   <out-dir>/vector/<dataset>/<sha>-coordinode-vdbbench-<YYYYMMDD-HHMMSS>.json
//
//   node scripts/vdbbench-to-json.ts --src <file or dir> --sha <sha>
//        --coordinode-repo <dir> --out-dir <dir> [--version <label>]

import { mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { parseArgs } from "node:util";
import { fileStamp, git, hardwareFingerprint } from "./lib/bench-report.ts";

// VDBBench's CaseType value -> [dim, n_train, dataset name]; the case table
// of vectordb_bench/backend/cases.py.
const CASE_TABLE: Record<number, [number, number, string]> = {
  50: [1536, 50_000, "openai-1536-50K"],
  10: [1536, 500_000, "openai-1536-500K"],
  11: [1536, 5_000_000, "openai-1536-5M"],
  5: [768, 1_000_000, "cohere-768-1M"],
  4: [768, 10_000_000, "cohere-768-10M"],
  3: [768, 100_000_000, "cohere-768-100M"],
  17: [1024, 1_000_000, "bioasq-1024-1M"],
  20: [1024, 10_000_000, "bioasq-1024-10M"],
};

const { values: args } = parseArgs({
  options: {
    src: { type: "string" },
    sha: { type: "string" },
    "coordinode-repo": { type: "string" },
    version: { type: "string", default: "HEAD" },
    "out-dir": { type: "string" },
  },
});

function required(name: string, v: string | undefined): string {
  if (v === undefined) throw new Error(`--${name} is required`);
  return v;
}

const src = required("src", args.src);
const sha = required("sha", args.sha);
const repo = required("coordinode-repo", args["coordinode-repo"]);
const outDir = required("out-dir", args["out-dir"]);

type Json = Record<string, unknown>;

function obj(v: unknown, what: string): Json {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error(`${what}: not an object`);
  return v as Json;
}

function num(v: unknown, fallback: number): number {
  return typeof v === "number" ? v : fallback;
}

function numList(v: unknown): number[] {
  return Array.isArray(v) ? v.map((x) => num(x, 0)) : [];
}

let commitDate = "";
try {
  commitDate = git(repo, "log", "-1", "--format=%cI", sha);
} catch {
  // A commit the checkout does not hold leaves the date empty.
}
const hardware = hardwareFingerprint();

function convert(path: string): string {
  const raw = obj(JSON.parse(readFileSync(path, "utf8")), path);
  const results = raw.results;
  if (!Array.isArray(results) || results.length === 0) throw new Error(`${path}: no results array`);
  const result = obj(results[0], `${path}: results[0]`);
  const metrics = obj(result.metrics, `${path}: metrics`);
  const taskConfig = obj(result.task_config, `${path}: task_config`);
  const caseConfig = obj(taskConfig.case_config, `${path}: case_config`);
  const dbCase = obj(taskConfig.db_case_config, `${path}: db_case_config`);
  const caseId = num(caseConfig.case_id, -1);
  const known = CASE_TABLE[caseId];
  if (known === undefined) {
    throw new Error(`${path}: unknown VDBBench case_id=${caseId}; add it to CASE_TABLE`);
  }
  const [dim, nTrain, datasetName] = known;

  // VDBBench stamps the run in epoch seconds.
  const epoch = raw.timestamp;
  const when = typeof epoch === "number" ? new Date(epoch * 1000) : new Date();

  // The concurrency lists are aligned: entry i of each belongs to the
  // i-th worker count.
  const workers = numList(metrics.conc_num_list);
  const qps = numList(metrics.conc_qps_list);
  const p99 = numList(metrics.conc_latency_p99_list);
  const p95 = numList(metrics.conc_latency_p95_list);
  const avg = numList(metrics.conc_latency_avg_list);
  const n = Math.min(workers.length, qps.length, p99.length, p95.length, avg.length);
  const concurrentSweep = Array.from({ length: n }, (_, i) => ({
    workers: Math.trunc(workers[i] ?? 0),
    qps: qps[i] ?? 0,
    latency_us_p99: (p99[i] ?? 0) * 1e6,
    latency_us_p95: (p95[i] ?? 0) * 1e6,
    latency_us_avg: (avg[i] ?? 0) * 1e6,
  }));

  const report = {
    schema_version: 1,
    timestamp: when.toISOString(),
    git: { sha, sha_short: sha.slice(0, 7), branch: "main", dirty: false, commit_date: commitDate },
    hardware,
    modality: "vector",
    benchmark: "vdbbench",
    dataset: datasetName,
    subject: "coordinode",
    codec: "none",
    version: args.version,
    metrics: {
      dataset_dim: dim,
      dataset_n_train: nTrain,
      k: Math.trunc(num(caseConfig.k, 100)),
      hnsw_m: Math.trunc(num(dbCase.M, 0)),
      hnsw_ef_construction: Math.trunc(num(dbCase.ef_construction, 0)),
      build_secs: num(metrics.insert_duration, 0),
      recall_at_k: num(metrics.recall, 0),
      ndcg: num(metrics.ndcg, 0),
      qps: num(metrics.qps, 0),
      latency_us_p99: num(metrics.serial_latency_p99, 0) * 1e6,
      latency_us_p95: num(metrics.serial_latency_p95, 0) * 1e6,
      concurrent_sweep: concurrentSweep,
    },
  };

  const dir = join(outDir, "vector", datasetName);
  mkdirSync(dir, { recursive: true });
  const dst = join(dir, `${sha.slice(0, 7)}-coordinode-vdbbench-${fileStamp(when)}.json`);
  writeFileSync(dst, JSON.stringify(report, null, 2));
  return dst;
}

const sources = statSync(src).isDirectory()
  ? readdirSync(src)
      .filter((f) => f.startsWith("result_") && f.endsWith("_coordinode.json"))
      .sort()
      .map((f) => join(src, f))
  : [src];
if (sources.length === 0) {
  console.error("no VDBBench results found");
  process.exit(1);
}
for (const s of sources) console.log(`  wrote ${relative(outDir, convert(s))}`);
console.log(`\nTotal: ${sources.length} bench report(s)`);
