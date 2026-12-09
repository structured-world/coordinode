// Flatten ann-benchmarks HDF5 results into bench reports.
//
// ann-benchmarks writes one HDF5 per (algorithm, dataset, M,
// ef_construction, ef_search). This groups them into one report per
// (dataset, M), the ef_search values collapsed into the `sweep` array:
//
//   <out-dir>/vector/<dataset>/<sha>-<subject>-M<m>-<YYYYMMDD-HHMMSS>.json
//
//   node scripts/ann-benchmarks-to-json.ts --annb-root <dir> --algorithm <name>
//        --coordinode-repo <dir> --datasets a,b --out-dir <dir> --version <v>
//        [--subject <name>] [--sha <sha>] [--k 10] [--codec none]

import { existsSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { parseArgs } from "node:util";
import { fileStamp, gitBlock, hardwareFingerprint } from "./lib/bench-report.ts";
import { allF64, dataset, numberAttr, openHdf5, rowsI32, shape2d } from "./lib/hdf5.ts";

// name -> [dim, n_train, n_test]
const DATASET_META: Record<string, [number, number, number]> = {
  "glove-25-angular": [25, 1_183_514, 10_000],
  "glove-50-angular": [50, 1_183_514, 10_000],
  "glove-100-angular": [100, 1_183_514, 10_000],
  "glove-200-angular": [200, 1_183_514, 10_000],
  "sift-128-euclidean": [128, 1_000_000, 10_000],
  "nytimes-256-angular": [256, 290_000, 10_000],
  "fashion-mnist-784-euclidean": [784, 60_000, 10_000],
  "mnist-784-euclidean": [784, 60_000, 10_000],
  "gist-960-euclidean": [960, 1_000_000, 1_000],
  "deep-image-96-angular": [96, 9_990_000, 10_000],
  "lastfm-64-dot": [64, 292_385, 50_000],
};

const { values: args } = parseArgs({
  options: {
    "annb-root": { type: "string" },
    algorithm: { type: "string" },
    subject: { type: "string" },
    "coordinode-repo": { type: "string" },
    sha: { type: "string" },
    datasets: { type: "string" },
    k: { type: "string", default: "10" },
    "out-dir": { type: "string" },
    codec: { type: "string", default: "none" },
    // No default: the label names the benchmarked library's own release,
    // and a fixed default would mislabel every subject but one.
    version: { type: "string" },
  },
});

function required(name: string, v: string | undefined): string {
  if (v === undefined) throw new Error(`--${name} is required`);
  return v;
}

const annbRoot = required("annb-root", args["annb-root"]);
const algorithm = required("algorithm", args.algorithm);
const repo = required("coordinode-repo", args["coordinode-repo"]);
const outDir = required("out-dir", args["out-dir"]);
const version = required("version", args.version);
const subject = args.subject ?? algorithm;
const k = Number(args.k);
if (!Number.isInteger(k) || k <= 0) throw new Error(`--k must be a positive integer, got ${args.k}`);

interface FileParams {
  m: number | null;
  efConstruction: number | null;
  efSearch: number | null;
}

/** `<distance>_M_<m>_efConstruction_<efc>_<efs>.hdf5` and its variants. */
function parseFileName(name: string): FileParams {
  const parts = name.replace(/\.hdf5$/, "").split("_");
  const out: FileParams = { m: null, efConstruction: null, efSearch: null };
  for (let i = 1; i < parts.length; i += 1) {
    const part = parts[i] ?? "";
    if (part === "M") {
      out.m = Number.parseInt(parts[i + 1] ?? "", 10);
      i += 1;
    } else if (part === "efConstruction") {
      out.efConstruction = Number.parseInt(parts[i + 1] ?? "", 10);
      i += 1;
    } else if (/^[+-]?\d+$/.test(part)) {
      out.efSearch = Number.parseInt(part, 10);
    }
  }
  return out;
}

/** Percentile with linear interpolation between the closest ranks. */
function percentile(sorted: Float64Array, p: number): number {
  if (sorted.length === 0) return 0;
  const idx = ((sorted.length - 1) * p) / 100;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const a = sorted[lo] ?? 0;
  const b = sorted[hi] ?? 0;
  return a + (b - a) * (idx - lo);
}

function round(x: number, digits: number): number {
  const f = 10 ** digits;
  return Math.round(x * f) / f;
}

/** recall@k: shared ids of the truth's first k and the answer's first k. */
function recallAtK(truth: Int32Array, truthCols: number, found: Int32Array, foundCols: number, rows: number): number {
  if (rows === 0) return 0;
  let hits = 0;
  for (let r = 0; r < rows; r += 1) {
    const want = new Set(truth.subarray(r * truthCols, r * truthCols + k));
    const got = new Set(found.subarray(r * foundCols, r * foundCols + Math.min(k, foundCols)));
    for (const id of got) if (want.has(id)) hits += 1;
  }
  return hits / (rows * k);
}

interface SweepPoint {
  ef_search: number | null;
  qps: number;
  recall_at_k: number;
  latency_us_mean: number;
  latency_us_p50: number;
  latency_us_p95: number;
  latency_us_p99: number;
}

const now = new Date();
const timestamp = now.toISOString();
const stamp = fileStamp(now);
const git = gitBlock(repo, args.sha);
const hardware = hardwareFingerprint();

async function emitDataset(name: string): Promise<number> {
  const resultsDir = join(annbRoot, "results", name, String(k), algorithm);
  if (!existsSync(resultsDir)) {
    console.log(`  no results for ${name}, skipped`);
    return 0;
  }
  const meta = DATASET_META[name];

  const truthFile = await openHdf5(join(annbRoot, "data", `${name}.hdf5`));
  let truth: Int32Array;
  let truthCols: number;
  try {
    const ds = dataset(truthFile, "neighbors");
    const [rows, cols] = shape2d(ds);
    truth = rowsI32(ds, 0, rows);
    truthCols = cols;
  } finally {
    truthFile.close();
  }

  const byM = new Map<number, string[]>();
  for (const f of readdirSync(resultsDir)) {
    if (!f.endsWith(".hdf5")) continue;
    const m = parseFileName(f).m ?? -1;
    byM.set(m, [...(byM.get(m) ?? []), f]);
  }

  let written = 0;
  for (const m of [...byM.keys()].sort((a, b) => a - b)) {
    const files = (byM.get(m) ?? []).sort();
    const sweep: SweepPoint[] = [];
    let efConstruction: number | null = null;
    let buildSecs: number | null = null;
    for (const f of files) {
      const params = parseFileName(f);
      const h5 = await openHdf5(join(resultsDir, f));
      try {
        const nds = dataset(h5, "neighbors");
        const [rows, cols] = shape2d(nds);
        const found = rowsI32(nds, 0, rows);
        const times = allF64(dataset(h5, "times"));
        buildSecs = numberAttr(h5, "build_time") ?? buildSecs;
        const total = times.reduce((s, t) => s + t, 0);
        const latency = Float64Array.from(times, (t) => t * 1e6).sort();
        const mean = latency.reduce((s, t) => s + t, 0) / Math.max(1, latency.length);
        sweep.push({
          ef_search: params.efSearch,
          qps: round(total > 0 ? times.length / total : 0, 2),
          recall_at_k: round(recallAtK(truth, truthCols, found, cols, rows), 5),
          latency_us_mean: round(mean, 2),
          latency_us_p50: round(percentile(latency, 50), 2),
          latency_us_p95: round(percentile(latency, 95), 2),
          latency_us_p99: round(percentile(latency, 99), 2),
        });
      } finally {
        h5.close();
      }
      efConstruction ??= params.efConstruction;
    }
    if (sweep.length === 0) continue;

    // Operating point: the fastest configuration at recall >= 0.95; when
    // none reaches it, the highest recall reached.
    const good = sweep.filter((s) => s.recall_at_k >= 0.95);
    const peak =
      good.length > 0
        ? good.reduce((best, s) => (s.qps > best.qps ? s : best))
        : sweep.reduce((best, s) => (s.recall_at_k > best.recall_at_k ? s : best));

    const report = {
      schema_version: 1,
      timestamp,
      git,
      hardware,
      modality: "vector",
      benchmark: "ann-benchmarks",
      dataset: name,
      subject,
      codec: args.codec,
      version,
      metrics: {
        build_secs: buildSecs,
        dataset_dim: meta?.[0] ?? null,
        dataset_n_test: meta?.[2] ?? null,
        dataset_n_train: meta?.[1] ?? null,
        hnsw_ef_construction: efConstruction,
        hnsw_m: m,
        k,
        qps_at_recall_peak: peak.qps,
        recall_at_k_peak: peak.recall_at_k,
        sweep,
      },
    };
    const outPath = join(outDir, "vector", name, `${git.sha_short}-${subject}-M${m}-${stamp}.json`);
    mkdirSync(join(outDir, "vector", name), { recursive: true });
    writeFileSync(outPath, JSON.stringify(report, null, 2));
    console.log(`  wrote ${relative(outDir, outPath)}`);
    written += 1;
  }
  return written;
}

mkdirSync(outDir, { recursive: true });
let total = 0;
for (const name of required("datasets", args.datasets).split(",").map((s) => s.trim()).filter((s) => s !== "")) {
  console.log(`Processing dataset ${name}`);
  total += await emitDataset(name);
}
console.log(`\nTotal JSON files written: ${total}`);
