// Collect the bench results of one run for publication.
//
//   node scripts/collect-bench-results.ts <downloaded> <out> <sha> [--release]
//
// <downloaded> holds one directory per artifact of the run, named
// `bench-<sha>-<cell>` (the bench workflow's names). Each result inside is
// `vector/<dataset>/<name>.json`: a bench report of revision <sha>. It is
// kept as `<out>/vector/<dataset>/<name>--<cell>.json`: two cells of one run
// can write one name (a report's name carries no thread or shard count), so
// the cell keeps them apart. Anything else in the artifacts is left out; a
// report of another revision, or one that does not parse, fails the run.
// <out> must be empty or absent, so it ends up holding this run's results
// and nothing else.
//
// With --release the run must hold the release matrix exactly, read from the
// reports themselves: each measurement the bench workflow takes for the
// release candidate, once.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, relative, sep } from "node:path";

/** One measurement, as a report records it. */
export interface Measurement {
  dataset: string;
  m: number;
  quantization: string;
  threads: number;
  shards: number;
}

/**
 * The release matrix: what the bench workflow measures for the release
 * candidate (lean sweep, 50k subset, one and four search threads, one shard).
 */
export const RELEASE_MATRIX: Measurement[] = [1, 4].flatMap((threads) => [
  { dataset: "sift-128-50k-euclidean", m: 16, quantization: "none", threads, shards: 1 },
  { dataset: "sift-128-50k-euclidean", m: 24, quantization: "none", threads, shards: 1 },
  { dataset: "glove-100-50k-angular", m: 16, quantization: "none", threads, shards: 1 },
]);

const NAME = /^[A-Za-z0-9._-]+$/;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function* files(dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* files(path);
    else if (entry.isFile()) yield path;
  }
}

export function key(m: Measurement): string {
  return `${m.dataset} M${m.m} ${m.quantization} threads=${m.threads} shards=${m.shards}`;
}

/** The measurement a report holds; throws when it is not a report of `sha`. */
export function measurement(text: string, sha: string, where: string): Measurement {
  const data: unknown = JSON.parse(text);
  if (!isRecord(data) || data.schema_version !== 1 || data.modality !== "vector") {
    throw new Error(`${where} is not a vector bench report`);
  }
  const git = isRecord(data.git) ? data.git : {};
  if (git.sha !== sha) {
    // A revision is a string; anything else is shown as its JSON.
    const measured = typeof git.sha === "string" ? git.sha : JSON.stringify(git.sha);
    throw new Error(`${where} measured ${measured}, not ${sha}`);
  }
  const metrics = isRecord(data.metrics) ? data.metrics : {};
  const { hnsw_m, quantization, search_threads, n_shards } = metrics;
  if (
    typeof data.dataset !== "string" ||
    typeof hnsw_m !== "number" ||
    typeof quantization !== "string" ||
    typeof search_threads !== "number" ||
    typeof n_shards !== "number"
  ) {
    throw new TypeError(`${where} lacks its dataset, M, quantization, thread or shard count`);
  }
  return { dataset: data.dataset, m: hnsw_m, quantization, threads: search_threads, shards: n_shards };
}

/** Where one result file of a cell's artifact goes. */
interface ResultFile {
  /** `<artifact>/<path inside it>`, as messages name it. */
  where: string;
  dataset: string;
  /** The file name without `.json`. */
  stem: string;
}

/** The dataset and name of a result at `parts` inside an artifact, or
 * nothing when the path is not a result's. */
function resultPath(artifact: string, parts: string[]): ResultFile | undefined {
  const [modality, dataset, name] = parts;
  if (parts.length !== 3 || modality !== "vector" || dataset === undefined || name === undefined) return undefined;
  if (!NAME.test(dataset) || !NAME.test(name) || !name.endsWith(".json")) return undefined;
  return { where: `${artifact}/${parts.join("/")}`, dataset, stem: name.slice(0, -".json".length) };
}

/** Keep the result at `file` as `<out>/vector/<dataset>/<stem>--<cell>.json`. */
function keepResult(file: string, result: ResultFile, cell: string, sha: string, out: string): Measurement {
  const text = readFileSync(file, "utf8");
  const found = measurement(text, sha, result.where);
  if (found.dataset !== result.dataset) {
    throw new Error(`${result.where} measured ${found.dataset}, filed under ${result.dataset}`);
  }
  const dir = join(out, "vector", result.dataset);
  const target = join(dir, `${result.stem}--${cell}.json`);
  if (existsSync(target)) throw new Error(`two results would land at ${target}`);
  mkdirSync(dir, { recursive: true });
  writeFileSync(target, text);
  return found;
}

/** The measurements of `cell`'s artifact at `root`, written under `out`. */
function collectArtifact(root: string, artifact: string, cell: string, sha: string, out: string): Measurement[] {
  const kept: Measurement[] = [];
  for (const file of files(root)) {
    const parts = relative(root, file).split(sep);
    const result = resultPath(artifact, parts);
    if (result === undefined) console.warn(`left out ${artifact}/${parts.join("/")}: not a result path`);
    else kept.push(keepResult(file, result, cell, sha, out));
  }
  return kept;
}

/** The measurements kept, written under `out`. */
export function collect(downloaded: string, out: string, sha: string): Measurement[] {
  if (existsSync(out) && readdirSync(out).length > 0) {
    throw new Error(`${out} is not empty`);
  }
  const kept: Measurement[] = [];
  const prefix = `bench-${sha}-`;
  if (!existsSync(downloaded)) return kept;
  for (const artifact of readdirSync(downloaded)) {
    const root = join(downloaded, artifact);
    if (!statSync(root).isDirectory()) continue;
    const cell = artifact.startsWith(prefix) ? artifact.slice(prefix.length) : "";
    if (!NAME.test(cell)) {
      console.warn(`left out ${artifact}: not a result artifact of ${sha}`);
      continue;
    }
    kept.push(...collectArtifact(root, artifact, cell, sha, out));
  }
  return kept;
}

/** How `kept` departs from the release matrix, empty when it is exact. */
export function releaseGaps(kept: Measurement[]): string[] {
  const count = new Map<string, number>();
  for (const m of kept) count.set(key(m), (count.get(key(m)) ?? 0) + 1);
  const want = new Set(RELEASE_MATRIX.map(key));
  const gaps: string[] = [];
  for (const k of want) {
    const n = count.get(k) ?? 0;
    if (n !== 1) gaps.push(`${k}: ${n} results, expected 1`);
  }
  for (const k of count.keys()) {
    if (!want.has(k)) gaps.push(`${k}: not in the release matrix`);
  }
  return gaps.sort((a, b) => a.localeCompare(b));
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].split(sep).join("/"))) {
  const [downloaded, out, sha, ...flags] = process.argv.slice(2);
  if (!downloaded || !out || !sha) {
    console.error("usage: collect-bench-results.ts <downloaded> <out> <sha> [--release]");
    process.exit(2);
  }
  const kept = collect(downloaded, out, sha);
  for (const m of kept) console.log(key(m));
  if (kept.length === 0) {
    console.error("the run's artifacts held no result");
    process.exit(1);
  }
  if (flags.includes("--release")) {
    const gaps = releaseGaps(kept);
    if (gaps.length > 0) {
      console.error(`the release matrix is not exact: ${gaps.join("; ")}`);
      process.exit(1);
    }
  }
  console.log(`results kept: ${kept.length}`);
}
