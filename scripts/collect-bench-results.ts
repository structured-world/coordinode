// Collect the bench results of one run for publication.
//
//   node scripts/collect-bench-results.ts <downloaded> <out> <sha> [--release]
//
// <downloaded> holds one directory per artifact of the run, named
// `bench-<sha>-<cell>` (the bench workflow's names). Each result inside is
// `vector/<dataset>/<name>.json`; it is kept when it parses as JSON, as
// `<out>/vector/<dataset>/<name>--<cell>.json`. Two cells of one run can
// write one name (a report's name carries no thread or shard count), so the
// cell keeps them apart. Anything else is left out.
//
// With --release the run must hold the release matrix whole: every cell
// the bench workflow runs for the release candidate, each with every result
// it writes. A missing cell or result fails, as does a run with none.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, relative, sep } from "node:path";

/** The release matrix: cells and the results each writes (bench.yml, lean). */
export const RELEASE_CELLS: Record<string, number> = {
  "vector-sift-t1-s1": 2,
  "vector-sift-t4-s1": 2,
  "vector-glove-t1-s1": 1,
  "vector-glove-t4-s1": 1,
};

const NAME = /^[A-Za-z0-9._-]+$/;

function* files(dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* files(path);
    else if (entry.isFile()) yield path;
  }
}

/** The results kept per cell; throws on a collision or an unreadable result. */
export function collect(downloaded: string, out: string, sha: string): Map<string, number> {
  const kept = new Map<string, number>();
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
    for (const file of files(root)) {
      const parts = relative(root, file).split(sep);
      const [modality, dataset, name] = parts;
      if (
        parts.length !== 3 ||
        modality !== "vector" ||
        !NAME.test(dataset) ||
        !NAME.test(name) ||
        !name.endsWith(".json")
      ) {
        console.warn(`left out ${artifact}/${parts.join("/")}: not a result path`);
        continue;
      }
      const text = readFileSync(file, "utf8");
      JSON.parse(text);
      const dir = join(out, modality, dataset);
      const target = join(dir, `${name.slice(0, -".json".length)}--${cell}.json`);
      if (existsSync(target)) throw new Error(`two results would land at ${target}`);
      mkdirSync(dir, { recursive: true });
      writeFileSync(target, text);
      kept.set(cell, (kept.get(cell) ?? 0) + 1);
    }
  }
  return kept;
}

/** What the release matrix misses in `kept`, empty when whole. */
export function releaseGaps(kept: Map<string, number>): string[] {
  return Object.entries(RELEASE_CELLS)
    .filter(([cell, want]) => (kept.get(cell) ?? 0) !== want)
    .map(([cell, want]) => `${cell}: ${kept.get(cell) ?? 0} of ${want}`);
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].split(sep).join("/"))) {
  const [downloaded, out, sha, ...flags] = process.argv.slice(2);
  if (!downloaded || !out || !sha) {
    console.error("usage: collect-bench-results.ts <downloaded> <out> <sha> [--release]");
    process.exit(2);
  }
  const kept = collect(downloaded, out, sha);
  const total = [...kept.values()].reduce((a, b) => a + b, 0);
  for (const [cell, n] of kept) console.log(`${cell}: ${n}`);
  if (total === 0) {
    console.error("the run's artifacts held no result");
    process.exit(1);
  }
  if (flags.includes("--release")) {
    const gaps = releaseGaps(kept);
    if (gaps.length > 0) {
      console.error(`the release matrix is not whole: ${gaps.join("; ")}`);
      process.exit(1);
    }
  }
  console.log(`results kept: ${total}`);
}
