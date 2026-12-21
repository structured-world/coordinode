// Build the bench manifest and mirror bench-results/ into docs/public/.
//
// Run by docs:dev and docs:build. Walks bench-results/**/*.json, mirrors
// every bench report under docs/public/bench-results/ so the dashboard can
// fetch it, and writes docs/public/bench-data/index.json: a flat list of
// every report with its summary fields. The dashboard loads the individual
// reports lazily for the sweep details.
//
//   { "schema_version": 1,
//     "entries": [ { "path": "bench-results/vector/<dataset>/<file>.json",
//                    "modality": "vector", "dataset": "...", "subject": "...",
//                    "sha": "...", "sha_short": "...", "timestamp": "..." } ] }

import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const BENCH_RESULTS = join(REPO_ROOT, "bench-results");
const DOCS_PUBLIC = join(REPO_ROOT, "docs", "public");
const MANIFEST_DIR = join(DOCS_PUBLIC, "bench-data");
const MIRROR_DIR = join(DOCS_PUBLIC, "bench-results");

interface ManifestEntry {
  path: string;
  modality: unknown;
  dataset: unknown;
  subject: unknown;
  sha: unknown;
  sha_short: unknown;
  timestamp: unknown;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function* jsonFiles(dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* jsonFiles(path);
    else if (entry.isFile() && entry.name.endsWith(".json")) yield path;
  }
}

/** A field as a sort key: absent or null sorts first, as an empty string. */
function key(v: unknown): string {
  return typeof v === "string" ? v : "";
}

function compare(a: string, b: string): number {
  if (a < b) return -1;
  return a > b ? 1 : 0;
}

mkdirSync(MANIFEST_DIR, { recursive: true });
// Recreate the mirror so a deleted report does not linger.
rmSync(MIRROR_DIR, { recursive: true, force: true });
mkdirSync(MIRROR_DIR, { recursive: true });

const entries: ManifestEntry[] = [];
if (existsSync(BENCH_RESULTS)) {
  for (const src of jsonFiles(BENCH_RESULTS)) {
    let data: unknown;
    try {
      data = JSON.parse(readFileSync(src, "utf8"));
    } catch (e) {
      console.error(`::warning::skipping unreadable ${src}: ${String(e)}`);
      continue;
    }
    if (!isRecord(data) || !("schema_version" in data)) continue;
    const rel = relative(REPO_ROOT, src).split(sep).join("/");
    const target = join(DOCS_PUBLIC, rel);
    mkdirSync(dirname(target), { recursive: true });
    cpSync(src, target, { preserveTimestamps: true });
    const git = isRecord(data.git) ? data.git : {};
    entries.push({
      path: rel,
      modality: data.modality ?? null,
      dataset: data.dataset ?? null,
      subject: data.subject ?? null,
      sha: git.sha ?? null,
      sha_short: git.sha_short ?? null,
      timestamp: data.timestamp ?? null,
    });
  }
}

// Total order, the path breaking ties (one run writes several reports with
// one timestamp): the same set of reports gives the same manifest bytes,
// whatever order the directory listing returns.
entries.sort(
  (a, b) =>
    compare(key(a.modality), key(b.modality)) ||
    compare(key(a.dataset), key(b.dataset)) ||
    compare(key(a.timestamp), key(b.timestamp)) ||
    compare(key(a.subject), key(b.subject)) ||
    compare(a.path, b.path),
);

const out = join(MANIFEST_DIR, "index.json");
writeFileSync(out, JSON.stringify({ schema_version: 1, entries }, null, 2));
console.log(`build-bench-manifest: ${entries.length} entries → ${relative(REPO_ROOT, out)}`);
