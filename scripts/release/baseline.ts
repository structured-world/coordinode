// Prepare the newest published release as the API baseline release-plz
// compares against, built as it was released.
//
// cargo-semver-checks builds a published baseline in a fresh project, so its
// requirements resolve afresh: a later release of the storage engine can leave
// the published libraries uncompilable, and the comparison then fails before it
// compares anything. This builds a workspace of the exact published archives
// (checksums verified against the registry) in which the libraries of the
// release require each other by path and the storage engine is held to the
// version the release locked. Their code and features are untouched; nothing
// here publishes or changes the candidate.
import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { parse, stringify } from "smol-toml";
import { compareVersions } from "./pr_config.ts";
import { type Read, request } from "./registry.ts";

/** The storage engine, held to the version the release locked. */
export const ENGINE = "coordinode-lsm-tree";

/** Fetch the bytes of a published archive. */
export type Download = (name: string, version: string) => Promise<Uint8Array>;

const download: Download = async (name, version) => {
  const response = await fetch(`https://static.crates.io/crates/${name}/${name}-${version}.crate`, {
    headers: { "User-Agent": "coordinode-release (github.com/structured-world/coordinode)" },
    signal: AbortSignal.timeout(120_000),
  });
  if (!response.ok) throw new Error(`${name} ${version}: archive download returned HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
};

type Table = Record<string, unknown>;
const DEPENDENCY_TABLES = ["dependencies", "build-dependencies", "dev-dependencies"];

/** Every dependency table of a manifest, target-specific ones included. */
function dependencyTables(manifest: Table): Table[] {
  const tables: Table[] = [];
  const collect = (owner: Table) => {
    for (const key of DEPENDENCY_TABLES) {
      const table = owner[key];
      if (table !== undefined && typeof table === "object" && table !== null) tables.push(table as Table);
    }
  };
  collect(manifest);
  const targets = manifest.target;
  if (targets !== undefined && typeof targets === "object" && targets !== null) {
    for (const target of Object.values(targets as Table)) {
      if (typeof target === "object" && target !== null) collect(target as Table);
    }
  }
  return tables;
}

/** The engine version every lockfile the release shipped names; one only. */
function lockedEngine(dirs: string[]): string {
  const versions = new Set<string>();
  for (const dir of dirs) {
    const lock = join(dir, "Cargo.lock");
    if (!existsSync(lock)) continue;
    const packages = (parse(readFileSync(lock, "utf8")) as { package?: { name: string; version: string }[] }).package;
    for (const pkg of packages ?? []) if (pkg.name === ENGINE) versions.add(pkg.version);
  }
  if (versions.size !== 1) {
    throw new Error(`the release's lockfiles name ${versions.size} versions of ${ENGINE}: ${[...versions].join(", ")}`);
  }
  return [...versions][0];
}

/** The published versions of each of `names` the registry knows, and
 * whether each is yanked; a package never published is absent. */
async function publishedVersions(names: string[], read: Read): Promise<Map<string, Map<string, boolean>>> {
  const published = new Map<string, Map<string, boolean>>();
  for (const name of names) {
    const data = (await read(`crates/${name}`)) as { versions?: { num: string; yanked: boolean }[] } | null;
    if (data === null) continue;
    if (!Array.isArray(data.versions)) throw new Error(`${name}: unexpected registry response`);
    published.set(name, new Map(data.versions.map((v) => [v.num, v.yanked])));
  }
  return published;
}

/** Download `name` at `version`, check it against the registry's checksum and
 * unpack it under `out`; the unpacked package's directory. */
async function unpackVerified(
  name: string,
  version: string,
  out: string,
  read: Read,
  fetchArchive: Download,
): Promise<string> {
  const bytes = await fetchArchive(name, version);
  const meta = (await read(`crates/${name}/${version}`)) as { version?: { checksum?: string } } | null;
  const expected = meta?.version?.checksum;
  const actual = createHash("sha256").update(bytes).digest("hex");
  if (typeof expected !== "string" || expected !== actual) {
    throw new Error(`${name} ${version}: archive checksum ${actual} does not match the registry's ${expected}`);
  }
  const archive = join(out, `${name}-${version}.crate`);
  writeFileSync(archive, bytes);
  const unpacked = spawnSync("tar", ["-xzf", archive, "-C", out], { stdio: "inherit" });
  if (unpacked.status !== 0) throw new Error(`${name} ${version}: the archive did not unpack`);
  return join(out, `${name}-${version}`);
}

/** In one dependency table, the release's libraries require each other by
 * path and the storage engine is held to `engine`; the rest stay as published. */
function bindToBaseline(table: Table, dirs: Map<string, string>, newest: string, engine: string): void {
  for (const [key, value] of Object.entries(table)) {
    const spec: Table = typeof value === "string" ? { version: value } : { ...(value as Table) };
    const target = typeof spec.package === "string" ? spec.package : key;
    if (dirs.has(target)) {
      spec.path = `../${target}-${newest}`;
    } else if (target === ENGINE) {
      spec.version = `=${engine}`;
    } else {
      continue;
    }
    table[key] = spec;
  }
}

/**
 * Write the baseline workspace for the newest published release of `names`
 * under `out` and return its manifest; `null` when there is nothing to compare
 * against (no published release, or a yanked member).
 */
export async function prepareBaseline(
  names: string[],
  out: string,
  read: Read,
  fetchArchive: Download,
): Promise<string | null> {
  const published = await publishedVersions(names, read);
  const newest = [...published.values()]
    .flatMap((versions) => [...versions.keys()])
    .reduce<string | null>((max, v) => (max === null || compareVersions(v, max) > 0 ? v : max), null);
  if (newest === null) return null;
  const members = [...published].filter(([, versions]) => versions.has(newest)).map(([n]) => n);
  if (members.some((name) => published.get(name)?.get(newest) === true)) return null;

  mkdirSync(out, { recursive: true });
  const dirs = new Map<string, string>();
  for (const name of members) {
    dirs.set(name, await unpackVerified(name, newest, out, read, fetchArchive));
  }
  const engine = lockedEngine([...dirs.values()]);
  for (const [name, dir] of dirs) {
    const manifestPath = join(dir, "Cargo.toml");
    const manifest = parse(readFileSync(manifestPath, "utf8")) as Table;
    for (const table of dependencyTables(manifest)) bindToBaseline(table, dirs, newest, engine);
    writeFileSync(manifestPath, stringify(manifest));
    console.log(`baseline ${name} ${newest}`);
  }
  const workspace = join(out, "Cargo.toml");
  const memberList = [...dirs.keys()].map((name) => `  "${name}-${newest}",`).join("\n");
  writeFileSync(workspace, `[workspace]\nresolver = "2"\nmembers = [\n${memberList}\n]\n`);
  console.log(`baseline ${newest} with ${ENGINE} ${engine}: ${workspace}`);
  return workspace;
}

// A merged but withdrawn candidate is ahead of the registry. Without its
// sources release-plz treats the workspace version as a pending publication.
function withdrawnBaseline(root: string, out: string, revision: string): string | null {
  if (!/^[0-9a-f]{40}$/.test(revision)) throw new Error("expected a withdrawn merge commit");
  const version = (file: string) => {
    const data = parse(file) as { workspace?: { package?: { version?: string } } };
    if (!data.workspace?.package?.version) throw new Error("missing workspace version");
    return data.workspace.package.version;
  };
  const candidate = execFileSync("git", ["show", revision + ":Cargo.toml"], { cwd: root, encoding: "utf8" });
  if (version(candidate) !== version(readFileSync(join(root, "Cargo.toml"), "utf8"))) return null;

  const path = join(root, "target/release-pr-config.toml");
  const config = parse(readFileSync(path, "utf8"));
  const workspace = config.workspace as Record<string, string>;
  if (!workspace.release_commits) throw new Error("missing release commit selection");
  workspace.custom_minor_increment_regex = workspace.release_commits;
  mkdirSync(out, { recursive: true });
  const archive = join(out, "candidate.tar");
  execFileSync("git", ["archive", "--output", archive, revision], { cwd: root });
  execFileSync("tar", ["-xf", archive, "-C", out]);
  unlinkSync(archive);
  writeFileSync(path, stringify(config));
  console.log(`Calculating the next minor from withdrawn candidate ${revision}`);
  return join(out, "Cargo.toml");
}

export async function main(
  argv: string[] = process.argv.slice(2),
  read: Read = request,
  fetchArchive: Download = download,
): Promise<void> {
  const { values } = parseArgs({
    args: argv,
    options: { checkout: { type: "string" }, out: { type: "string" }, "github-output": { type: "string" } },
  });
  if (values.checkout === undefined || values.out === undefined) throw new Error("--checkout and --out are required");
  const root = resolve(values.checkout);
  const out = resolve(values.out);
  if (existsSync(out) && readdirSync(out).length > 0) throw new Error(`${out} is not empty`);
  const inventory = parse(readFileSync(join(root, ".config/registry-packages.toml"), "utf8")) as {
    packages: string[];
    withdrawn_candidate?: string;
  };
  let manifest = await prepareBaseline(inventory.packages, out, read, fetchArchive);
  if (manifest === null && inventory.withdrawn_candidate) {
    manifest = withdrawnBaseline(root, out, inventory.withdrawn_candidate);
  }
  if (values["github-output"] !== undefined) {
    writeFileSync(values["github-output"], `manifest=${manifest ?? ""}\n`, { flag: "a" });
  }
}

if (import.meta.main) await main();
