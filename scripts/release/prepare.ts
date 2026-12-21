// Prepare registry archives in a dedicated release checkout, never an editor checkout.
//
// Runtime Rust sources remain unchanged. Only package manifests, the two build
// scripts and distributable metadata are prepared. Generated protobuf stays out
// of Git. The caller must test the source before preparation and the resulting
// archives afterwards; release PR generation uses a separate, clean checkout.
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { parse, stringify } from "smol-toml";
import { checkNativeStackHelpers } from "./dependency_policy.ts";
import { byCodeUnit } from "./order.ts";

type Table = Record<string, unknown>;

export type Command = (args: string[], root: string) => string;

const runCommand: Command = (args, root) =>
  execFileSync(args[0], args.slice(1), { cwd: root, encoding: "utf8", maxBuffer: 1 << 30 });

interface MetadataPackage {
  id: string;
  name: string;
  version?: string;
  source?: string | null;
  license?: string | null;
  manifest_path?: string;
}
interface CargoMetadata {
  packages: MetadataPackage[];
  workspace_members: string[];
  resolve: { nodes: { id: string; deps: { pkg: string; dep_kinds: { kind: string | null }[] }[] }[] };
}

/**
 * The union of the entrypoints' closures over every target and optional
 * dependency, never dev-only edges.
 */
export function libraryClosure(metadata: CargoMetadata, entrypoints: string[]): [Set<string>, MetadataPackage[]] {
  const members = new Set(metadata.workspace_members);
  const packages = new Map(metadata.packages.map((p) => [p.id, p]));
  const nodes = new Map(metadata.resolve.nodes.map((n) => [n.id, n]));
  const pending = entrypoints.map((entrypoint) => {
    const start = metadata.packages.find((p) => p.name === entrypoint && members.has(p.id));
    if (start === undefined) throw new Error(`entrypoint ${entrypoint} is not a workspace package`);
    return start.id;
  });
  const visited = new Set<string>();
  while (pending.length > 0) {
    const item = pending.pop() as string;
    if (visited.has(item)) continue;
    visited.add(item);
    for (const dep of nodes.get(item)?.deps ?? []) {
      if (dep.dep_kinds.some((k) => k.kind !== "dev")) pending.push(dep.pkg);
    }
  }
  const internal = new Set([...visited].filter((p) => members.has(p)).map((p) => packages.get(p)?.name as string));
  const external = [...visited].filter((p) => !members.has(p)).map((p) => packages.get(p) as MetadataPackage);
  return [internal, external];
}

/** Describe only delivered library targets, preserving runtime features. */
export function prepareManifest(document: Table, version: string, names: Set<string>, codegen: boolean): Table {
  const doc = structuredClone(document);
  const pkg = doc.package as Table;
  // `assets/` holds the data files sources embed, such as the CJK dictionary.
  pkg.include = ["/src/**", "/build.rs", "/bindings/**", "/assets/**", "/LICENSE", "/LICENSE-*", "/NOTICES",
    "/COPYRIGHT", "/README.md", "/Cargo.toml"];
  for (const toggle of ["autobins", "autoexamples", "autotests", "autobenches"]) pkg[toggle] = false;
  for (const section of ["dev-dependencies", "bench", "test", "example", "bin"]) delete doc[section];
  for (const target of Object.values((doc.target as Table | undefined) ?? {})) {
    delete (target as Table)["dev-dependencies"];
  }
  // A normalized registry manifest must never pull private fixtures into
  // dependency resolution. The complete source suite was run before this.
  doc.lib ??= {};
  const lib = doc.lib as Table;
  lib.test = false;
  lib.bench = false;
  if (codegen) dropBuildDependencies(doc);
  for (const section of ["dependencies", "build-dependencies"]) {
    pinPathDependencies((doc[section] as Table | undefined) ?? {}, version, names);
  }
  return doc;
}

/**
 * The prepared build script reads shipped bindings and needs no build
 * dependency. A feature that enabled one must stop naming it, or the
 * manifest refers to a dependency it no longer has.
 */
function dropBuildDependencies(doc: Table): void {
  const removed = new Set(Object.keys((doc["build-dependencies"] as Table | undefined) ?? {}).map((n) => `dep:${n}`));
  delete doc["build-dependencies"];
  const features = (doc.features as Record<string, string[]> | undefined) ?? {};
  for (const [name, enables] of Object.entries(features)) {
    features[name] = enables.filter((item) => !removed.has(item));
  }
}

/** Every path dependency on a released package requires exactly `version`. */
function pinPathDependencies(dependencies: Table, version: string, names: Set<string>): void {
  for (const [name, dep] of Object.entries(dependencies)) {
    if (name === "coordinode-workspace-hack") throw new Error("hakari dependency was not removed");
    if (names.has(name) && typeof dep === "object" && dep !== null && "path" in dep) {
      (dep as Table).version = `=${version}`;
    }
  }
}

export type Build = (root: string, packages: string[]) => { status: number | null; stdout: string };

/** Build exactly the packages whose generated bindings ship. */
const runBuild: Build = (root, packages) => {
  const build = spawnSync(
    "cargo",
    ["build", ...packages.flatMap((p) => ["-p", p]), "--message-format=json"],
    { cwd: root, encoding: "utf8", maxBuffer: 1 << 30, stdio: ["ignore", "pipe", "inherit"] },
  );
  return { status: build.status, stdout: build.stdout };
};

export function main(
  argv: string[] = process.argv.slice(2),
  command: Command = runCommand,
  run: (args: string[], root: string) => void = (args, root) => {
    execFileSync(args[0], args.slice(1), { cwd: root, stdio: "inherit" });
  },
  build: Build = runBuild,
): void {
  const { values } = parseArgs({ args: argv, options: { checkout: { type: "string" } } });
  if (values.checkout === undefined) throw new Error("--checkout is required (a dedicated disposable release checkout)");
  const root = resolve(values.checkout);
  const { config, names, generated } = readInventory(root);
  const version = (parse(readFileSync(join(root, "Cargo.toml"), "utf8")) as { workspace: { package: { version: string } } })
    .workspace.package.version;
  const source = command(["git", "rev-parse", "HEAD"], root).trim();
  if (command(["git", "status", "--porcelain"], root).trim()) {
    throw new Error("source checkout must be clean before package preparation");
  }
  const proto = command(["git", "rev-parse", "HEAD"], join(root, "proto")).trim();
  if (command(["git", "status", "--porcelain"], join(root, "proto")).trim()) {
    throw new Error("proto checkout must match its recorded revision");
  }
  // Use hakari's supported publication path. Do not ship a dummy hack crate.
  run(["cargo", "hakari", "remove-deps", "--yes"], root);
  const metadata = JSON.parse(command(["cargo", "metadata", "--all-features", "--format-version=1"], root)) as CargoMetadata;
  const [internal, external] = libraryClosure(metadata, config.entrypoints);
  checkNativeStackHelpers(external);
  const missing = [...names].filter((n) => !internal.has(n));
  const extra = [...internal].filter((n) => !names.has(n));
  if (missing.length > 0 || extra.length > 0) {
    throw new Error(`release closure mismatch: missing=${JSON.stringify(missing)}, extra=${JSON.stringify(extra)}`);
  }
  const gitDependencies = external.filter((p) => (p.source ?? "").startsWith("git+")).map((p) => p.name);
  if (gitDependencies.length > 0) {
    throw new Error(`registry closure still depends on Git: ${JSON.stringify(gitDependencies)}`);
  }
  const workspace = new Set(metadata.workspace_members);
  const manifests = new Map(
    metadata.packages.filter((p) => workspace.has(p.id)).map((p) => [p.name, p.manifest_path as string]),
  );
  const byId = new Map(metadata.packages.map((p) => [p.id, p.name]));
  // Build before replacing either build script. Cargo reports OUT_DIR even when
  // its fingerprint is fresh, so no filesystem guessing is required.
  const built = build(root, generated);
  const outputs = buildOutputs(built.stdout, byId, config.bindings);
  if (built.status !== 0) throw new Error("source binding build failed");
  const unbuilt = generated.filter((name) => !outputs.has(name));
  if (unbuilt.length > 0) throw new Error(`no build script output for ${JSON.stringify(unbuilt)}`);
  if (command(["git", "rev-parse", "HEAD"], join(root, "proto")).trim() !== proto) {
    throw new Error("proto revision changed during generation");
  }
  if (command(["git", "status", "--porcelain"], join(root, "proto")).trim()) {
    throw new Error("proto checkout changed during generation");
  }
  const report = {
    version,
    source_commit: source,
    proto_commit: proto,
    packages: {} as Record<string, { manifest_sha256: string }>,
    source_ci_commit: process.env.SOURCE_CI_COMMIT ?? null,
    dependency_licenses: external
      .map((p) => ({ name: p.name, version: p.version, license: p.license ?? null, source: p.source ?? null }))
      .sort((a, b) => byCodeUnit(`${a.name}\0${a.version}`, `${b.name}\0${b.version}`)),
  };
  for (const name of config.packages) {
    const manifest = manifests.get(name) as string;
    const bindings = name in config.bindings ? { files: config.bindings[name], from: outputs.get(name) as string } : null;
    preparePackage(root, manifest, bindings, version, names);
    report.packages[name] = { manifest_sha256: createHash("sha256").update(readFileSync(manifest)).digest("hex") };
  }
  mkdirSync(join(root, "target"), { recursive: true });
  writeFileSync(join(root, "target/registry-preparation.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(`Prepared ${names.size} libraries at ${version} from ${source}; proto ${proto}`);
}

interface Inventory {
  entrypoints: string[];
  packages: string[];
  bindings: Record<string, string[]>;
}

/**
 * The release inventory with its package names and the packages whose
 * bindings ship, in code-unit order; refused when it repeats a package, names
 * no entrypoint or ships bindings of a package it does not release.
 */
function readInventory(root: string): { config: Inventory; names: Set<string>; generated: string[] } {
  const config = parse(readFileSync(join(root, ".config/registry-packages.toml"), "utf8")) as Inventory;
  const names = new Set(config.packages);
  if (names.size !== config.packages.length) throw new Error("duplicate package in release inventory");
  if (!Array.isArray(config.entrypoints) || config.entrypoints.length === 0) {
    throw new Error("release inventory names no entrypoints");
  }
  const generated = Object.keys(config.bindings).sort(byCodeUnit);
  for (const name of generated) {
    if (!names.has(name)) throw new Error(`bindings for ${name}, which is not in the release inventory`);
  }
  return { config, names, generated };
}

/** The OUT_DIR of each package whose bindings ship, from cargo's JSON
 * messages; compiler messages are echoed as they come. */
function buildOutputs(stdout: string, byId: Map<string, string>, bindings: Record<string, string[]>): Map<string, string> {
  const outputs = new Map<string, string>();
  for (const line of stdout.split("\n")) {
    if (!line.trim()) continue;
    const event = JSON.parse(line) as {
      reason: string;
      package_id?: string;
      out_dir?: string;
      message?: { rendered?: string };
    };
    if (event.reason === "build-script-executed") {
      const name = byId.get(event.package_id as string);
      if (name !== undefined && name in bindings) outputs.set(name, event.out_dir as string);
    } else if (event.reason === "compiler-message") {
      process.stdout.write(event.message?.rendered ?? "");
    }
  }
  return outputs;
}

/** One package made ready for the registry: its shipped bindings and their
 * build script, the license files, and its manifest. */
function preparePackage(
  root: string,
  manifest: string,
  bindings: { files: string[]; from: string } | null,
  version: string,
  names: Set<string>,
): void {
  const folder = dirname(manifest);
  if (bindings !== null) {
    const bindingDir = join(folder, "bindings");
    mkdirSync(bindingDir);
    for (const filename of bindings.files) copyFileSync(join(bindings.from, filename), join(bindingDir, filename));
    writeFileSync(join(bindingDir, "files.txt"), bindings.files.join("\n") + "\n");
    copyFileSync(join(root, "scripts/release/prepared-build.rs"), join(folder, "build.rs"));
  }
  for (const filename of ["LICENSE", "NOTICES", "COPYRIGHT"]) {
    if (!existsSync(join(folder, filename))) copyFileSync(join(root, filename), join(folder, filename));
  }
  const doc = prepareManifest(parse(readFileSync(manifest, "utf8")) as Table, version, names, bindings !== null);
  writeFileSync(manifest, stringify(doc));
}

if (import.meta.main) main();
