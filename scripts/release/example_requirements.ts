// Bring the builds outside the workspace to the release a PR prepares.
//
// release-plz versions the workspace and its lockfile only. With
// `--prepare-from <copy>`, run before `release-plz release-pr --allow-dirty`
// on a copy of the clean source that `release-plz update` versioned with the
// release PR's own configuration and baseline, it brings them up there and
// leaves the changed files uncommitted in the checkout, so the release PR
// takes them into its one commit. With `--pr-json`, run after the release PR
// is prepared, on its branch, it checks that the PR carries them at the
// version the PR took; anything still missing is a disagreement between the
// two calculations, brought along so the PR builds, and the job fails:
//
// - the examples build from registry packages as an application does, so each
//   of their requirements on a registry package becomes the caret requirement
//   of the release version, and so does the client's installation snippet in
//   its README and guide;
// - a standalone workspace that builds the workspace crates by path (the
//   benchmarks, built `--locked`) has its lockfile record their new versions,
//   every other locked package kept as it was;
// - so does the client example, whose lockfile CI builds `--locked` with the
//   client source patched in over the registry package: it is refreshed under
//   the same patch.
//
// The changes are committed and pushed to that branch, so the PR carries them.
import { execFileSync } from "node:child_process";
import { copyFileSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { parse } from "smol-toml";

export const QUICKSTART = "examples/embedded-quickstart/Cargo.toml";
export const CLIENT_EXAMPLE = "examples/rust-client/Cargo.toml";
const EXAMPLES = [QUICKSTART, CLIENT_EXAMPLE];
// Documents whose installation snippet names the client's registry version.
const CLIENT_DOCS = ["crates/coordinode-client/README.md", "docs/sdk/rust.md"];
// Standalone workspaces with a committed lockfile that depend on workspace
// crates by path.
const PATH_LOCKED = ["benches/vector-ann"];
// Standalone workspaces with a committed lockfile that CI builds with a
// workspace crate patched in over its registry package.
const PATCH_LOCKED: { workspace: string; patch: Patch }[] = [
  { workspace: "examples/rust-client", patch: { name: "coordinode-client", path: "crates/coordinode-client" } },
];
const REPOSITORY = "structured-world/coordinode";

/** The caret requirement admitting `version` and its compatible releases: `0.10.0` gives `0.10`. */
export function requirementFor(version: string): string {
  const [major, minor] = version.split("-")[0].split(".");
  return `${major}.${minor}`;
}

function escape(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * `text` with every `[dependencies]` requirement on one of `names` set to the
 * release's caret requirement; other entries are kept byte for byte.
 */
export function updateManifest(text: string, names: Set<string>, version: string, path = QUICKSTART): string {
  const manifest = parse(text) as { dependencies?: Record<string, unknown> };
  const wanted = requirementFor(version);
  let updated = text;
  for (const [name, requirement] of Object.entries(manifest.dependencies ?? {})) {
    if (!names.has(name)) continue;
    if (typeof requirement !== "string") {
      throw new Error(`${path}: ${name} must be a plain version requirement`);
    }
    const line = new RegExp(`^(${escape(name)}\\s*=\\s*)"[^"]*"`, "gm");
    const count = [...updated.matchAll(line)].length;
    if (count !== 1) throw new Error(`${path}: ${name} is not one \`name = "version"\` line`);
    updated = updated.replace(line, `$1"${wanted}"`);
  }
  return updated;
}

/**
 * `text` with every `coordinode-client = "<requirement>"` line of its
 * installation snippets set to the release's caret requirement. A document
 * that names no such line is refused: its snippet would silently go stale.
 */
export function updateClientSnippet(text: string, version: string, path: string): string {
  const line = /^(coordinode-client\s*=\s*)"[^"]*"/gm;
  if ([...text.matchAll(line)].length === 0) throw new Error(`${path}: no \`coordinode-client = "version"\` line`);
  return text.replace(line, `$1"${requirementFor(version)}"`);
}

/** A registry package replaced by the crate at `path` under the checkout root. */
export type Patch = { name: string; path: string };

/**
 * Bring the lockfile of the standalone `workspace` under `root` to the versions
 * of the path crates it builds, with `patch` applied as CI applies it; true when
 * it changed. Resolving without `--locked` rewrites only the entries that no
 * longer match their manifests, so registry packages keep their locked versions.
 */
export function refreshLock(root: string, workspace: string, patch?: Patch): boolean {
  const lock = join(root, workspace, "Cargo.lock");
  const before = readFileSync(lock);
  const args = ["tree", "--quiet", "--depth", "0", "--manifest-path", join(root, workspace, "Cargo.toml")];
  if (patch !== undefined) {
    args.push("--config", `patch.crates-io.${patch.name}.path='${join(root, patch.path)}'`);
  }
  execFileSync("cargo", args, { cwd: root, stdio: ["ignore", "ignore", "inherit"] });
  return !readFileSync(lock).equals(before);
}

/** The head branch of the release PR release-plz reported, or null. */
export function releaseBranch(prJson: string): string | null {
  const prs = (JSON.parse(prJson || "{}") as { prs?: { head_branch: string }[] }).prs ?? [];
  return prs.length > 0 ? prs[0].head_branch : null;
}

function git(root: string, ...args: string[]): void {
  execFileSync("git", args, { cwd: root, stdio: "inherit" });
}

/**
 * Bring the builds outside the workspace under `root` to the version its
 * workspace carries; the version and the files changed, relative to `root`.
 */
export function bringToRelease(root: string): { version: string; changed: string[] } {
  const version = (parse(readFileSync(join(root, "Cargo.toml"), "utf8")) as { workspace: { package: { version: string } } })
    .workspace.package.version;
  const names = new Set(
    (parse(readFileSync(join(root, ".config/registry-packages.toml"), "utf8")) as { packages: string[] }).packages,
  );
  const changed: string[] = [];
  const rewrite = (relative: string, update: (text: string) => string) => {
    const path = join(root, relative);
    const before = readFileSync(path, "utf8");
    const after = update(before);
    if (after !== before) {
      writeFileSync(path, after);
      changed.push(relative);
    }
  };
  for (const example of EXAMPLES) rewrite(example, (text) => updateManifest(text, names, version, example));
  for (const doc of CLIENT_DOCS) rewrite(doc, (text) => updateClientSnippet(text, version, doc));
  for (const workspace of PATH_LOCKED) {
    if (refreshLock(root, workspace)) changed.push(`${workspace}/Cargo.lock`);
  }
  for (const { workspace, patch } of PATCH_LOCKED) {
    if (refreshLock(root, workspace, patch)) changed.push(`${workspace}/Cargo.lock`);
  }
  return { version, changed };
}

/** The paths, relative to `root`, that differ from its HEAD or are untracked and not ignored. */
export function dirtyPaths(root: string): string[] {
  const status = execFileSync("git", ["status", "--porcelain=v1", "-z", "--untracked-files=all"], {
    cwd: root,
    encoding: "utf8",
  });
  // Entries are `XY path`, NUL-terminated; a rename carries its source as the
  // next entry, which is dirty too.
  return status
    .split("\0")
    .filter((entry) => entry.length > 0)
    .map((entry) => (entry.length > 3 && entry[2] === " " ? entry.slice(3) : entry));
}

/** Copy `files`, relative paths, from the `from` tree into the `into` tree. */
export function copyInto(from: string, into: string, files: string[]): void {
  for (const file of files) copyFileSync(join(from, file), join(into, file));
}

function main(): void {
  const { values } = parseArgs({
    options: { checkout: { type: "string" }, "pr-json": { type: "string" }, "prepare-from": { type: "string" } },
  });
  if (values.checkout === undefined) throw new Error("--checkout is required");
  const root = resolve(values.checkout);
  const preview = values["prepare-from"];
  if (preview !== undefined) {
    // Before the release PR is prepared: brought up in a copy the preview
    // versioned, then left uncommitted in the checkout, so release-plz takes
    // them into its one commit of the PR.
    const { version, changed } = bringToRelease(resolve(preview));
    copyInto(resolve(preview), root, changed);
    // The release PR takes every uncommitted change of the checkout, so
    // nothing but these files may differ from the source it versions.
    const stray = dirtyPaths(root).filter((path) => !changed.includes(path));
    if (stray.length > 0) throw new Error(`the checkout has other changes: ${stray.join(", ")}`);
    console.log(
      changed.length === 0
        ? `the builds outside the workspace already take ${version}`
        : `${changed.join(", ")} prepared for ${version}`,
    );
    return;
  }
  if (values["pr-json"] === undefined) throw new Error("--pr-json or --prepare-from is required");
  const branch = releaseBranch(readFileSync(values["pr-json"], "utf8"));
  if (branch === null) {
    console.log("no release PR: nothing to update");
    return;
  }
  const remote = `https://x-access-token:${process.env.GIT_TOKEN}@github.com/${REPOSITORY}.git`;
  git(root, "fetch", "--quiet", remote, `refs/heads/${branch}`);
  git(root, "checkout", "--quiet", "--detach", "FETCH_HEAD");
  const { version, changed } = bringToRelease(root);
  if (changed.length === 0) {
    console.log(`the release PR's builds outside the workspace already take ${version}`);
    return;
  }
  // The release PR's calculation disagreed with the preview's: the PR is
  // brought to its own version so it builds, and the disagreement fails the
  // job rather than passing as an ordinary second revision.
  console.log(`::error::the release PR at ${version} lacked ${changed.join(", ")}; bringing them along`);
  process.exitCode = 1;
  git(root, "add", ...changed);
  git(
    root,
    "-c",
    "user.name=sw-release-bot[bot]",
    "-c",
    "user.email=sw-release-bot[bot]@users.noreply.github.com",
    "commit",
    "--quiet",
    "-m",
    `chore(release): bring the builds outside the workspace to ${version}`,
  );
  git(root, "push", "--quiet", remote, `HEAD:refs/heads/${branch}`);
  console.log(`${changed.join(", ")} take ${version} on ${branch}`);
}

if (import.meta.main) main();
