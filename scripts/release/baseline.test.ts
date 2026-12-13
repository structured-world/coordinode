// The API baseline is the published release, built as it was released.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, test } from "node:test";
import { parse } from "smol-toml";
import { ENGINE, prepareBaseline } from "./baseline.ts";

type Files = Record<string, string>;

/** A published archive: `<name>-<version>/` holding `files`, gzipped tar. */
function archive(name: string, version: string, files: Files): Uint8Array {
  const dir = mkdtempSync(join(tmpdir(), "coordinode-baseline-archive-"));
  try {
    const root = join(dir, `${name}-${version}`);
    mkdirSync(join(root, "src"), { recursive: true });
    for (const [path, text] of Object.entries(files)) writeFileSync(join(root, path), text);
    const out = join(dir, "out.crate");
    execFileSync("tar", ["-czf", out, "-C", dir, `${name}-${version}`]);
    return new Uint8Array(readFileSync(out));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const sha = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");
// Plain objects: the TOML reader builds null-prototype tables.
const read = <T>(path: string): T => JSON.parse(JSON.stringify(parse(readFileSync(path, "utf8")))) as T;

/** The registry as the release left it: `first` and `second` at 0.13.0. */
function registry(tampered = false) {
  const first = archive("first", "0.13.0", {
    "Cargo.toml": `[package]\nname = "first"\nversion = "0.13.0"\n\n[dependencies.lsm-tree]\nversion = "8"\npackage = "${ENGINE}"\n`,
    "Cargo.lock": `version = 4\n[[package]]\nname = "${ENGINE}"\nversion = "8.0.0"\n`,
    "src/lib.rs": "",
  });
  const second = archive("second", "0.13.0", {
    "Cargo.toml": `[package]\nname = "second"\nversion = "0.13.0"\n\n[dependencies]\nfirst = "=0.13.0"\nserde = "1"\n`,
    "src/lib.rs": "",
  });
  const archives: Record<string, Uint8Array> = { first, second };
  const read = async (path: string) => {
    const [, name, version] = path.split("/");
    if (!(name in archives)) return null;
    if (version === undefined) {
      return { versions: [{ num: "0.12.0", yanked: false }, { num: "0.13.0", yanked: false }] };
    }
    return { version: { checksum: tampered && name === "second" ? "0".repeat(64) : sha(archives[name]) } };
  };
  const fetchArchive = async (name: string) => archives[name];
  return { read, fetchArchive };
}

describe("API baseline", () => {
  test("the release's libraries require each other by path and its engine version", async () => {
    // Fresh resolution would take the engine's later release; the baseline
    // holds the version the release locked and keeps every other requirement.
    const out = mkdtempSync(join(tmpdir(), "coordinode-baseline-"));
    try {
      const registered = registry();
      const manifest = await prepareBaseline(["first", "second"], out, registered.read, registered.fetchArchive);
      assert.equal(manifest, join(out, "Cargo.toml"));
      const workspace = read<{ workspace: { members: string[] } }>(join(out, "Cargo.toml"));
      assert.deepEqual(workspace.workspace.members, ["first-0.13.0", "second-0.13.0"]);
      const first = read<{ dependencies: Record<string, Record<string, string>> }>(
        join(out, "first-0.13.0/Cargo.toml"),
      );
      assert.deepEqual(first.dependencies["lsm-tree"], { version: "=8.0.0", package: ENGINE });
      const second = read<{ dependencies: Record<string, unknown> }>(join(out, "second-0.13.0/Cargo.toml"));
      assert.deepEqual(second.dependencies.first, { version: "=0.13.0", path: "../first-0.13.0" });
      assert.equal(second.dependencies.serde, "1");
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });

  test("an archive whose checksum differs from the registry's is refused", async () => {
    const out = mkdtempSync(join(tmpdir(), "coordinode-baseline-"));
    try {
      const registered = registry(true);
      await assert.rejects(
        prepareBaseline(["first", "second"], out, registered.read, registered.fetchArchive),
        /checksum/,
      );
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });

  test("a yanked member or no release means no baseline", async () => {
    const out = mkdtempSync(join(tmpdir(), "coordinode-baseline-"));
    try {
      const none = await prepareBaseline(["first"], out, async () => null, async () => assert.fail("no download"));
      assert.equal(none, null);
      const yanked = await prepareBaseline(
        ["first"],
        out,
        async () => ({ versions: [{ num: "0.13.0", yanked: true }] }),
        async () => assert.fail("no download"),
      );
      assert.equal(yanked, null);
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });
});
