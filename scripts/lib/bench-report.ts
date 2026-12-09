// Pieces of the bench report schema shared by the result converters: the
// git block and the hardware fingerprint, filled the way the Rust bench
// harness (crates/coordinode-bench) fills them.

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { cpus, machine, release, totalmem, type } from "node:os";

export interface GitBlock {
  sha: string;
  sha_short: string;
  branch: string;
  dirty: boolean;
  commit_date: string;
}

export interface HardwareFingerprint {
  cpu_brand: string;
  cpu_cores: number;
  cpu_threads: number;
  ram_gb: number;
  os_name: string;
  os_version: string;
  arch: string;
}

/** `git -C <repo> <args>`, stdout trimmed; read-only, so no optional locks. */
export function git(repo: string, ...args: string[]): string {
  return execFileSync("git", ["-C", repo, ...args], {
    encoding: "utf8",
    env: { ...process.env, GIT_OPTIONAL_LOCKS: "0" },
  }).trim();
}

/** The git block of the checkout at `repo`, for commit `sha` (HEAD when
 * absent). */
export function gitBlock(repo: string, sha?: string): GitBlock {
  const full = sha ?? git(repo, "rev-parse", "HEAD");
  return {
    sha: full,
    sha_short: full.slice(0, 7),
    branch: git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
    dirty: git(repo, "status", "--porcelain") !== "",
    commit_date: git(repo, "show", "-s", "--format=%cI", full),
  };
}

function readOptional(path: string): string | null {
  try {
    return readFileSync(path, "utf8");
  } catch {
    return null;
  }
}

/** Physical cores: distinct (package, core) pairs of /proc/cpuinfo. */
function physicalCores(cpuinfo: string): number | null {
  const pairs = new Set<string>();
  let pkg = "";
  for (const line of cpuinfo.split("\n")) {
    const [k, v] = line.split(":").map((s) => s.trim());
    if (k === "physical id") pkg = v ?? "";
    else if (k === "core id") pairs.add(`${pkg}/${v ?? ""}`);
  }
  return pairs.size > 0 ? pairs.size : null;
}

function osRelease(): Record<string, string> {
  const out: Record<string, string> = {};
  const text = readOptional("/etc/os-release");
  if (text === null) return out;
  for (const line of text.split("\n")) {
    const eq = line.indexOf("=");
    if (eq > 0) out[line.slice(0, eq)] = line.slice(eq + 1).trim().replace(/^"|"$/g, "");
  }
  return out;
}

/** CPU model, core and thread counts, memory, OS and architecture. Never
 * the host name: results are published. */
export function hardwareFingerprint(): HardwareFingerprint {
  const threads = cpus().length;
  const cpuinfo = readOptional("/proc/cpuinfo");
  const os = osRelease();
  const arch = machine();
  return {
    cpu_brand: cpus()[0]?.model.trim() ?? "",
    cpu_cores: (cpuinfo !== null ? physicalCores(cpuinfo) : null) ?? threads,
    cpu_threads: threads,
    ram_gb: Math.floor(totalmem() / 1024 ** 3),
    os_name: os.NAME ?? type(),
    os_version: os.VERSION_ID ?? release(),
    // The Rust target names: `aarch64`, not the kernel's `arm64`.
    arch: arch === "arm64" ? "aarch64" : arch,
  };
}

/** UTC timestamp `YYYYMMDD-HHMMSS` for a report file name. */
export function fileStamp(date: Date): string {
  return date.toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
}
