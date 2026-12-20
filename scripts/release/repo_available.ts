// Whether a release's packages are available from the packages repository, as
// its clients see it: every served Debian distribution lists `coordinode` at
// the version for both architectures in its `Packages` index, and every served
// Fedora release lists it for both architectures in its primary metadata.
//
// The repository re-signs RPMs, so a package is matched by name, version and
// architecture from the index, never by the checksum of the file the release
// attached. The distributions expected are the ones this release delivers,
// from its own `packaging/manifest.json`, in both built architectures.
//
// Usage: node scripts/release/repo_available.ts --version 0.17.0
//          --manifest packaging/manifest.json [--wait 3600]
// With --wait, retries until every index lists the release or the wait ends.
import { readFileSync } from "node:fs";
import { zstdDecompressSync } from "node:zlib";
import { parseArgs } from "node:util";

export const SITE = "https://repo.sw.foundation";
// The architectures the release builds each package for.
export const DEB_ARCHES = ["amd64", "arm64"];
export const RPM_ARCHES = ["x86_64", "aarch64"];
const PACKAGE = "coordinode";

export type Fetch = (url: string) => Promise<Uint8Array>;
export type Delivered = { deb: string[]; rpm: string[] };

interface Manifest {
  platforms?: {
    deb?: { distros?: { codenames?: unknown }[] };
    rpm?: { distros?: { versions?: unknown }[] };
  };
}

/**
 * The Debian codenames and Fedora releases a release delivers, from its
 * packaging manifest. A manifest naming none of either is refused: an empty
 * set would pass without reading a single index.
 */
export function deliveredReleases(manifestJson: string): Delivered {
  const manifest = JSON.parse(manifestJson) as Manifest;
  const strings = (values: unknown, what: string): string[] => {
    if (!Array.isArray(values) || !values.every((v) => typeof v === "string" && v.length > 0)) {
      throw new Error(`packaging manifest: ${what} must be a list of names`);
    }
    return values as string[];
  };
  const deb = (manifest.platforms?.deb?.distros ?? []).flatMap((d) => strings(d.codenames, "deb codenames"));
  const rpm = (manifest.platforms?.rpm?.distros ?? []).flatMap((d) => strings(d.versions, "rpm versions"));
  if (deb.length === 0 || rpm.length === 0) {
    throw new Error("packaging manifest names no Debian distribution or no Fedora release");
  }
  return { deb, rpm };
}

/** Whether a Debian `Packages` index lists `coordinode` at `version` for `arch`. */
export function debListed(index: string, version: string, arch: string): boolean {
  return index.split(/\n\s*\n/).some((stanza) => {
    const field = (name: string) => new RegExp(`^${name}: (.*)$`, "m").exec(stanza)?.[1]?.trim();
    return field("Package") === PACKAGE && field("Version") === version && field("Architecture") === arch;
  });
}

/** The location of the primary metadata a `repomd.xml` names. */
export function primaryLocation(repomd: string): string {
  const match = /<data type="primary">[\s\S]*?<location href="([^"]+)"/.exec(repomd);
  if (match === null) throw new Error("repomd.xml names no primary metadata");
  return match[1];
}

/** The architectures for which primary metadata lists `coordinode` at `version`. */
export function rpmArches(primary: string, version: string): Set<string> {
  const arches = new Set<string>();
  for (const pkg of primary.split("<package ").slice(1)) {
    const name = /<name>([^<]*)<\/name>/.exec(pkg)?.[1];
    const arch = /<arch>([^<]*)<\/arch>/.exec(pkg)?.[1];
    const ver = /<version [^>]*\bver="([^"]*)"/.exec(pkg)?.[1];
    if (name === PACKAGE && ver === version && arch !== undefined) arches.add(arch);
  }
  return arches;
}

/** What the repository does not yet list of `delivered` at `version`; empty when it lists all of it. */
export async function missing(version: string, delivered: Delivered, fetch: Fetch): Promise<string[]> {
  const text = async (url: string) => new TextDecoder().decode(await fetch(url));
  const gaps: string[] = [];
  for (const dist of delivered.deb) {
    for (const arch of DEB_ARCHES) {
      const index = await text(`${SITE}/deb/dists/${dist}/main/binary-${arch}/Packages`);
      if (!debListed(index, version, arch)) gaps.push(`deb ${dist}/${arch}`);
    }
  }
  for (const release of delivered.rpm) {
    const base = `${SITE}/rpm/fc${release}`;
    const location = primaryLocation(await text(`${base}/repodata/repomd.xml`));
    const raw = await fetch(`${base}/${location}`);
    const primary = new TextDecoder().decode(location.endsWith(".zst") ? zstdDecompressSync(raw) : raw);
    const listed = rpmArches(primary, version);
    for (const arch of RPM_ARCHES) if (!listed.has(arch)) gaps.push(`rpm fc${release}/${arch}`);
  }
  return gaps;
}

async function httpFetch(url: string): Promise<Uint8Array> {
  // A fresh copy each time: the site sits behind a CDN that may hold an index.
  const response = await globalThis.fetch(url, { cache: "no-store", headers: { "cache-control": "no-cache" } });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: { version: { type: "string" }, manifest: { type: "string" }, wait: { type: "string" } },
  });
  if (values.version === undefined || values.manifest === undefined) {
    throw new Error("--version and --manifest are required");
  }
  const delivered = deliveredReleases(readFileSync(values.manifest, "utf8"));
  const deadline = Date.now() + Number(values.wait ?? "0") * 1000;
  for (;;) {
    let gaps: string[];
    try {
      gaps = await missing(values.version, delivered, httpFetch);
    } catch (error) {
      gaps = [`unreadable: ${(error as Error).message}`];
    }
    if (gaps.length === 0) {
      console.log(`${PACKAGE} ${values.version} is listed in every served index`);
      return;
    }
    if (Date.now() >= deadline) {
      throw new Error(`${PACKAGE} ${values.version} is not available: ${gaps.join(", ")}`);
    }
    console.log(`not yet: ${gaps.join(", ")}`);
    await new Promise((resolve) => setTimeout(resolve, 60_000));
  }
}

if (import.meta.main) await main();
