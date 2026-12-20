// A release counts as available from the packages repository only once every
// index its clients read lists it, at its version, for every architecture.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";
import { zstdCompressSync } from "node:zlib";
import {
  debListed,
  deliveredReleases,
  type Fetch,
  missing,
  primaryLocation,
  rpmArches,
  SITE,
} from "./repo_available.ts";

const stanza = (version: string, arch: string, name = "coordinode") =>
  `Package: ${name}\nArchitecture: ${arch}\nVersion: ${version}\nFilename: pool/main/c/${name}/${name}_${version}_${arch}.deb\n`;
const primary = (entries: [string, string][]) =>
  `<metadata>${entries
    .map(([ver, arch]) => `<package type="rpm"><name>coordinode</name><arch>${arch}</arch><version epoch="0" ver="${ver}" rel="1.fc44"/></package>`)
    .join("")}</metadata>`;
const REPOMD = '<repomd><data type="primary"><location href="repodata/abc-primary.xml.zst"/></data><data type="filelists"><location href="repodata/x-filelists.xml.zst"/></data></repomd>';

describe("indexes", () => {
  test("the delivered releases come from the release's packaging manifest", () => {
    const manifest = JSON.stringify({
      platforms: {
        rpm: { distros: [{ id: "fedora", versions: ["45", "44"] }] },
        deb: { distros: [{ id: "ubuntu", codenames: ["resolute", "noble"] }, { id: "debian", codenames: ["trixie"] }] },
      },
    });
    assert.deepEqual(deliveredReleases(manifest), { deb: ["resolute", "noble", "trixie"], rpm: ["45", "44"] });
  });

  test("a manifest delivering nothing is refused, not passed", () => {
    // An empty set would read no index and report the release available.
    for (const platforms of [{}, { deb: { distros: [] }, rpm: { distros: [{ versions: ["44"] }] } }]) {
      assert.throws(() => deliveredReleases(JSON.stringify({ platforms })), /names no/);
    }
    assert.throws(
      () => deliveredReleases(JSON.stringify({ platforms: { deb: { distros: [{ codenames: "noble" }] } } })),
      /list of names/,
    );
  });

  test("the repository's own packaging manifest delivers every release it builds", () => {
    // The release builds DEB for these four distributions and RPM for these
    // two Fedora releases; the manifest is what the check expects.
    const shipped = deliveredReleases(readFileSync(new URL("../../packaging/manifest.json", import.meta.url), "utf8"));
    assert.deepEqual([...shipped.deb].sort(), ["bookworm", "noble", "resolute", "trixie"]);
    assert.deepEqual([...shipped.rpm].sort(), ["44", "45"]);
  });

  test("a Debian index lists the release only at its exact version and architecture", () => {
    const index = [stanza("0.16.0", "amd64"), stanza("0.17.0", "arm64"), stanza("0.17.0", "amd64", "other")].join("\n");
    assert.equal(debListed(index, "0.17.0", "arm64"), true);
    assert.equal(debListed(index, "0.17.0", "amd64"), false, "another package at the version is not it");
    assert.equal(debListed(index, "0.17", "arm64"), false, "a version prefix is not the version");
  });

  test("primary metadata names the architectures listed at the version", () => {
    assert.equal(primaryLocation(REPOMD), "repodata/abc-primary.xml.zst");
    assert.throws(() => primaryLocation("<repomd/>"), /no primary/);
    const listed = rpmArches(primary([["0.17.0", "x86_64"], ["0.16.0", "aarch64"]]), "0.17.0");
    assert.deepEqual([...listed], ["x86_64"]);
  });
});

describe("availability", () => {
  const delivered = { deb: ["noble"], rpm: ["44"] };
  const site = (deb: Record<string, string>, rpm: Record<string, string>): Fetch =>
    async (url) => {
      const encode = (text: string) => new TextEncoder().encode(text);
      const debMatch = /\/deb\/dists\/(\w+)\/main\/binary-(\w+)\/Packages$/.exec(url);
      if (debMatch) return encode(deb[`${debMatch[1]}/${debMatch[2]}`] ?? "");
      if (url === `${SITE}/rpm/fc44/repodata/repomd.xml`) return encode(REPOMD);
      if (url === `${SITE}/rpm/fc44/repodata/abc-primary.xml.zst`) return zstdCompressSync(Buffer.from(rpm.fc44 ?? ""));
      throw new Error(`unexpected ${url}`);
    };

  test("every delivered index listing the release is availability", async () => {
    const fetch = site(
      { "noble/amd64": stanza("0.17.0", "amd64"), "noble/arm64": stanza("0.17.0", "arm64") },
      { fc44: primary([["0.17.0", "x86_64"], ["0.17.0", "aarch64"]]) },
    );
    assert.deepEqual(await missing("0.17.0", delivered, fetch), []);
  });

  test("each index still on the previous release is named", async () => {
    // The packages repository accepted the publication, yet one Debian
    // architecture and one Fedora architecture still serve the old release.
    const fetch = site(
      { "noble/amd64": stanza("0.17.0", "amd64"), "noble/arm64": stanza("0.16.0", "arm64") },
      { fc44: primary([["0.17.0", "x86_64"], ["0.16.0", "aarch64"]]) },
    );
    assert.deepEqual(await missing("0.17.0", delivered, fetch), ["deb noble/arm64", "rpm fc44/aarch64"]);
  });
});
