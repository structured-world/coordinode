// The converter writes every row of train, test and neighbors in order,
// each prefixed with its dimension, including a corpus read in several
// slices. Run: node --test benches/vector-ann/scripts/hdf5-to-fvecs.test.ts

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import h5wasm from "h5wasm/node";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "hdf5-to-fvecs.ts");

/** Rows of a `.fvecs` / `.ivecs` file: [dimension, values] each. */
function readVecs(path: string, kind: "f32" | "i32"): number[][] {
  const buf = readFileSync(path);
  const rows: number[][] = [];
  for (let at = 0; at < buf.length; ) {
    const dim = buf.readInt32LE(at);
    at += 4;
    const row: number[] = [];
    for (let i = 0; i < dim; i += 1, at += 4) row.push(kind === "f32" ? buf.readFloatLE(at) : buf.readInt32LE(at));
    rows.push(row);
  }
  return rows;
}

function matrix(rows: number, cols: number, f: (r: number, c: number) => number): number[][] {
  return Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => f(r, c)));
}

test("converts train, test and neighbors row for row", async () => {
  const dir = mkdtempSync(join(tmpdir(), "hdf5-to-fvecs-"));
  try {
    const train = matrix(5, 3, (r, c) => r * 10 + c + 0.5);
    const queries = matrix(2, 3, (r, c) => -(r + c) - 0.25);
    const truth = matrix(2, 4, (r, c) => (r * 4 + c) % 5);

    await h5wasm.ready;
    const h5path = join(dir, "data.hdf5");
    const f = new h5wasm.File(h5path, "w");
    f.create_dataset({ name: "train", data: Float32Array.from(train.flat()), shape: [5, 3], dtype: "<f" });
    f.create_dataset({ name: "test", data: Float32Array.from(queries.flat()), shape: [2, 3], dtype: "<f" });
    f.create_dataset({ name: "neighbors", data: Int32Array.from(truth.flat()), shape: [2, 4], dtype: "<i" });
    f.close();

    // One slice for everything, and one row per slice: the same bytes.
    for (const slice of ["1048576", "1"]) {
      const prefix = `t${slice}`;
      execFileSync(
        "node",
        [SCRIPT, "--hdf5", h5path, "--out-dir", dir, "--prefix", prefix, "--slice-values", slice],
        { stdio: "pipe" },
      );
      assert.deepEqual(readVecs(join(dir, `${prefix}_base.fvecs`), "f32"), train);
      assert.deepEqual(readVecs(join(dir, `${prefix}_query.fvecs`), "f32"), queries);
      assert.deepEqual(readVecs(join(dir, `${prefix}_groundtruth.ivecs`), "i32"), truth);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("refuses a file whose neighbors do not match the queries", async () => {
  const dir = mkdtempSync(join(tmpdir(), "hdf5-to-fvecs-"));
  try {
    await h5wasm.ready;
    const h5path = join(dir, "bad.hdf5");
    const f = new h5wasm.File(h5path, "w");
    f.create_dataset({ name: "train", data: new Float32Array(6), shape: [2, 3], dtype: "<f" });
    f.create_dataset({ name: "test", data: new Float32Array(6), shape: [2, 3], dtype: "<f" });
    f.create_dataset({ name: "neighbors", data: new Int32Array(3), shape: [3, 1], dtype: "<i" });
    f.close();

    assert.throws(
      () => execFileSync("node", [SCRIPT, "--hdf5", h5path, "--out-dir", dir, "--prefix", "t"], { stdio: "pipe" }),
      /neighbors rows 3 != query rows 2/,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
