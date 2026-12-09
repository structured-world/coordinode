// Convert an ann-benchmarks / VDBBench HDF5 dataset to the Texmex
// `.fvecs` / `.ivecs` triplet the bench binaries read.
//
// The HDF5 file carries `train` (N x D float32, the base vectors), `test`
// (Q x D float32, the queries) and `neighbors` (Q x K int32, the exact
// nearest-neighbour ids). Written to --out-dir:
//
//   <prefix>_base.fvecs  <prefix>_query.fvecs  <prefix>_groundtruth.ivecs
//
// Each row is an int32 dimension followed by that many float32 (`.fvecs`)
// or int32 (`.ivecs`) values, little-endian.
//
//   node hdf5-to-fvecs.ts --hdf5 <file> --out-dir <dir> --prefix <name>
//        [--train-key train] [--test-key test] [--neighbors-key neighbors]

import { closeSync, existsSync, mkdirSync, openSync, statSync, writeSync } from "node:fs";
import { endianness } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import type { Dataset } from "h5wasm/node";
import { dataset, openHdf5, rowsF32, rowsI32, shape2d } from "../../../scripts/lib/hdf5.ts";

// Values are copied straight from the typed arrays, whose byte order is
// the host's; the format is little-endian.
if (endianness() !== "LE") throw new Error("a little-endian host is required");

const { values: args } = parseArgs({
  options: {
    hdf5: { type: "string" },
    "out-dir": { type: "string" },
    prefix: { type: "string" },
    "train-key": { type: "string", default: "train" },
    "test-key": { type: "string", default: "test" },
    "neighbors-key": { type: "string", default: "neighbors" },
    // Values read per slice: bounds the heap use (16 Mi values ~ 64 MiB).
    "slice-values": { type: "string", default: String(16 * 1024 * 1024) },
  },
});
const hdf5 = args.hdf5;
const outDir = args["out-dir"];
const prefix = args.prefix;
if (hdf5 === undefined || outDir === undefined || prefix === undefined) {
  throw new Error("usage: hdf5-to-fvecs.ts --hdf5 <file> --out-dir <dir> --prefix <name>");
}
if (!existsSync(hdf5)) throw new Error(`input not found: ${hdf5}`);
mkdirSync(outDir, { recursive: true });

const SLICE_VALUES = Number(args["slice-values"]);
if (!Number.isInteger(SLICE_VALUES) || SLICE_VALUES <= 0) {
  throw new Error(`--slice-values must be a positive integer, got ${args["slice-values"]}`);
}

function writeRows(path: string, ds: Dataset, kind: "f32" | "i32"): void {
  const [rows, cols] = shape2d(ds);
  const perSlice = Math.max(1, Math.floor(SLICE_VALUES / Math.max(1, cols)));
  const fd = openSync(path, "w");
  try {
    for (let start = 0; start < rows; start += perSlice) {
      const end = Math.min(rows, start + perSlice);
      const values = kind === "f32" ? rowsF32(ds, start, end) : rowsI32(ds, start, end);
      const n = end - start;
      const out = Buffer.allocUnsafe(n * (4 + cols * 4));
      const src = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
      for (let r = 0; r < n; r += 1) {
        const at = r * (4 + cols * 4);
        out.writeInt32LE(cols, at);
        out.set(src.subarray(r * cols * 4, (r + 1) * cols * 4), at + 4);
      }
      writeSync(fd, out);
    }
  } finally {
    closeSync(fd);
  }
  const mb = (statSync(path).size / 1e6).toFixed(1);
  console.log(`wrote ${path} (${rows} x ${cols}, ${mb} MB)`);
}

const file = await openHdf5(hdf5);
try {
  console.log(`opening ${hdf5}, keys = ${file.keys().join(", ")}`);
  const train = dataset(file, args["train-key"]);
  const test = dataset(file, args["test-key"]);
  const neighbors = dataset(file, args["neighbors-key"]);
  const [nTrain, dTrain] = shape2d(train);
  const [nTest, dTest] = shape2d(test);
  const [nTruth, k] = shape2d(neighbors);
  if (dTrain !== dTest) throw new Error(`train dim ${dTrain} != test dim ${dTest}`);
  if (nTruth !== nTest) throw new Error(`neighbors rows ${nTruth} != query rows ${nTest}`);
  console.log(`train ${nTrain} x ${dTrain}, test ${nTest} x ${dTest}, neighbors ${nTruth} x ${k}`);

  writeRows(join(outDir, `${prefix}_base.fvecs`), train, "f32");
  writeRows(join(outDir, `${prefix}_query.fvecs`), test, "f32");
  writeRows(join(outDir, `${prefix}_groundtruth.ivecs`), neighbors, "i32");
} finally {
  file.close();
}
console.log("done.");
