// Reading the 2-D numeric arrays of an ann-benchmarks HDF5 file: a
// dataset's shape, and its rows in slices, so a corpus larger than the
// WebAssembly heap is read a slice at a time.

import { resolve } from "node:path";
import h5wasm, { Dataset, type File } from "h5wasm/node";

export async function openHdf5(path: string): Promise<File> {
  await h5wasm.ready;
  // The Node build reads the host file system directly; an absolute path
  // keeps the lookup independent of the module's own working directory.
  return new h5wasm.File(resolve(path), "r");
}

export function dataset(file: File, key: string): Dataset {
  const entity = file.get(key);
  if (!(entity instanceof Dataset)) {
    throw new Error(`${file.filename}: no dataset '${key}' (keys: ${file.keys().join(", ")})`);
  }
  return entity;
}

/** Rows and columns of a 2-D dataset. */
export function shape2d(ds: Dataset): [number, number] {
  const shape = ds.shape;
  if (shape === null || shape.length !== 2) {
    throw new Error(`${ds.path}: expected a 2-D dataset, shape ${JSON.stringify(shape)}`);
  }
  return [shape[0] ?? 0, shape[1] ?? 0];
}

function numeric(ds: Dataset, data: unknown): ArrayLike<number> {
  if (
    data instanceof Float32Array ||
    data instanceof Float64Array ||
    data instanceof Int32Array ||
    data instanceof Uint32Array ||
    data instanceof Int16Array ||
    data instanceof Uint16Array ||
    data instanceof Int8Array ||
    data instanceof Uint8Array
  ) {
    return data;
  }
  if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
    return Float64Array.from(data, (v) => Number(v));
  }
  throw new Error(`${ds.path}: dtype ${JSON.stringify(ds.dtype)} is not a numeric array`);
}

/** Rows `[start, end)` as float32, row-major. */
export function rowsF32(ds: Dataset, start: number, end: number): Float32Array {
  const data = numeric(ds, ds.slice([[start, end], []]));
  return data instanceof Float32Array ? data : Float32Array.from(data);
}

/** Rows `[start, end)` as int32, row-major. Ids beyond int32 are refused:
 * the `.ivecs` layout cannot hold them. */
export function rowsI32(ds: Dataset, start: number, end: number): Int32Array {
  const data = numeric(ds, ds.slice([[start, end], []]));
  if (data instanceof Int32Array) return data;
  const out = new Int32Array(data.length);
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i] ?? 0;
    if (!Number.isInteger(v) || v < -(2 ** 31) || v >= 2 ** 31) {
      throw new Error(`${ds.path}: value ${v} does not fit int32`);
    }
    out[i] = v;
  }
  return out;
}

/** Every value of a (small) dataset as float64, flattened. */
export function allF64(ds: Dataset): Float64Array {
  const data = numeric(ds, ds.value);
  return data instanceof Float64Array ? data : Float64Array.from(data);
}

/** A numeric attribute of the file or a dataset, or null when absent. */
export function numberAttr(holder: File | Dataset, name: string): number | null {
  if (!(name in holder.attrs)) return null;
  const v = holder.get_attribute(name, true);
  return typeof v === "number" ? v : null;
}
