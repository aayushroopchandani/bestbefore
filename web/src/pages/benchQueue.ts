/**
 * The benches' options, and the queue of benches a link can carry (S2):
 *   queue=kind:set:variant:backend[:threads[:flag...]],...
 * S4 adds flags after the threads, each changing one thing from S3's app:
 *   native          WebGPU on ONNX Runtime Web's native build, not JSEP
 *   cache-<mode>    the native build's storage buffer cache (bucket, simple,
 *                   disabled, lazyRelease)
 *   capture         graph capture, input and output in GPU buffers (O4)
 *   gpu-canvas      the letterbox drawn on a canvas on the GPU
 *   shader          the letterbox in a compute shader, no canvas (O5)
 *   camera          camera-like frames (frameRect): S3's camera frames,
 *                   unlike decoded photos, sit on the GPU
 * (`frames=camera` in the link sets the last for every entry.)
 */
import type { Backend, BufferCache, CanvasKind, Runtime } from "../detector/types";
import { contain } from "../live/fit";

/** What a bench is fed: photos as decoded (S2), or each photo fitted into
 *  an upright camera-sized frame on the GPU, as a camera frame is (S4). */
export type Frames = "photo" | "camera";

export interface BenchOptions {
  kind: "parity" | "speed";
  set: string;
  variant: string;
  backend: Backend;
  threads: number; // WebAssembly threads, 0: ONNX Runtime's default
  limit: number; // the set's first N photos, 0: all
  pixelChecks: number; // parity: the first N photos' inputs checked against Ultralytics'
  runtime: Runtime;
  bufferCache?: BufferCache;
  graphCapture: boolean;
  canvas: CanvasKind;
  frames: Frames;
}

/** Both phones' back cameras gave 1,920 x 1,080 frames, upright (S2). */
export const CAMERA_FRAME: [number, number] = [1080, 1920];

const CACHES: readonly BufferCache[] = ["bucket", "simple", "disabled", "lazyRelease"];

/** One queue entry over `base`: an empty field keeps the base's value; an
 *  unknown kind, backend or flag is refused, never guessed. */
export function parseEntry(entry: string, base: BenchOptions): BenchOptions {
  const [kind, set, variant, backend, threads, ...flags] = entry.split(":");
  if (kind && kind !== "parity" && kind !== "speed") throw new Error(`"${kind}" isn't a bench (parity or speed)`);
  if (backend && backend !== "webgpu" && backend !== "wasm") throw new Error(`"${backend}" isn't a backend (webgpu or wasm)`);
  const o: BenchOptions = {
    ...base, kind: (kind || base.kind) as BenchOptions["kind"], set: set || base.set, variant: variant || base.variant,
    backend: (backend || base.backend) as Backend, threads: threads ? Number(threads) : base.threads,
  };
  for (const f of flags) {
    const cache = f.startsWith("cache-") ? CACHES.find((c) => c === f.slice(6)) : undefined;
    if (f === "native") o.runtime = "native";
    else if (f === "capture") o.graphCapture = true;
    else if (f === "gpu-canvas") o.canvas = "gpu";
    else if (f === "shader") o.canvas = "shader";
    else if (f === "camera") o.frames = "camera";
    else if (cache) o.bufferCache = cache;
    else throw new Error(`"${f}" isn't a bench flag (native, cache-<mode>, capture, gpu-canvas, shader, camera)`);
  }
  return o;
}

/** A link's `canvas=` as Bench and Live take it: `gpu`, `shader` (O5), or
 *  the CPU's canvas, S3's, for anything else. */
export function canvasParam(value: string | null): CanvasKind {
  return value === "gpu" || value === "shader" ? value : "cpu";
}

/** What a configuration changes from S3's app, in words, for records and titles. */
export function configName(o: BenchOptions): string {
  const parts: string[] = [];
  if (o.backend === "webgpu") {
    parts.push(o.runtime);
    if (o.bufferCache) parts.push(`cache-${o.bufferCache}`);
    if (o.graphCapture) parts.push("capture");
  } else {
    parts.push(o.threads > 0 ? `${o.threads} thread${o.threads > 1 ? "s" : ""}` : "default threads");
  }
  if (o.canvas === "gpu") parts.push("gpu-canvas");
  if (o.canvas === "shader") parts.push("shader");
  return parts.join(" ");
}

/** Where a photo goes in a camera-like frame: shown whole (contain), centred, in whole pixels. */
export function frameRect(photoWidth: number, photoHeight: number, frameWidth: number,
  frameHeight: number): { x: number; y: number; width: number; height: number } {
  const fit = contain(photoWidth, photoHeight, frameWidth, frameHeight);
  const width = Math.round(photoWidth * fit.scale);
  const height = Math.round(photoHeight * fit.scale);
  return { x: Math.round((frameWidth - width) / 2), y: Math.round((frameHeight - height) / 2), width, height };
}
