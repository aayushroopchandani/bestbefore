/**
 * ONNX Runtime Web's session for the detector: the runtime, the backend, the
 * pinned shape, the warm-up, and the run itself (docs/m2c-live-boxes.md,
 * "Where it runs"; S4).
 *
 * onnxruntime-web 1.31.1's default import is its JSEP build: WebGPU and
 * WebAssembly in one runtime (ort-wasm-simd-threaded.jsep.wasm, 28.2 MiB).
 * Its `onnxruntime-web/webgpu` import is the native WebGPU build (an
 * asyncify .wasm, 27.4 MiB), whose buffer cache can be set (S4). The worker
 * imports the one its config asks for, when it starts.
 *
 * No React and no app state: this folder is the part Scanify can take.
 */
import type * as Ort from "onnxruntime-web";
import type { InferenceSession, Tensor } from "onnxruntime-web";
import { INPUT_BUFFER_USAGE } from "./gpuLetterbox";
import type { InputLayout } from "./options";
import { outputDims, sessionOptions } from "./options";
import type { DetectorConfig, GpuInfo } from "./types";

export type OrtModule = typeof Ort;

/** The runtime the config asks for: the native WebGPU build, or JSEP's. */
export function loadRuntime(config: DetectorConfig): Promise<OrtModule> {
  return config.backend === "webgpu" && config.runtime === "native" ? import("onnxruntime-web/webgpu")
    : import("onnxruntime-web");
}

/** ONNX Runtime's WebAssembly threads: the asked number, or its own
 *  default (half the cores, 4 at most); always 1 without cross-origin
 *  isolation, which threads need (SharedArrayBuffer). */
export function wasmThreads(asked: number | undefined, cores: number, isolated: boolean): number {
  if (!isolated) return 1;
  return asked && asked > 0 ? asked : Math.min(4, Math.ceil(cores / 2));
}

/** The lines of ONNX Runtime's build log that say where nodes run. */
export function placementLines(lines: string[]): string[] {
  const out: string[] = [];
  let inList = false;
  for (const line of lines) {
    if (/placed on \[|not assigned to the preferred|Node placements/.test(line)) {
      out.push(line.trim());
      inList = /Node\(s\) placed on/.test(line);
    } else if (inList && /^\s*\S.*\(.+\)\s*$/.test(line.replace(/^\[[^\]]*\]\s*/, ""))) {
      out.push(line.trim());
    } else {
      inList = false;
    }
  }
  return out;
}

interface Built {
  session: InferenceSession;
  buildMs: number;
  threads: number;
  gpu: GpuInfo | null;
  log: string[];
}

/** A session for `model` on `ort` (sessionOptions: every free dimension
 *  pinned). With `logPlacement`, its verbose log is caught while it builds. */
export async function buildSession(ort: OrtModule, model: Uint8Array, config: DetectorConfig, cores: number,
  isolated: boolean): Promise<Built> {
  ort.env.wasm.wasmPaths = config.wasmPaths;
  ort.env.wasm.proxy = false; // the worker is the proxy; ONNX Runtime's own would nest a worker in it
  const threads = wasmThreads(config.threads, cores, isolated);
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = "warning";

  const log: string[] = [];
  const restore = config.logPlacement ? catchConsole(log) : () => {};
  const t0 = performance.now();
  let session: InferenceSession;
  try {
    session = await ort.InferenceSession.create(model, sessionOptions(config));
  } finally {
    restore();
  }
  const buildMs = performance.now() - t0;
  return { session, buildMs, threads, gpu: config.backend === "webgpu" ? await gpuInfo(ort) : null, log };
}

/** One run of the model: the input as the layout says (floats, or the
 *  canvas's RGBA bytes), the output read back to the CPU. With O5's shader
 *  the input is already on the GPU, in `inputBuffer`, and a run needs none
 *  (a warm-up still writes one in). */
export interface Runner {
  run(input?: Float32Array | Uint8Array): Promise<{ data: Float32Array; dims: readonly number[] }>;
  inputBuffer?: GPUBuffer;
  dispose(): void;
}

// WebGPU's buffer usage and map mode flags (the WebGPU spec's values):
// TypeScript's worker library types the objects but doesn't declare the constants.
const MAP_READ = 0x0001;
const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const STORAGE = 0x0080;
const MAP_MODE_READ = 0x0001;

/**
 * The model's runs. Without graph capture, a CPU tensor in and ONNX
 * Runtime's own read-back (as S2 and S3). With it (O4), three GPU buffers
 * made once: the input, written each run (writeBuffer), the output, which
 * the captured commands write, and one buffer the output is copied into and
 * read from, reused every run. Capture needs the input and output to be the
 * same buffers every run; ONNX Runtime submits its replayed commands before
 * run() returns, so the copy after them reads this run's output (the bench's
 * boxes against an uncaptured run's check it). With O5's shader, one GPU
 * buffer made once for the input, which the shader writes on ONNX Runtime's
 * own device before each run, and ONNX Runtime's read-back for the output.
 */
export async function makeRunner(ort: OrtModule, session: InferenceSession, layout: InputLayout,
  config: DetectorConfig): Promise<Runner> {
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (config.canvas === "shader") {
    if (layout.type !== "float32") throw new Error("the shader letterbox writes floats: a uint8 file (O3) takes bytes");
    const device = await ort.env.webgpu.device;
    const inBuffer = device.createBuffer({ size: layout.bytes, usage: INPUT_BUFFER_USAGE, label: "detector input (O5)" });
    const x = ort.Tensor.fromGpuBuffer(inBuffer, { dataType: "float32", dims: layout.dims });
    return {
      inputBuffer: inBuffer,
      async run(input) {
        if (input) device.queue.writeBuffer(inBuffer, 0, input as BufferSource);
        const outputs = await session.run({ [inputName]: x });
        const y = outputs[outputName];
        const data = (await y.getData()) as Float32Array;
        const dims = y.dims;
        for (const v of Object.values(outputs)) v.dispose();
        return { data, dims };
      },
      dispose() {
        inBuffer.destroy();
      },
    };
  }
  if (!config.graphCapture) {
    return {
      async run(input) {
        if (!input) throw new Error("a run on the CPU's input needs that input");
        const x = new ort.Tensor(layout.type, input, layout.dims);
        const outputs = await session.run({ [inputName]: x });
        const y = outputs[outputName];
        const data = (await y.getData()) as Float32Array;
        const dims = y.dims;
        for (const v of Object.values(outputs)) v.dispose();
        return { data, dims };
      },
      dispose() {},
    };
  }
  const device = await ort.env.webgpu.device;
  const meta = session.outputMetadata.find((m) => m.name === outputName);
  const channels = meta && meta.isTensor && typeof meta.shape[1] === "number" ? meta.shape[1] : NaN;
  if (!Number.isInteger(channels)) throw new Error(`the output's channels aren't fixed: ${JSON.stringify(meta)}`);
  const dims = outputDims(channels, config.inputWidth, config.inputHeight);
  const outBytes = 4 * dims[0] * dims[1] * dims[2];
  const inBuffer = device.createBuffer({ size: layout.bytes, usage: STORAGE | COPY_DST, label: "detector input" });
  const outBuffer = device.createBuffer({ size: outBytes, usage: STORAGE | COPY_SRC, label: "detector output" });
  const readBuffer = device.createBuffer({ size: outBytes, usage: MAP_READ | COPY_DST, label: "detector read-back" });
  const x = ort.Tensor.fromGpuBuffer(inBuffer, { dataType: layout.type, dims: layout.dims });
  const y: Tensor = ort.Tensor.fromGpuBuffer(outBuffer, { dataType: "float32", dims });
  return {
    async run(input) {
      if (!input) throw new Error("graph capture's run writes its input in: it needs one");
      device.queue.writeBuffer(inBuffer, 0, input as BufferSource);
      await session.run({ [inputName]: x }, { [outputName]: y });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(outBuffer, 0, readBuffer, 0, outBytes);
      device.queue.submit([encoder.finish()]);
      await readBuffer.mapAsync(MAP_MODE_READ);
      const data = new Float32Array(readBuffer.getMappedRange().slice(0));
      readBuffer.unmap();
      return { data, dims };
    },
    dispose() {
      inBuffer.destroy();
      outBuffer.destroy();
      readBuffer.destroy();
    },
  };
}

/** Runs the model on a grey input `n` times, the first being the cold run
 *  (WebGPU compiles its shaders then; with graph capture the next runs
 *  record and then replay it). Returns each run's ms. */
export async function warmUp(runner: Runner, layout: InputLayout, n: number): Promise<number[]> {
  const grey = layout.type === "uint8" ? new Uint8Array(layout.bytes).fill(114)
    : new Float32Array(layout.bytes / 4).fill(114 / 255);
  const ms: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    await runner.run(grey);
    ms.push(performance.now() - t0);
  }
  return ms;
}

export function ortVersion(ort: OrtModule): string {
  return ort.env.versions.web ?? "unknown";
}

/** The adapter ONNX Runtime's WebGPU backend chose: JSEP sets
 *  env.webgpu.adapter; the native build sets only env.webgpu.device, whose
 *  adapterInfo and features say the same. */
async function gpuInfo(ort: OrtModule): Promise<GpuInfo | null> {
  type Info = Partial<Record<"vendor" | "architecture" | "device" | "description", string>>;
  let adapter = ort.env.webgpu.adapter as unknown as { info?: Info; features?: Iterable<string> } | undefined;
  if (!adapter) {
    const device = (await Promise.resolve(ort.env.webgpu.device).catch(() => undefined)) as
      | { adapterInfo?: Info; features?: Iterable<string> } | undefined;
    adapter = device ? { info: device.adapterInfo, features: device.features } : undefined;
  }
  if (!adapter) return null;
  const features = [...(adapter.features ?? [])].sort();
  const info = adapter.info ?? {};
  return {
    vendor: info.vendor ?? "", architecture: info.architecture ?? "", device: info.device ?? "",
    description: info.description ?? "", features, shaderF16: features.includes("shader-f16"),
  };
}

/** console.log/info/warn/error also copied into `into`, until the returned
 *  function is called. ONNX Runtime's WebAssembly prints its log there. */
function catchConsole(into: string[]): () => void {
  const names = ["log", "info", "warn", "error", "debug"] as const;
  const original = names.map((n) => console[n]);
  names.forEach((n, i) => {
    console[n] = (...args: unknown[]) => {
      into.push(args.map(String).join(" "));
      original[i].apply(console, args);
    };
  });
  return () => names.forEach((n, i) => (console[n] = original[i]));
}
