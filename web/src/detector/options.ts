/**
 * What a detector configuration asks of ONNX Runtime Web, and the input a
 * model file takes (docs/m2c-live-boxes.md, S4). Pure: the session and the
 * worker use it, and the page may too without loading ONNX Runtime.
 *
 * No React and no app state: this folder is the part Scanify can take.
 */
import type { InferenceSession } from "onnxruntime-web";
import type { DetectorConfig } from "./types";

/** The session's options: every free dimension pinned (batch 1, the
 *  input's height and width) so ONNX Runtime optimises for fixed shapes;
 *  the native runtime's buffer cache when asked; with graph capture the
 *  output stays in a GPU buffer, as capture requires. */
export function sessionOptions(c: DetectorConfig): InferenceSession.SessionOptions {
  const native = c.backend === "webgpu" && c.runtime === "native";
  const provider: InferenceSession.ExecutionProviderConfig = c.backend === "wasm" ? "wasm"
    : native ? { name: "webgpu", ...(c.bufferCache ? { storageBufferCacheMode: c.bufferCache } : {}) }
    : "webgpu";
  return {
    executionProviders: [provider],
    graphOptimizationLevel: "all",
    freeDimensionOverrides: { batch: 1, height: c.inputHeight, width: c.inputWidth },
    ...(c.graphCapture ? { enableGraphCapture: true, preferredOutputLocation: "gpu-buffer" as const } : {}),
    ...(c.logPlacement ? { logSeverityLevel: 0 as const, logVerbosityLevel: 0 } : {}),
  };
}

/** What can't be built as asked: WebGPU's options off WebGPU, a buffer
 *  cache mode for JSEP, which has none, and O5's shader with graph capture. */
export function configProblems(c: DetectorConfig): string[] {
  const out: string[] = [];
  if (c.backend !== "webgpu" && c.graphCapture) out.push("graph capture is WebGPU's");
  if (c.backend !== "webgpu" && c.runtime === "native") {
    out.push("the native runtime is a WebGPU runtime: WebAssembly runs on JSEP's build");
  }
  if (c.bufferCache && !(c.backend === "webgpu" && c.runtime === "native")) {
    out.push("a buffer cache mode is the native runtime's");
  }
  if (c.canvas === "shader" && c.backend !== "webgpu") out.push("the shader letterbox is WebGPU's");
  if (c.canvas === "shader" && c.graphCapture) {
    out.push("the shader letterbox isn't built for graph capture (R4 didn't keep O4)");
  }
  return out;
}

/** The tensor fed to the model: floats channels first (toTensor), or the
 *  canvas's RGBA bytes as they are (O3's "-u8" files). */
export interface InputLayout {
  type: "float32" | "uint8";
  dims: [number, number, number, number];
  bytes: number;
}

/** The input a model file takes, from its metadata, at the pinned size. */
export function inputLayout(meta: { type?: string; shape?: readonly (number | string)[] }, width: number,
  height: number): InputLayout {
  const shape = meta.shape ?? [];
  if (meta.type === "float32") {
    if (shape.length !== 4 || shape[1] !== 3) {
      throw new Error(`a float32 input must be channels first, [batch, 3, height, width], not [${shape.join(", ")}]`);
    }
    return { type: "float32", dims: [1, 3, height, width], bytes: 4 * 3 * width * height };
  }
  if (meta.type === "uint8") {
    if (shape.length !== 4 || shape[3] !== 4) {
      throw new Error(`a uint8 input must be the canvas's RGBA bytes, [batch, height, width, 4], not [${shape.join(", ")}]`);
    }
    return { type: "uint8", dims: [1, height, width, 4], bytes: 4 * width * height };
  }
  throw new Error(`the model's input is ${meta.type}: the app feeds float32 or uint8`);
}

/** YOLO11's three detection scales: an anchor per cell of each. */
export const STRIDES = [8, 16, 32] as const;

/** The output's shape at a pinned input size: [1, 4 + classes, anchors].
 *  Its anchor count is a free dimension the session doesn't pin, so graph
 *  capture, which needs the output's buffer made beforehand, works it out. */
export function outputDims(channels: number, width: number, height: number): [number, number, number] {
  const anchors = STRIDES.reduce((n, s) => n + (height / s) * (width / s), 0);
  return [1, channels, anchors];
}
