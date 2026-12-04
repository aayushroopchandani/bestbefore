// What each detector configuration asks of ONNX Runtime Web (S4: the native
// WebGPU runtime, its buffer cache, graph capture), and the input each model
// file takes (O3: the canvas's RGBA bytes).
import { describe, expect, it } from "vitest";
import { configProblems, inputLayout, outputDims, sessionOptions } from "./options";
import type { DetectorConfig } from "./types";

const base: DetectorConfig = { modelUrl: "/m", backend: "webgpu", wasmPaths: "/ort/", inputWidth: 1280, inputHeight: 1280 };

describe("sessionOptions", () => {
  it("pins every free dimension and optimises fully, as S2's sessions did", () => {
    const o = sessionOptions({ ...base, inputWidth: 736 });
    expect(o.freeDimensionOverrides).toEqual({ batch: 1, height: 1280, width: 736 });
    expect(o.graphOptimizationLevel).toBe("all");
    expect(o.executionProviders).toEqual(["webgpu"]);
    expect(o.enableGraphCapture).toBeUndefined();
    expect(o.preferredOutputLocation).toBeUndefined();
    expect(o.logSeverityLevel).toBeUndefined();
  });

  it("asks for the verbose build log only when the placement is wanted", () => {
    const o = sessionOptions({ ...base, logPlacement: true });
    expect([o.logSeverityLevel, o.logVerbosityLevel]).toEqual([0, 0]);
  });

  it("WebAssembly: ONNX Runtime's wasm provider", () => {
    expect(sessionOptions({ ...base, backend: "wasm" }).executionProviders).toEqual(["wasm"]);
  });

  it("the native runtime takes its storage buffer cache mode; by default it keeps its own (bucket)", () => {
    expect(sessionOptions({ ...base, runtime: "native" }).executionProviders).toEqual([{ name: "webgpu" }]);
    expect(sessionOptions({ ...base, runtime: "native", bufferCache: "simple" }).executionProviders)
      .toEqual([{ name: "webgpu", storageBufferCacheMode: "simple" }]);
  });

  it("graph capture replays the recorded GPU commands, the output kept in a GPU buffer", () => {
    for (const runtime of ["jsep", "native"] as const) {
      const o = sessionOptions({ ...base, runtime, graphCapture: true });
      expect([o.enableGraphCapture, o.preferredOutputLocation]).toEqual([true, "gpu-buffer"]);
    }
  });
});

describe("configProblems", () => {
  it("accepts every combination the S4 benches use", () => {
    const ok: Partial<DetectorConfig>[] = [{}, { canvas: "gpu" }, { runtime: "native", bufferCache: "disabled" },
      { graphCapture: true }, { runtime: "native", graphCapture: true, canvas: "gpu" }, { backend: "wasm", threads: 1 }];
    for (const c of ok) expect(configProblems({ ...base, ...c })).toEqual([]);
  });

  it("refuses WebGPU's options off WebGPU", () => {
    expect(configProblems({ ...base, backend: "wasm", graphCapture: true })).toEqual(["graph capture is WebGPU's"]);
    expect(configProblems({ ...base, backend: "wasm", runtime: "native" }))
      .toEqual(["the native runtime is a WebGPU runtime: WebAssembly runs on JSEP's build"]);
  });

  it("refuses a buffer cache mode for JSEP, which has none (S2: its cache isn't configurable)", () => {
    expect(configProblems({ ...base, bufferCache: "simple" })).toEqual(["a buffer cache mode is the native runtime's"]);
  });

  it("takes the shader letterbox (O5) on WebGPU, either runtime, but not off WebGPU or with graph capture", () => {
    expect(configProblems({ ...base, canvas: "shader" })).toEqual([]);
    expect(configProblems({ ...base, canvas: "shader", runtime: "native" })).toEqual([]);
    expect(configProblems({ ...base, backend: "wasm", canvas: "shader" })).toEqual(["the shader letterbox is WebGPU's"]);
    expect(configProblems({ ...base, canvas: "shader", graphCapture: true }))
      .toEqual(["the shader letterbox isn't built for graph capture (R4 didn't keep O4)"]);
  });
});

describe("outputDims", () => {
  it("is the output S2's sessions reported at 1,280 square: 4 box values and 4 classes over 33,600 anchors", () => {
    expect(outputDims(8, 1280, 1280)).toEqual([1, 8, 33600]);
  });
  it("counts an anchor per cell at strides 8, 16 and 32 for any pinned size", () => {
    expect(outputDims(8, 736, 1280)).toEqual([1, 8, 160 * 92 + 80 * 46 + 40 * 23]);
  });
});

describe("inputLayout", () => {
  it("a float input: RGB channels first, float32, as toTensor writes it", () => {
    const l = inputLayout({ type: "float32", shape: ["batch", 3, "height", "width"] }, 1280, 720);
    expect(l).toEqual({ type: "float32", dims: [1, 3, 720, 1280], bytes: 4 * 3 * 720 * 1280 });
  });

  it("a uint8 input (O3): the canvas's RGBA bytes as getImageData gives them, channels last", () => {
    const l = inputLayout({ type: "uint8", shape: ["batch", "height", "width", 4] }, 1280, 1280);
    expect(l).toEqual({ type: "uint8", dims: [1, 1280, 1280, 4], bytes: 1280 * 1280 * 4 });
  });

  it("reads the pinned shape too: the metadata may give numbers once overridden", () => {
    expect(inputLayout({ type: "uint8", shape: [1, 1280, 1280, 4] }, 1280, 1280).type).toBe("uint8");
    expect(inputLayout({ type: "float32", shape: [1, 3, 1280, 1280] }, 1280, 1280).dims).toEqual([1, 3, 1280, 1280]);
  });

  it("refuses any other input", () => {
    expect(() => inputLayout({ type: "float16", shape: ["batch", 3, "height", "width"] }, 64, 64)).toThrow(/float16/);
    expect(() => inputLayout({ type: "uint8", shape: ["batch", 3, "height", "width"] }, 64, 64)).toThrow(/RGBA/);
    expect(() => inputLayout({ type: "float32", shape: ["batch", "height", "width", 4] }, 64, 64)).toThrow(/channels first/);
  });
});
