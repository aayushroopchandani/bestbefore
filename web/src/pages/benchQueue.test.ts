// The bench queue in the link (S2), with S4's flags, and the camera-like
// frames S4's speed benches are fed.
import { describe, expect, it } from "vitest";
import type { BenchOptions } from "./benchQueue";
import { CAMERA_FRAME, canvasParam, configName, frameRect, parseEntry } from "./benchQueue";

const base: BenchOptions = {
  kind: "parity", set: "real-val", variant: "fp32", backend: "webgpu", threads: 0, limit: 0, pixelChecks: 5,
  runtime: "jsep", graphCapture: false, canvas: "cpu", frames: "photo",
};

describe("parseEntry", () => {
  it("reads S2's entries as before: kind:set:variant:backend[:threads]", () => {
    expect(parseEntry("speed:real-val:fp16:webgpu", base)).toEqual({ ...base, kind: "speed", variant: "fp16" });
    expect(parseEntry("parity:real-val:fp32:wasm:1", base)).toEqual({ ...base, backend: "wasm", threads: 1 });
  });

  it("keeps the base's value for an empty field", () => {
    expect(parseEntry("speed:::", { ...base, set: "v1-val" })).toEqual({ ...base, kind: "speed", set: "v1-val" });
  });

  it("reads S4's flags after the threads: the runtime, its buffer cache, graph capture, the canvas", () => {
    expect(parseEntry("speed:real-val:fp16:webgpu::native:cache-simple", base))
      .toEqual({ ...base, kind: "speed", variant: "fp16", runtime: "native", bufferCache: "simple" });
    expect(parseEntry("speed:real-val:fp32-u8:webgpu:0:capture:gpu-canvas", base))
      .toEqual({ ...base, kind: "speed", variant: "fp32-u8", graphCapture: true, canvas: "gpu" });
    expect(parseEntry("speed:real-val:fp32:webgpu::native:cache-disabled:capture", base))
      .toEqual({ ...base, kind: "speed", runtime: "native", bufferCache: "disabled", graphCapture: true });
  });

  it("takes camera-like frames per entry, so one queue holds parity benches on photos and speed benches on frames", () => {
    expect(parseEntry("speed:real-val:fp32:webgpu::camera:gpu-canvas", base))
      .toEqual({ ...base, kind: "speed", frames: "camera", canvas: "gpu" });
    expect(parseEntry("parity:real-val:fp32:webgpu", base).frames).toBe("photo");
  });

  it("reads O5's flag: the letterbox in a compute shader, no canvas", () => {
    expect(parseEntry("speed:real-val:fp16-split32:webgpu::shader:camera", base))
      .toEqual({ ...base, kind: "speed", variant: "fp16-split32", canvas: "shader", frames: "camera" });
    expect(configName({ ...base, canvas: "shader" })).toBe("jsep shader");
  });

  it("refuses an unknown flag, so a typo never benches the wrong thing", () => {
    expect(() => parseEntry("speed:real-val:fp32:webgpu::gpucanvas", base)).toThrow(/gpucanvas/);
    expect(() => parseEntry("speed:real-val:fp32:webgpu::cache-big", base)).toThrow(/cache-big/);
  });

  it("refuses a kind or backend it doesn't know, rather than guessing", () => {
    expect(() => parseEntry("spede:real-val:fp32:webgpu", base)).toThrow(/spede/);
    expect(() => parseEntry("speed:real-val:fp32:gpu", base)).toThrow(/gpu/);
  });
});

describe("canvasParam", () => {
  it("reads a link's canvas= as the pages take it: gpu, shader, or the CPU's canvas for anything else", () => {
    expect([canvasParam("gpu"), canvasParam("shader"), canvasParam("cpu"), canvasParam(null), canvasParam("GPU")])
      .toEqual(["gpu", "shader", "cpu", "cpu", "cpu"]);
  });
});

describe("configName", () => {
  it("names what a configuration changes from S3's app, for records and the page's title", () => {
    expect(configName(base)).toBe("jsep");
    expect(configName({ ...base, runtime: "native", bufferCache: "simple", graphCapture: true, canvas: "gpu" }))
      .toBe("native cache-simple capture gpu-canvas");
    expect(configName({ ...base, backend: "wasm", threads: 1 })).toBe("1 thread");
    expect(configName({ ...base, backend: "wasm", canvas: "gpu" })).toBe("default threads gpu-canvas");
  });
});

describe("frameRect", () => {
  it("is an upright 16:9 frame, as both phones' back cameras gave (S2)", () => {
    expect(CAMERA_FRAME).toEqual([1080, 1920]);
  });

  it("fits a wide photo across the frame's width, centred in height, in whole pixels", () => {
    expect(frameRect(1600, 1200, 1080, 1920)).toEqual({ x: 0, y: 555, width: 1080, height: 810 });
  });

  it("fits a tall photo to the frame's height when it is taller than 9:16", () => {
    expect(frameRect(900, 2000, 1080, 1920)).toEqual({ x: 108, y: 0, width: 864, height: 1920 });
  });
});
