/**
 * The detector's Web Worker (docs/m2c-live-boxes.md, "One detection"): the
 * main thread keeps the camera preview smooth while this runs the model.
 *
 *   init    load the runtime the config asks for, fetch the model, build
 *           the session (pinned shape), warm up
 *   detect  a frame (an ImageBitmap, transferred) to boxes in frame pixels:
 *           letterbox into an OffscreenCanvas, its bytes to the model's
 *           input (floats, or the bytes themselves for O3's files), the
 *           model, best class over conf, NMS, boxes back to the frame; each
 *           stage's ms. One detection at a time: the caller waits for each.
 *
 * The letterbox's canvas is kept on the CPU (S2, S3) or on the GPU (S4): a
 * camera frame is on the GPU, and a CPU canvas first brings all of it over.
 * Or there is no canvas (O5): a compute shader letterboxes the frame into
 * the model's input buffer on the GPU (gpuLetterbox.ts), and nothing comes
 * back to the CPU but the output.
 *
 * No React and no app state: this folder is the part Scanify can take.
 */
import type { InferenceSession } from "onnxruntime-web";
import { GpuLetterbox, readInputRgba } from "./gpuLetterbox";
import { drawLetterboxed, letterboxParams, scaleBoxes, toTensor } from "./letterbox";
import type { InputLayout } from "./options";
import { configProblems, inputLayout } from "./options";
import { postprocess } from "./postprocess";
import type { Runner } from "./session";
import { buildSession, loadRuntime, makeRunner, ortVersion, placementLines, warmUp } from "./session";
import type { DetectorConfig, DetectResult, FromWorker, StageMs, ToWorker } from "./types";

let config: DetectorConfig | null = null;
let session: InferenceSession | null = null;
let runner: Runner | null = null;
let layout: InputLayout | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let input: Float32Array<ArrayBuffer> | null = null;
let gpuLetterbox: GpuLetterbox | null = null; // O5, on ONNX Runtime's device
let device: GPUDevice | null = null;

function send(message: FromWorker, transfer: Transferable[] = []): void {
  self.postMessage(message, transfer);
}

async function init(c: DetectorConfig): Promise<void> {
  if (configProblems(c).length) throw new Error(configProblems(c).join("; "));
  config = c;
  const ort = await loadRuntime(c);
  const t0 = performance.now();
  const response = await fetch(c.modelUrl, { headers: c.headers });
  if (!response.ok) throw new Error(`the model: HTTP ${response.status}`);
  const model = new Uint8Array(await response.arrayBuffer());
  const downloadMs = performance.now() - t0;

  const built = await buildSession(ort, model, c, navigator.hardwareConcurrency || 1, self.crossOriginIsolated);
  session = built.session;
  const inMeta = session.inputMetadata.find((m) => m.name === session!.inputNames[0]);
  layout = inputLayout(inMeta && inMeta.isTensor ? { type: inMeta.type, shape: inMeta.shape } : {}, c.inputWidth,
    c.inputHeight);
  runner = await makeRunner(ort, session, layout, c);
  const canvasKind = c.canvas ?? "cpu";
  if (canvasKind === "shader") {
    device = await ort.env.webgpu.device;
    gpuLetterbox = new GpuLetterbox(device);
  } else {
    const canvas = new OffscreenCanvas(c.inputWidth, c.inputHeight);
    // On the CPU (willReadFrequently: the canvas kept in memory, since every
    // frame's pixels are read back), or on the GPU, read back once drawn.
    ctx = canvas.getContext("2d", { willReadFrequently: canvasKind === "cpu", alpha: false });
    if (!ctx) throw new Error("no 2D context for an OffscreenCanvas");
    input = layout.type === "float32" ? new Float32Array(3 * c.inputWidth * c.inputHeight) : null;
  }
  const warmupMs = await warmUp(runner, layout, c.warmups ?? 1);

  const meta = (name: string, list: readonly InferenceSession.ValueMetadata[]) => {
    const m = list.find((v) => v.name === name);
    return { name, dims: m && m.isTensor ? m.shape.map((d) => (typeof d === "number" ? d : -1)) : [] };
  };
  send({
    type: "ready",
    info: {
      ortVersion: ortVersion(ort), backend: c.backend, crossOriginIsolated: self.crossOriginIsolated,
      threads: built.threads, modelBytes: model.byteLength, downloadMs, buildMs: built.buildMs, warmupMs,
      input: meta(session.inputNames[0], session.inputMetadata),
      output: meta(session.outputNames[0], session.outputMetadata),
      gpu: built.gpu, placement: placementLines(built.log), logLines: built.log.length,
      runtime: c.backend === "webgpu" ? c.runtime ?? "jsep" : "jsep", bufferCache: c.bufferCache ?? null,
      graphCapture: c.graphCapture ?? false, canvas: canvasKind, inputType: layout.type,
    },
  });
}

async function detect(id: number, frame: ImageBitmap, conf: number, returnInput: boolean): Promise<void> {
  if (!config || !runner || !layout || !(ctx || gpuLetterbox)) throw new Error("detect before init");
  const t0 = performance.now();
  const lb = letterboxParams(frame.width, frame.height, config.tight ?? false);
  if (lb.inputWidth !== config.inputWidth || lb.inputHeight !== config.inputHeight) {
    frame.close();
    throw new Error(`a ${frame.width} x ${frame.height} frame needs a ${lb.inputWidth} x ${lb.inputHeight} input; ` +
      `the session is pinned at ${config.inputWidth} x ${config.inputHeight}`);
  }
  let pixels: Uint8ClampedArray<ArrayBuffer> | null = null;
  let fed: Float32Array | Uint8Array | undefined;
  let t1: number, t2: number;
  if (gpuLetterbox) {
    // O5: queued on the GPU ahead of the model's run, which waits for it there.
    gpuLetterbox.run(frame, lb, runner.inputBuffer!);
    frame.close();
    t1 = t2 = performance.now();
  } else {
    drawLetterboxed(ctx!, frame, lb);
    frame.close();
    pixels = ctx!.getImageData(0, 0, lb.inputWidth, lb.inputHeight).data;
    t1 = performance.now();
    // O3's files take the bytes as they are; the others the floats toTensor makes.
    fed = input ? toTensor(pixels, lb.inputWidth, lb.inputHeight, input)
      : new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength);
    t2 = performance.now();
  }

  const { data, dims } = await runner.run(fed);
  const [, channels, anchors] = dims;
  const t3 = performance.now();

  const kept = postprocess(data, anchors, channels - 4, { conf });
  const mapped = scaleBoxes(kept.map((b) => [b.x1, b.y1, b.x2, b.y2]), lb.inputWidth, lb.inputHeight,
    lb.frameWidth, lb.frameHeight);
  const boxes = kept.map((b, i) => {
    const [x1, y1, x2, y2] = mapped[i];
    return { cls: b.cls, conf: b.conf, x1, y1, x2, y2 };
  });
  const t4 = performance.now();

  const ms: StageMs = { letterbox: t1 - t0, tensor: t2 - t1, run: t3 - t2, post: t4 - t3, total: t4 - t0 };
  // The pixel check's input, after the timed stages: O5's is read back from the GPU.
  const shown = !returnInput ? null
    : pixels ?? await readInputRgba(device!, runner.inputBuffer!, lb.inputWidth, lb.inputHeight);
  const result: DetectResult = {
    id, frameWidth: lb.frameWidth, frameHeight: lb.frameHeight, inputWidth: lb.inputWidth,
    inputHeight: lb.inputHeight, boxes, ms, ...(shown ? { input: shown } : {}),
  };
  send({ type: "result", result }, shown ? [shown.buffer] : []);
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const m = event.data;
  const run = m.type === "init" ? init(m.config) : detect(m.id, m.frame, m.conf, m.returnInput ?? false);
  run.catch((e: unknown) => send({ type: "error", ...(m.type === "detect" ? { id: m.id } : {}), message: String(e) }));
};
