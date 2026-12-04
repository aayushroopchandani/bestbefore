/**
 * O5 (S4): the letterbox on the GPU (docs/m2c-live-boxes.md, "The
 * optimisation ladder"). A compute shader reads the frame and writes the
 * model's input buffer, float32 channels first, so the frame never comes to
 * the CPU and the input never goes back up to the GPU.
 *
 * Its resize is OpenCV's bit-exact bilinear (cv2.INTER_LINEAR_EXACT). Each
 * input pixel's two source columns and two source rows, with their weights
 * in 256ths, are worked out here on the CPU in double precision as OpenCV
 * does (`resizeTaps`); the GPU only adds integers, which it does exactly.
 * `letterboxBytes` is the shader's twin on the CPU, tested byte for byte
 * against Ultralytics' LetterBox in that mode. The predictor's INTER_LINEAR
 * is OpenCV 5's own rounding, within 1 grey level of it (the fixtures).
 *
 * The worker gets every frame as an ImageBitmap, which importExternalTexture
 * doesn't take (only a video element or a VideoFrame), so the frame is
 * copied into a texture on the GPU first (copyExternalImageToTexture).
 *
 * No React and no app state: this folder is the part Scanify can take.
 */
import type { Letterbox } from "./letterbox";
import { PAD_VALUE, pyRound } from "./letterbox";

/** A weight of one: taps weigh in 256ths, OpenCV's 8 fractional bits for bytes. */
export const WEIGHT_ONE = 256;
/** The source of an input pixel in the padding: none. */
export const PAD_TAP = -1;

/**
 * OpenCV's bilinear taps for `dst` pixels from `src` along one axis
 * (resize_bitExact's interpolationLinear::getCoeffs), as [s0, s1, w0, w1]
 * for each destination pixel d. In double precision, the source position
 * under d's centre is f = (d + 0.5) / (dst / src) - 0.5; its pixel s =
 * floor(f) and the next weigh 256 - w and w = round((f - s) * 256), halves
 * to even. Before the first source pixel (s < 0) or from the last one on
 * (s >= src - 1), that edge pixel alone, at 256.
 */
export function resizeTaps(src: number, dst: number): Int32Array {
  const scale = 1 / (dst / src); // OpenCV inverts the scale it was given (dst / src), not src / dst
  const out = new Int32Array(4 * dst);
  for (let d = 0; d < dst; d++) {
    const f = scale * (d + 0.5) - 0.5;
    const s = Math.floor(f);
    if (s >= 0 && src > 1 && s < src - 1) {
      const w = pyRound((f - s) * WEIGHT_ONE);
      out.set([s, s + 1, WEIGHT_ONE - w, w], 4 * d);
    } else {
      const edge = s >= 0 && src > 1 ? src - 1 : 0;
      out.set([edge, edge, WEIGHT_ONE, 0], 4 * d);
    }
  }
  return out;
}

/** One axis of the model's input, `total` pixels: the frame's `src`
 *  pixels resized to `size` from `start`, padding (no source) around them. */
export function axisTaps(src: number, size: number, start: number, total: number): Int32Array {
  if (start < 0 || start + size > total) throw new Error(`${size} pixels from ${start} don't fit in ${total}`);
  const out = new Int32Array(4 * total);
  for (let i = 0; i < total; i++) out.set([PAD_TAP, PAD_TAP, 0, 0], 4 * i);
  out.set(resizeTaps(src, size), 4 * start);
  return out;
}

/**
 * The shader's sums on the CPU, its twin: a frame's bytes (RGB or RGBA,
 * rows top first) to the model's input as RGB bytes, rows top first, grey
 * 114 in the padding. Each value is (top * wy0 + bottom * wy1 + 32768) >> 16,
 * where top and bottom are the two source rows' values at x: p0 * wx0 + p1 * wx1.
 */
export function letterboxBytes(pixels: ArrayLike<number>, width: number, height: number, channels: 3 | 4,
  lb: Letterbox): Uint8Array<ArrayBuffer> {
  const columns = axisTaps(width, lb.newWidth, lb.left, lb.inputWidth);
  const rows = axisTaps(height, lb.newHeight, lb.top, lb.inputHeight);
  const out = new Uint8Array(3 * lb.inputWidth * lb.inputHeight).fill(PAD_VALUE);
  for (let y = 0; y < lb.inputHeight; y++) {
    const y0 = rows[4 * y], y1 = rows[4 * y + 1], wy0 = rows[4 * y + 2], wy1 = rows[4 * y + 3];
    if (y0 === PAD_TAP) continue;
    for (let x = 0; x < lb.inputWidth; x++) {
      const x0 = columns[4 * x], x1 = columns[4 * x + 1], wx0 = columns[4 * x + 2], wx1 = columns[4 * x + 3];
      if (x0 === PAD_TAP) continue;
      for (let c = 0; c < 3; c++) {
        const at = (row: number, column: number) => pixels[(row * width + column) * channels + c];
        const top = at(y0, x0) * wx0 + at(y0, x1) * wx1;
        const bottom = at(y1, x0) * wx0 + at(y1, x1) * wx1;
        out[(y * lb.inputWidth + x) * 3 + c] = (top * wy0 + bottom * wy1 + 32768) >> 16;
      }
    }
  }
  return out;
}

/** Each byte over 255 in float32, as toTensor and Ultralytics divide: a
 *  table, since WGSL's division needn't round as JavaScript's does. */
export const BYTE_TO_FLOAT = Float32Array.from({ length: 256 }, (_, v) => v / 255);

/** The shader: one invocation an input pixel, its three floats written to the three planes. */
export const LETTERBOX_WGSL = /* wgsl */ `
struct Size { width: u32, height: u32 }
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> columns: array<vec4<i32>>; // each input column's x0, x1, wx0, wx1
@group(0) @binding(2) var<storage, read> rows: array<vec4<i32>>;    // each input row's y0, y1, wy0, wy1
@group(0) @binding(3) var<storage, read> toFloat: array<f32, 256>;  // BYTE_TO_FLOAT
@group(0) @binding(4) var<uniform> size: Size;                      // the model's input
@group(0) @binding(5) var<storage, read_write> input: array<f32>;   // the model's input, channels first

// A frame pixel's bytes: the texture (rgba8unorm) holds each over 255.
fn texel(x: i32, y: i32) -> vec3<u32> {
  return vec3<u32>(round(textureLoad(frame, vec2<i32>(x, y), 0).rgb * 255.0));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= size.width || id.y >= size.height) { return; }
  let c = columns[id.x];
  let r = rows[id.y];
  var v = vec3<u32>(${PAD_VALUE}u);
  if (c.x >= 0 && r.x >= 0) {
    let top = texel(c.x, r.x) * u32(c.z) + texel(c.y, r.x) * u32(c.w);
    let bottom = texel(c.x, r.y) * u32(c.z) + texel(c.y, r.y) * u32(c.w);
    v = (top * u32(r.z) + bottom * u32(r.w) + vec3<u32>(32768u)) >> vec3<u32>(16u);
  }
  let plane = size.width * size.height;
  let i = id.y * size.width + id.x;
  input[i] = toFloat[v.x];
  input[plane + i] = toFloat[v.y];
  input[2u * plane + i] = toFloat[v.z];
}
`;

const WORKGROUP = 16;

// WebGPU's usage and map flags (the spec's values): TypeScript's library
// types the objects but doesn't declare the constants.
const BUFFER_MAP_READ = 0x0001;
const BUFFER_COPY_SRC = 0x0004;
const BUFFER_COPY_DST = 0x0008;
const BUFFER_UNIFORM = 0x0040;
const BUFFER_STORAGE = 0x0080;
const TEXTURE_COPY_DST = 0x02;
const TEXTURE_BINDING = 0x04;
const TEXTURE_RENDER_ATTACHMENT = 0x10; // copyExternalImageToTexture's destination must have it
const MAP_MODE_READ = 0x0001;

/** The model's input buffer's usage, for the session that reads it (O5):
 *  the shader writes it, warm-ups write into it, the pixel check reads it back. */
export const INPUT_BUFFER_USAGE = BUFFER_STORAGE | BUFFER_COPY_SRC | BUFFER_COPY_DST;

/** The letterbox on `device`, which must be ONNX Runtime's, so the model's
 *  run, queued after the shader on the same queue, reads what it wrote. */
export class GpuLetterbox {
  private readonly device: GPUDevice;
  private readonly pipeline: GPUComputePipeline;
  private readonly toFloat: GPUBuffer;
  private readonly size: GPUBuffer;
  private texture: GPUTexture | null = null;
  private columns: GPUBuffer | null = null;
  private rows: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private key = "";
  private boundTo: GPUBuffer | null = null;

  constructor(device: GPUDevice) {
    this.device = device;
    const module = device.createShaderModule({ code: LETTERBOX_WGSL, label: "letterbox (O5)" });
    this.pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" },
      label: "letterbox (O5)" });
    this.toFloat = this.upload(BYTE_TO_FLOAT, BUFFER_STORAGE, "byte to float");
    this.size = device.createBuffer({ size: 8, usage: BUFFER_UNIFORM | BUFFER_COPY_DST, label: "input size" });
  }

  /** Queues the frame's copy and the shader writing `input`. The frame may
   *  be closed once this returns: the copy takes its pixels at the call. */
  run(frame: ImageBitmap, lb: Letterbox, input: GPUBuffer): void {
    const key = [frame.width, frame.height, lb.newWidth, lb.newHeight, lb.left, lb.top, lb.inputWidth,
      lb.inputHeight].join(" ");
    if (key !== this.key) {
      this.texture?.destroy();
      this.columns?.destroy();
      this.rows?.destroy();
      this.texture = this.device.createTexture({ size: [frame.width, frame.height], format: "rgba8unorm",
        usage: TEXTURE_BINDING | TEXTURE_COPY_DST | TEXTURE_RENDER_ATTACHMENT, label: "frame" });
      this.columns = this.upload(axisTaps(frame.width, lb.newWidth, lb.left, lb.inputWidth), BUFFER_STORAGE, "columns");
      this.rows = this.upload(axisTaps(frame.height, lb.newHeight, lb.top, lb.inputHeight), BUFFER_STORAGE, "rows");
      this.device.queue.writeBuffer(this.size, 0, new Uint32Array([lb.inputWidth, lb.inputHeight]));
      this.key = key;
      this.bindGroup = null;
    }
    if (!this.bindGroup || this.boundTo !== input) {
      this.bindGroup = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.texture!.createView() },
        { binding: 1, resource: { buffer: this.columns! } },
        { binding: 2, resource: { buffer: this.rows! } },
        { binding: 3, resource: { buffer: this.toFloat } },
        { binding: 4, resource: { buffer: this.size } },
        { binding: 5, resource: { buffer: input } },
      ], label: "letterbox (O5)" });
      this.boundTo = input;
    }
    this.device.queue.copyExternalImageToTexture({ source: frame }, { texture: this.texture! },
      [frame.width, frame.height]);
    const encoder = this.device.createCommandEncoder({ label: "letterbox (O5)" });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(lb.inputWidth / WORKGROUP), Math.ceil(lb.inputHeight / WORKGROUP));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    for (const b of [this.toFloat, this.size, this.columns, this.rows]) b?.destroy();
    this.texture?.destroy();
  }

  private upload(data: Int32Array | Float32Array, usage: number, label: string): GPUBuffer {
    const buffer = this.device.createBuffer({ size: data.byteLength, usage: usage | BUFFER_COPY_DST, label });
    this.device.queue.writeBuffer(buffer, 0, data as BufferSource);
    return buffer;
  }
}

/** The model's input read back from the GPU as RGBA bytes, the form the
 *  bench's pixel check takes from a canvas: only for that check, since it
 *  waits for the GPU. */
export async function readInputRgba(device: GPUDevice, input: GPUBuffer, width: number,
  height: number): Promise<Uint8ClampedArray> {
  const plane = width * height;
  const read = device.createBuffer({ size: 4 * 3 * plane, usage: BUFFER_MAP_READ | BUFFER_COPY_DST,
    label: "input read-back" });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(input, 0, read, 0, 4 * 3 * plane);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(MAP_MODE_READ);
  const floats = new Float32Array(read.getMappedRange());
  const rgba = new Uint8ClampedArray(4 * plane);
  for (let p = 0; p < plane; p++) {
    rgba[4 * p] = Math.round(floats[p] * 255);
    rgba[4 * p + 1] = Math.round(floats[plane + p] * 255);
    rgba[4 * p + 2] = Math.round(floats[2 * plane + p] * 255);
    rgba[4 * p + 3] = 255;
  }
  read.unmap();
  read.destroy();
  return rgba;
}
