// O5 (S4): the letterbox on the GPU. Its arithmetic, run on the CPU, against
// Ultralytics' own LetterBox with OpenCV's bit-exact bilinear
// (INTER_LINEAR_EXACT; fixtures from scripts/live_fixtures.py, Decision 12),
// byte for byte. The shader does the same integer sums with the same taps;
// the parity bench's pixel checks judge it on the GPU.
import { describe, expect, it } from "vitest";
import fixtures from "./__fixtures__/letterbox_pixels.json";
import { BYTE_TO_FLOAT, PAD_TAP, WEIGHT_ONE, axisTaps, letterboxBytes, resizeTaps } from "./gpuLetterbox";
import { letterboxParams, toTensor } from "./letterbox";

/** The fixtures' frame_pixels: value i is the top byte of Knuth's
 *  multiplicative hash of i (Math.imul keeps the product's low 32 bits). */
function framePixels(width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < out.length; i++) out[i] = Math.imul(i, 2654435761) >>> 24;
  return out;
}

const PAD = [PAD_TAP, PAD_TAP, 0, 0];

async function sha256(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

describe("resizeTaps: each destination pixel's two source pixels and their weights, of 256", () => {
  it("shrinks 3 to 2 at 1.5 a step: a quarter of the way to the next pixel, then three quarters", () => {
    expect([...resizeTaps(3, 2)]).toEqual([0, 1, 192, 64, 1, 2, 64, 192]);
  });

  it("halves 4 to 2 exactly: two sources at 128 each", () => {
    expect([...resizeTaps(4, 2)]).toEqual([0, 1, 128, 128, 2, 3, 128, 128]);
  });

  it("grows 2 to 4 holding the edges: a pixel before the first source's centre, or past the last's, copies it", () => {
    expect([...resizeTaps(2, 4)]).toEqual([0, 0, 256, 0, 0, 1, 192, 64, 0, 1, 64, 192, 1, 1, 256, 0]);
  });

  it("copies a 1-pixel source everywhere", () => {
    expect([...resizeTaps(1, 3)]).toEqual([0, 0, 256, 0, 0, 0, 256, 0, 0, 0, 256, 0]);
  });

  it("always weighs 256 in all, from sources inside the frame", () => {
    for (const [src, dst] of [[1080, 720], [1920, 1280], [899, 1280], [1599, 720], [3, 1280], [2560, 1280]]) {
      const t = resizeTaps(src, dst);
      expect(t.length).toBe(4 * dst);
      for (let d = 0; d < dst; d++) {
        expect(t[4 * d + 2] + t[4 * d + 3]).toBe(WEIGHT_ONE);
        expect(t[4 * d] >= 0 && t[4 * d] <= t[4 * d + 1] && t[4 * d + 1] < src).toBe(true);
      }
    }
  });
});

describe("axisTaps: one axis of the model's input, padding around the frame's taps", () => {
  it("gives the padding no source, and the frame's taps between", () => {
    expect([...axisTaps(2, 4, 1, 6)]).toEqual([...PAD, ...resizeTaps(2, 4), ...PAD]);
  });

  it("covers the whole axis, the padding on both sides", () => {
    const lb = letterboxParams(1080, 1920, false);
    const columns = axisTaps(1080, lb.newWidth, lb.left, lb.inputWidth);
    expect(columns.length).toBe(4 * 1280);
    // Array.from: a typed array's slice is a typed array, and toEqual tells it from a plain one.
    expect(Array.from(columns.slice(0, 4))).toEqual(PAD);
    expect(Array.from(columns.slice(4 * lb.left, 4 * lb.left + 4))).toEqual(Array.from(resizeTaps(1080, 720).slice(0, 4)));
    expect(Array.from(columns.slice(-4))).toEqual(PAD);
  });
});

describe("letterboxBytes: the shader's sums, on the CPU", () => {
  for (const c of fixtures.cases) {
    const [w, h] = c.frame;
    it(`${w} x ${h} to ${c.imgsz}: LetterBox with INTER_LINEAR_EXACT, byte for byte`, async () => {
      const lb = letterboxParams(w, h, false, c.imgsz);
      expect([lb.inputWidth, lb.inputHeight]).toEqual(c.input);
      const out = letterboxBytes(framePixels(w, h), w, h, 3, lb);
      if (c.exact) expect(Array.from(out)).toEqual(c.exact);
      else expect(await sha256(out)).toBe(c.exact_sha256);
    });
  }

  it("is within 1 grey level of the predictor's INTER_LINEAR, which OpenCV 5 rounds its own way", () => {
    for (const c of fixtures.cases) {
      const linear = c.linear;
      if (!linear) continue;
      const [w, h] = c.frame;
      const out = letterboxBytes(framePixels(w, h), w, h, 3, letterboxParams(w, h, false, c.imgsz));
      expect(Math.max(...Array.from(out, (v, i) => Math.abs(v - linear[i])))).toBeLessThanOrEqual(1);
    }
  });

  it("reads a frame's RGBA bytes as it reads RGB, as the GPU's texture holds the frame", () => {
    const [w, h] = [40, 25];
    const rgb = framePixels(w, h);
    const rgba = new Uint8Array(4 * w * h);
    for (let p = 0; p < w * h; p++) rgba.set([rgb[3 * p], rgb[3 * p + 1], rgb[3 * p + 2], 255], 4 * p);
    const lb = letterboxParams(w, h, false, 32);
    expect(letterboxBytes(rgba, w, h, 4, lb)).toEqual(letterboxBytes(rgb, w, h, 3, lb));
  });
});

describe("BYTE_TO_FLOAT", () => {
  it("is each byte over 255 in float32, as toTensor gives it, so the shader writes the CPU path's floats", () => {
    for (let v = 0; v < 256; v++) {
      expect(BYTE_TO_FLOAT[v]).toBe(toTensor(Uint8ClampedArray.of(v, v, v, 255), 1, 1)[0]);
    }
  });
});
