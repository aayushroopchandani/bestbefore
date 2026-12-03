// The battery's state in every record (S4): Decision 13 benches the phone
// unplugged, and a record should show it rather than leave it to memory.
import { describe, expect, it } from "vitest";
import { batteryState } from "./records";

describe("batteryState", () => {
  it("is null where the browser has no Battery Status API (WebKit, so every iPhone browser)", async () => {
    expect(await batteryState({})).toBeNull();
  });

  it("gives the level, 0 to 1, and whether the phone is charging", async () => {
    expect(await batteryState({ getBattery: async () => ({ level: 0.83, charging: false }) }))
      .toEqual({ level: 0.83, charging: false });
  });

  it("is null when the browser refuses, so a bench never fails over it", async () => {
    expect(await batteryState({ getBattery: () => Promise.reject(new Error("not allowed")) })).toBeNull();
  });
});
