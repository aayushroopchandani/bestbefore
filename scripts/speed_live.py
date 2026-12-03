"""M2c S4: the phone's speed benches, and the rules read on them (docs/m2c-live-boxes.md).

    python scripts/speed_live.py RECORD [RECORD ...]
    python scripts/speed_live.py --rule r4 BEFORE AFTER [--write]
    python scripts/speed_live.py --rule r2 FP32 LOWER [--write]
    python scripts/speed_live.py --rule r3 WEBGPU WASM [--write]

Each RECORD is a bench-speed-*.json the app posted (scripts/live_api.py).
Without --rule: one line each, the device, its battery as the bench
started (Decision 13: unplugged), what ran (variant, backend, runtime,
buffer cache, graph capture, canvas, frames), the median ms a
detection by stage, the session's build and warm-ups. With --rule, the
rule on two records (live.r4, live.r2_speed, live.r3); --write adds the
reading to rules-s4.json in AFTER's run folder, keyed by the rule and the
two records' names.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

STAGES = ("letterbox", "tensor", "run", "post", "total")


def describe(record: dict) -> dict:
    """What a speed record says about its run, for the table."""
    info, device = record["detector"], record["device"]
    ua = device.get("uaData") or {}
    browser = next((b for b in ua.get("fullVersionList", []) if b.get("brand") in ("Google Chrome", "Chromium")), {})
    return {
        "device": ua.get("model") or ("iPhone" if "iPhone" in device.get("userAgent", "") else "laptop?"),
        "browser": f"{browser.get('brand', '')} {browser.get('version', '')}".strip() or device.get("userAgent", "")[:40],
        "variant": record["variant"], "backend": record["backend"], "runtime": info.get("runtime", "jsep"),
        "cache": info.get("bufferCache"), "capture": info.get("graphCapture", False),
        "canvas": info.get("canvas", "cpu"), "frames": record.get("frames", "photo"), "threads": info["threads"],
        "photos": len(record["photos"]), "rest_s": record.get("rest_seconds"),
        "ms": {k: round(record["median_ms"][k], 1) for k in STAGES},
        "build_ms": round(info["buildMs"]), "warmup_ms": [round(m) for m in info["warmupMs"]],
        "boxes": sum(len(p["boxes"]) for p in record["photos"]),
        "battery": device.get("battery"),       # as the bench started; records before S4's battery field have none
    }


def battery(state: dict | None) -> str:
    """The battery as a table cell: Decision 13 benches unplugged."""
    if not state:
        return "battery not recorded"
    return f"battery {state['level']:.0%} {'charging' if state['charging'] else 'unplugged'}"


def table(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        row = {"record": f"{path.parent.name}/{path.name}", **describe(json.loads(path.read_text()))}
        rows.append(row)
        ms = row["ms"]
        flags = " ".join(f for f in (row["runtime"] if row["backend"] == "webgpu" else f"{row['threads']} threads",
                                     row["cache"] and f"cache-{row['cache']}", row["capture"] and "capture",
                                     "shader letterbox" if row["canvas"] == "shader" else f"{row['canvas']}-canvas",
                                     f"{row['frames']} frames") if f)
        print(f"{row['record']}: {row['device']}, {row['browser']}, {battery(row['battery'])} · "
              f"{row['variant']} {row['backend']} {flags} · "
              f"{row['photos']} photos, rest {row['rest_s']} s · ms letterbox {ms['letterbox']} tensor {ms['tensor']} "
              f"run {ms['run']} post {ms['post']} total {ms['total']} · build {row['build_ms']} ms, "
              f"warm-ups {row['warmup_ms']} · {row['boxes']} boxes")
    return rows


def rule(name: str, first: Path, second: Path, write: bool) -> dict:
    from bestbefore import live

    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    reading = {"r4": live.r4, "r2": live.r2_speed, "r3": live.r3}[name](a, b)
    print(json.dumps(reading, indent=1))
    if write:
        out = second.parent / "rules-s4.json"
        readings = json.loads(out.read_text()) if out.exists() else {}
        readings[f"{name} {first.parent.name}/{first.name} {second.parent.name}/{second.name}"] = reading
        out.write_text(json.dumps(readings, indent=1) + "\n")
        print(f"written to {out}")
    return reading


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", nargs="+", type=Path)
    p.add_argument("--rule", choices=("r4", "r2", "r3"))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.rule:
        if len(args.records) != 2:
            sys.exit(f"--rule {args.rule} reads two records")
        table(args.records)
        rule(args.rule, *args.records, args.write)
    else:
        table(args.records)


if __name__ == "__main__":
    main()
