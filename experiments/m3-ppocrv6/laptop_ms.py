"""Milliseconds a crop on the laptop's CPU for R3 (M3 S10): each phone
candidate's exported ONNX file on real-val's crops.

    python experiments/m3-ppocrv6/laptop_ms.py              # times, then writes the two records below
    python experiments/m3-ppocrv6/laptop_ms.py --dry-run    # times and prints, writes nothing

Reads the ONNX file each run's record names, copied from the cluster into
the laptop's $CHECKPOINT_DIR/m3/<run>/reader.onnx (PP-OCRv6 off the shelf:
$CHECKPOINT_DIR/pretrained/PP-OCRv6_small_rec_onnx/inference.onnx), and
refuses one whose SHA-256 isn't the one the run was scored with
(suites.json). The CRNN is R2's arm at seed 0, PP-OCRv6 the fine-tune at
seed 0 (seeds share one graph, so one each is timed); PP-OCRv6 off the
shelf is timed for the record (baseline C's reader), never for R3.

The timed call is score_reader.py's own: onnx_run.read_oriented on every
crop, both reads (decision 14), in width batches of 64, the run's padding,
its reader's Spec; the views are cut before the clock starts. Fixed before
the first measure:

- 4 threads for ONNX Runtime: the Apple M2's 4 performance cores, as every
  earlier laptop measure in M3 (S2, S6). One pass at 1 thread is recorded
  beside it, to see whether the order holds for one thread, as a phone
  browser may give.
- One warm-up pass per reader and thread count, untimed; then the readers
  take turns, pass by pass (5 at 4 threads, 3 at 1), so the laptop's heat
  and background load fall on each alike. The median pass is kept.
- The reads are checked against the cluster's (rows/real-val.json): the
  laptop's arm64 ONNX Runtime can differ in its last bits (CLAUDE.md).

Writes results/runs/m3-laptop-ms.json, {"crnn": ms, "ppocrv6": ms} at 4
threads, which m3.decisions() reads for R3 (S9), and the full record in
results/runs/<stamp>-m3-laptop-ms/run.json. Prints counts and times only.
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bestbefore import m3, runs
from bestbefore.config import checkpoint_dir, generated_dir
from bestbefore.reader import data, onnx_run, piles, shards, train

SUITE = "real-val"
BATCH = 64                      # score_reader.BATCH
THREADS = (4, 1)                # the measure R3 reads, then the side measure
PASSES = {4: 5, 1: 3}
OFF_SHELF = Path("pretrained") / "PP-OCRv6_small_rec_onnx" / "inference.onnx"


def candidates(decisions: dict) -> dict[str, str]:
    """Key -> run name: R3's two readers (as m3-laptop-ms.json names them), and
    PP-OCRv6 off the shelf for the record."""
    return {"crnn": f"crnn-{decisions['R2']['arm']}-s0", "ppocrv6": "ppocrv6-ft-s0", "ppocrv6-off": "ppocrv6-off"}


def local_onnx(run_dir: Path, suites: dict) -> Path:
    """The laptop's copy of the file the run was scored with, its hash checked."""
    name = Path(suites["onnx"]).name
    path = checkpoint_dir() / (OFF_SHELF if name == "inference.onnx" else Path("m3") / run_dir.name / name)
    if not path.exists():
        sys.exit(f"{path} missing: copy it from the cluster ({suites['onnx']})")
    if piles.sha256_file(path) != suites["onnx_sha256"]:
        sys.exit(f"{path} isn't the file {run_dir.name} was scored with")
    return path


def machine() -> dict:
    def sysctl(key: str) -> str:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return {"cpu": sysctl("machdep.cpu.brand_string"), "cores": sysctl("hw.ncpu"),
            "performance_cores": sysctl("hw.perflevel0.physicalcpu"), "memory_bytes": sysctl("hw.memsize"),
            "platform": platform.platform(), "on_battery": "Battery Power" in power,
            "load_average": os.getloadavg()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="time and print; write nothing")
    args = parser.parse_args()

    decisions = runs.read_json(m3.DECISIONS_PATH) or {}
    if "R2" not in decisions:
        sys.exit("R2 isn't decided yet: pull the cluster's m3-decisions.json first")
    env = shards.open_pile(generated_dir() / "m3" / "crops" / SUITE)
    try:
        found = list(shards.records(env, SUITE))
    finally:
        env.close()

    readers = {}
    for key, name in candidates(decisions).items():
        run_dir = m3.finished_run(name)
        suites = runs.read_json(run_dir / m3.SUITES_FILE)
        record = runs.read_json(run_dir / "run.json")
        reader, pad = record["config"]["reader"], record["config"]["pad"]
        views = [data.plain_view(np.asarray(c.image()), c.box, pad) for c in found]
        path = local_onnx(run_dir, suites)
        readers[key] = {"run": run_dir.name, "reader": reader, "pad": pad, "onnx": path, "views": views,
                        "spec": train.reader_spec(reader), "cluster": runs.read_json(run_dir / "rows" / f"{SUITE}.json"),
                        "cluster_ms": suites["suites"][SUITE]["ms_a_crop"], "cluster_threads": suites["threads"]}

    before = machine()
    out = {}
    for threads in THREADS:
        sessions = {k: onnx_run.OnnxReader(r["onnx"], threads) for k, r in readers.items()}
        times = {k: [] for k in readers}
        reads = {}
        for k, r in readers.items():                                    # warm-up, untimed: its reads are checked
            reads[k] = onnx_run.read_oriented(sessions[k], r["views"], BATCH, r["spec"])
        for _ in range(PASSES[threads]):
            for k, r in readers.items():
                t0 = time.perf_counter()
                onnx_run.read_oriented(sessions[k], r["views"], BATCH, r["spec"])
                times[k].append(1000 * (time.perf_counter() - t0) / len(found))
        for k, r in readers.items():
            same = sum(a.text == b["text"] for (a, _), b in zip(reads[k], r["cluster"]))
            out.setdefault(k, {})[threads] = {
                "ms_a_crop": round(statistics.median(times[k]), 3), "passes": [round(t, 3) for t in times[k]],
                "reads_as_cluster": same}
            print(f"{k} ({r['run']}), {threads} thread(s): {statistics.median(times[k]):.2f} ms a crop "
                  f"(passes {', '.join(f'{t:.2f}' for t in times[k])}); {same} of {len(found)} kept reads as the "
                  f"cluster's", flush=True)

    record = {"suite": SUITE, "crops": len(found), "reads_a_crop": 2, "batch": BATCH, "threads": list(THREADS),
              "passes": PASSES, "machine_before": before, "machine_after": machine(),
              "readers": {k: {"run": r["run"], "reader": r["reader"], "pad": r["pad"], "onnx": str(r["onnx"]),
                              "onnx_sha256": piles.sha256_file(r["onnx"]), "onnx_bytes": r["onnx"].stat().st_size,
                              "cluster_ms_a_crop": r["cluster_ms"], "cluster_threads": r["cluster_threads"],
                              "laptop": out[k]}
                          for k, r in readers.items()},
              **runs.git_state()}
    laptop_ms = {k: out[k][THREADS[0]]["ms_a_crop"] for k in m3.PHONE_READERS}
    print(f"R3's input: {laptop_ms}")
    if args.dry_run:
        return
    run_dir = runs.start_run("m3-laptop-ms", {"script": "experiments/m3-ppocrv6/laptop_ms.py"})
    runs.update_run(run_dir, result=record)
    runs.write_json(m3.LAPTOP_MS_PATH, laptop_ms)
    print(f"wrote {m3.LAPTOP_MS_PATH} and {run_dir / 'run.json'}")


if __name__ == "__main__":
    main()
