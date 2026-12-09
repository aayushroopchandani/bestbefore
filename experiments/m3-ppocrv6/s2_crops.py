"""PP-OCRv6 off the shelf on real-val: why S9 and the GPU job read 172 exact
texts where S2 read 169 (M3 S10). Runs on the cluster's login node, where
S2's crop files are; light (two passes of 187 crops on 4 threads), niced.

    cd ~/bestbefore && module load Python/3.11.11 && source .venv/bin/activate
    OMP_WAIT_POLICY=PASSIVE nice python experiments/m3-ppocrv6/s2_crops.py

1. S2's own reads (PaddleOCR on Paddle, S2's pad-0 crop files, read turned)
   against the GPU job's (the official ONNX file through onnx_run, S3's
   suite crops), crop by crop: the texts alike, and the crops whose exact
   text or date outcome differs.
2. The GPU job's very reading path (onnx_run.read_oriented, batches of 64,
   ppocr.spec(), whose batches hold one padded width, so a read depends on
   its own crop only) on S2's crop files and on S3's crops: the same reader
   on both, so a difference left is the crop files'.

Real-val is ExpDate's (public); S2's rows of store crops are never read.
Prints counts and real-val crop numbers (r0001 to r0187) only.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from bestbefore import m3, runs
from bestbefore.config import generated_dir
from bestbefore.reader import data, metrics, onnx_run, shards, train

S2_RUN = "20261113-185541-m3-crop-experiment"


def fold(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def main() -> None:
    s2_dir = generated_dir() / "m3" / "crop-experiment" / S2_RUN
    s2 = {}
    with open(s2_dir / "scored.jsonl") as f:
        for r in map(json.loads, f):
            if (r["set"], r["reader"], r["mode"], r["pad"]) == ("real-val", "ppocrv6", "turned", 0.0):
                s2[r["key"]] = r
    run_dir = m3.finished_run("ppocrv6-off")
    job = runs.read_json(run_dir / "rows" / "real-val.json")
    keys = sorted(s2)
    assert len(keys) == len(job) and all(s2[k]["truth"] == r["truth"] for k, r in zip(keys, job)), "not the same crops"
    print(f"1. S2's reads: exact {sum(s2[k]['exact'] for k in keys)}, "
          f"{dict(Counter(s2[k]['outcome'] for k in keys))}; the GPU job's: exact {sum(r['exact'] for r in job)}, "
          f"{dict(Counter(r['outcome'] for r in job))}")
    print(f"   texts alike (case and spaces folded): {sum(fold(s2[k]['text']) == fold(r['text']) for k, r in zip(keys, job))}"
          f" of {len(job)}")
    moved = [(k, s2[k]["exact"], r["exact"], s2[k]["outcome"], r["outcome"], s2[k]["k"], r["k"])
             for k, r in zip(keys, job) if (s2[k]["exact"], s2[k]["outcome"]) != (r["exact"], r["outcome"])]
    print("   crops whose exact text or outcome differs (crop, exact S2 -> job, outcome S2 -> job, turns read):")
    for k, e2, e3, o2, o3, k2, k3 in moved:
        print(f"     {k}: exact {e2} -> {e3}, {o2} -> {o3}, turns {k2} and {k3}")

    record = runs.read_json(run_dir / "run.json")
    probs = onnx_run.OnnxReader(Path(record["export"]["onnx"]), 4)
    spec = train.reader_spec("ppocrv6")
    env = shards.open_pile(generated_dir() / "m3" / "crops" / "real-val")
    try:
        found = list(shards.records(env, "real-val"))
    finally:
        env.close()
    views = {"S3's suite crops": [data.plain_view(np.asarray(c.image()), c.box, 0.0) for c in found],
             "S2's crop files": [np.asarray(Image.open(s2_dir / "crops" / f"{k}-p0.png").convert("RGB")) for k in keys]}
    exact = {}
    for name, images in views.items():
        reads = onnx_run.read_oriented(probs, images, 64, spec)
        exact[name] = [metrics.exact(r.text, c.text) for (r, _), c in zip(reads, found)]
        print(f"2. the job's ONNX path on {name}: exact {sum(exact[name])} of {len(found)}")
    a, b = views.values()
    print(f"   exact differs on: {[k for k, x, y in zip(keys, *exact.values()) if x != y]}; "
          f"same size {sum(x.shape == y.shape for x, y in zip(a, b))} of {len(keys)}, "
          f"median short side {np.median([min(x.shape[:2]) for x in a]):.0f} and {np.median([min(y.shape[:2]) for y in b]):.0f} px")
    print(f"   sizes of the moved crops (S3, S2): {[(a[keys.index(k)].shape[:2], b[keys.index(k)].shape[:2]) for k, *_ in moved]}")


if __name__ == "__main__":
    main()
