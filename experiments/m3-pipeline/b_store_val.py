"""B's wrong reads on store-val, R6's cap (M3 S12; m3.detector_threshold):
M0's reads of v1-val (not re-run: "Compute budget") and S12's of v3-val,
each from its own run's per-photo rows, counted the way the pipeline is
counted for R6 (m3.photo_outcomes): a scored expiry right, wrong or none,
and a date read from a photo with no expiry in frame a wrong read.

    python scripts/run_baseline.py --reader b --set v3-val     # Scanify's venv: seconds
    python experiments/m3-pipeline/b_store_val.py              # -> results/runs/m3-b-store-val.json

Laptop only, as R3's milliseconds are: the per-photo rows stay in
data/store/runs/ (gitignored, the store's), and the file written holds
counts and run names only. A pull leaves it alone (the cluster has none).
"""
from __future__ import annotations

import json
from collections import Counter

from bestbefore import m3, runs, store, store_train


def newest(name: str):
    found = sorted(d for d in store.RUNS_DIR.glob(f"*-{name}") if (d / "results.jsonl").exists())
    if not found:
        raise SystemExit(f"no {name} run under {store.RUNS_DIR}")
    return found[-1]


def counts(rows: list[dict]) -> dict:
    """Scored photos right / wrong / none; photos with nothing to score, and
    on how many of them a date was read (claimed: a wrong read for R6)."""
    scored = Counter(r["score"] for r in rows if r["score"])
    unscored = [r for r in rows if not r["score"]]
    out = {"photos": len(rows), "scored": sum(scored.values()), **{o: scored[o] for o in ("right", "wrong", "none")},
           "unscored": len(unscored), "claimed": sum(r["read"] is not None for r in unscored)}
    out["wrong_for_r6"] = out["wrong"] + out["claimed"]
    return out


def main() -> None:
    v1_run, v3_run = newest("baseline-b-store"), newest("baseline-b-v3-val")
    split = store_train.v1_split()
    v1_rows = [json.loads(line) for line in open(v1_run / "results.jsonl")]
    v1_val = [r for r in v1_rows if split.get(r["id"]) == "val"]
    v3_val = [json.loads(line) for line in open(v3_run / "results.jsonl")]
    v3_ids = {p for p, part in store_train.v3_split().items() if part == "val"}
    if {r["id"] for r in v3_val} != v3_ids:
        raise SystemExit(f"{v3_run.name} didn't read exactly v3-val's {len(v3_ids)} photos")
    out = {"v1-val": {"run": v1_run.name, "scanify_commit": runs.read_json(v1_run / "run.json")["config"]["scanify_commit"],
                      **counts(v1_val)},
           "v3-val": {"run": v3_run.name, "scanify_commit": runs.read_json(v3_run / "run.json")["config"]["scanify_commit"],
                      **counts(v3_val)}}
    out["wrong"] = out["v1-val"]["wrong_for_r6"] + out["v3-val"]["wrong_for_r6"]
    runs.write_json(m3.B_STORE_VAL_PATH, out)
    for part in ("v1-val", "v3-val"):
        c = out[part]
        print(f"B on {part}: {c['photos']} photos, {c['scored']} scored {c['right']} / {c['wrong']} / {c['none']}, "
              f"{c['unscored']} with no expiry to score ({c['claimed']} with a date read)")
    print(f"B's wrong reads on store-val, R6's cap: {out['wrong']} -> {m3.B_STORE_VAL_PATH}")


if __name__ == "__main__":
    main()
