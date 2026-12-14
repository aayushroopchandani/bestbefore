"""Reading against understanding, table 2 (M3 S12; decision 23): on the same
photos, the pipeline with the VLM's crop arm against the VLM's photo arm
held to the grammar, photo by photo. Cluster-side: both read the store's
owner-only rows; this prints and records counts only.

    # on the cluster's login node, after R5 and R6 are decided on the laptop
    python experiments/m3-pipeline/understanding.py --detector m2b-n1280-ft-s0 --threshold 0.2 --strip

Pairs, one model in both: the untrained crop arm in the pipeline against the
untrained photo arm, and the fine-tuned against the fine-tuned. The pipeline
at the detector threshold and strip given (R6's and R5's for that detector:
summarise.py checks they are), each reader at its R4 as the job ran it; the
photo arm's constrained answers at their own R4 (m3.r4(): an answer under
it is none). Per set: printed expiries both right, only the pipeline, only
the photo arm, neither, by tag; derived expiries apart; on photos with no
expiry in frame, which claimed a date. Each disagreement with the
pipeline's "lost where" and the photo arm's outcome beside it.

Into results/runs/<ts>-m3-understanding-<detector>/run.json: those counts,
the inputs' run names and thresholds. No key, no text, no answer.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bestbefore import m3, runs
from bestbefore.reader import vlm

PAIRS = {"untrained": ("vlm-crop-untrained", "vlm-photo-untrained"), "ft": ("vlm-crop-ft", "vlm-photo-ft")}
CLASSES = ("both", "only_pipeline", "only_photo", "neither")


def pipeline_rows(detector: str, config: str, r4: dict) -> dict[str, tuple[str, list[dict]]]:
    """The pipeline's per-photo rows (owner-only) of a crop arm with one
    detector on each set, from its newest full record at its R4."""
    t = r4[config]["threshold"]
    out = {}
    for s in m3.R4_SETS:
        found = m3._newest(m3.pipeline_name(detector, config, s),
                           lambda r: "results" in r and r["config"].get("min_score") == t
                           and r["config"].get("limit") is None)
        if found is None:
            raise SystemExit(f"no full pipeline record of {config} on {s} with {detector} at its R4 {t}")
        d, rec = found
        out[s] = (d.name, json.loads(Path(rec["rows"], "rows.json").read_text()))
    return out


def photo_rows(model: str) -> tuple[str, dict[str, list[dict]]]:
    """The photo arm's constrained answers (owner-only), by set."""
    found = m3._newest(f"vlm-val-{model}", lambda r: all(s in (r.get("results") or {}) for s in vlm.VAL_SETS))
    if found is None:
        raise SystemExit(f"no finished run m3-vlm-val-{model}")
    d, rec = found
    folder = Path(rec["answers"])
    return d.name, {s: json.loads((folder / f"{s}.json").read_text()) for s in m3.R4_SETS}


def photo_outcome(row: dict, t: float) -> str:
    """The photo arm's expiry at its R4: right, wrong, none; claimed or null
    on a photo with no expiry in frame (vlm.score_answer)."""
    truth = None if row["truth"] is None else vlm.Answer(*(vlm.to_expiry(row["truth"][f]) for f in vlm.FIELDS))
    kept = row["confidence"] is not None and row["confidence"] >= t
    return vlm.score_answer(truth, (row["answer"] or {}) if kept else {}).get("expiry")


def compare(pipe: list[dict], photo: list[dict], threshold: float, strip: bool, photo_t: float) -> dict:
    """Photo by photo: the pipeline's answer at `threshold` (after the strip
    or before it) against the photo arm's at its R4."""
    answers = {r["key"]: r for r in photo}
    missing = [r["key"] for r in pipe if r["key"] not in answers]
    if missing:
        raise SystemExit(f"{len(missing)} of the pipeline's photos have no photo-arm answer")
    groups: dict[str, dict] = {}

    def group(name: str) -> dict:
        return groups.setdefault(name, {"n": 0, **{c: 0 for c in CLASSES}, "pipeline": Counter(),
                                        "photo": Counter(), "lost_where": {c: Counter() for c in CLASSES[1:]},
                                        "photo_outcome": {c: Counter() for c in CLASSES[1:]}})
    claims = {"n": 0, **{c: 0 for c in ("both", "only_pipeline", "only_photo", "neither")}}
    for r in pipe:
        a = r["answers"][_key(r, threshold)]
        a = a if strip else a["no_strip"]
        p = answers[r["key"]]
        truth = None if p["truth"] is None else p["truth"]["expiry"]
        if truth != r["truth"]:
            raise SystemExit("the pipeline's and the photo arm's truths differ on a photo")
        po = photo_outcome(p, photo_t)
        if r["how"] == "none":
            pc, qc = a["claimed"], po == "claimed"
            claims["n"] += 1
            claims["both" if pc and qc else "only_pipeline" if pc else "only_photo" if qc else "neither"] += 1
            continue
        right_p, right_q = a["score"] == "right", po == "right"
        c = "both" if right_p and right_q else "only_pipeline" if right_p else "only_photo" if right_q else "neither"
        names = ["derived"] if r["how"] == "derived" else ["printed", f"printed:{r['tag']}"]
        for name in names:
            g = group(name)
            g["n"] += 1
            g[c] += 1
            g["pipeline"][a["score"]] += 1
            g["photo"][po] += 1
            if c != "both":
                g["lost_where"][c][a["lost"]] += 1
                g["photo_outcome"][c][po] += 1
    plain = {k: {**{x: (dict(v) if isinstance(v, Counter) else
                        {c: dict(n) for c, n in v.items()} if isinstance(v, dict) else v)
                    for x, v in g.items()}} for k, g in groups.items()}
    return {"groups": plain, "no_expiry_claims": claims}


def _key(row: dict, threshold: float) -> str:
    """The answers' key for `threshold` (as the job wrote it, str(float))."""
    for k in row["answers"]:
        if abs(float(k) - threshold) < 1e-12:
            return k
    raise SystemExit(f"threshold {threshold} wasn't swept")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detector", required=True, choices=m3.DETECTORS)
    ap.add_argument("--threshold", type=float, required=True, help="R6's for this detector")
    strip = ap.add_mutually_exclusive_group(required=True)
    strip.add_argument("--strip", dest="strip", action="store_true", help="R5 kept the strip")
    strip.add_argument("--no-strip", dest="strip", action="store_false", help="R5 dropped it")
    args = ap.parse_args()
    r4 = m3.r4()
    out, inputs = {}, {}
    for pair, (crop, photo) in PAIRS.items():
        if crop not in r4 or photo not in r4:
            raise SystemExit(f"no R4 for {crop} or {photo}")
        pipe = pipeline_rows(args.detector, crop, r4)
        photo_run, answers = photo_rows(m3.VLM_PHOTO[photo])
        out[pair] = {s: compare(pipe[s][1], answers[s], args.threshold, args.strip, r4[photo]["threshold"])
                     for s in m3.R4_SETS}
        inputs[pair] = {"pipeline": {s: pipe[s][0] for s in m3.R4_SETS}, "photo": photo_run,
                        "crop_r4": r4[crop]["threshold"], "photo_r4": r4[photo]["threshold"]}
        for s in m3.R4_SETS:
            g = out[pair][s]["groups"].get("printed", {})
            print(f"{pair} {s} printed: " + ", ".join(f"{c} {g.get(c, 0)}" for c in CLASSES)
                  + f"; no expiry in frame {out[pair][s]['no_expiry_claims']}", flush=True)
    record = runs.start_run(f"m3-understanding-{args.detector}",
                            {"detector": args.detector, "threshold": args.threshold, "strip": args.strip,
                             "inputs": inputs})
    runs.update_run(record, results=out)
    print(f"run record {record}")


if __name__ == "__main__":
    main()
