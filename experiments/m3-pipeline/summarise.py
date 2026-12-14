"""M3 S12, the operating points end to end on validation, rebuilt from the
run records: R4 for every reader configuration, R5 and R6 for each detector,
every reader at R6's threshold, where photos were lost, the photo arm beside
them, and reading against understanding (table 2).

    scripts/pull_cluster_results.sh                            # runs -> laptop
    python experiments/m3-pipeline/b_store_val.py              # B's store-val count, once
    python experiments/m3-pipeline/summarise.py --decide       # m3.decisions() -> m3-decisions.json
    python experiments/m3-pipeline/summarise.py --write        # and update README.md

Reads: each CTC run's suites.json and the VLM's crop and photo records (R4's
inputs, m3.r4); scripts/score_pipeline.py's records, m3-pipeline-<detector>-
<reader>-<set> (counts by threshold, before and after the strip); B's
store-val count (m3-b-store-val.json); understanding.py's records. Works R4
to R6 out again with m3.py's own functions and warns (exit 1) if they differ
from m3-decisions.json. Counts only: no key, no text, no answer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bestbefore import m1, m3, runs

README = Path(__file__).parent / "README.md"
SETS = m3.R4_SETS
TAGS = ("clean", "dot-matrix", "sideways", "small-print", "other-face")
LOST = ("detector", "reader", "role", "derived", "right")
DETECTOR_LABEL = {m3.STAND_IN: "M2's stand-in, `gen-rot-1280` seed 0", m3.M2B_DETECTOR: "M2b's `n1280-ft-s0`"}


# --- Formatting --------------------------------------------------------------------------------------

def num(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.1f}"


def rwn(t: dict | None) -> str:
    return "—" if t is None else f"{num(t.get('right', 0))} / {num(t.get('wrong', 0))} / {num(t.get('none', 0))}"


def thr(t: float | None) -> str:
    return "none" if t is None else f"{t:.4g}"


def table(head: list[str], rows: list[list[str]], left: int = 1) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


# --- Reading the records ---------------------------------------------------------------------------------

def at(rows: list[dict], t: float) -> dict:
    """R4's reads with those under t made none: right / wrong / none over the dates."""
    dates = [r for r in rows if r["outcome"] is not None]
    kept = [r for r in dates if (r["score"] or 0.0) >= t]
    right, wrong = sum(r["outcome"] == "right" for r in kept), sum(r["outcome"] == "wrong" for r in kept)
    return {"right": right, "wrong": wrong, "none": len(dates) - right - wrong}


def pipeline(detector: str, config: str, set_name: str, t: float | None, runs_dir: Path) -> dict | None:
    """A reader's newest full pipeline record on a set with a detector, read at `t` (its R4)."""
    found = m3._newest(m3.pipeline_name(detector, config, set_name),
                       lambda r: "results" in r and r["config"].get("min_score") == t
                       and r["config"].get("limit") is None, runs_dir)
    return None if found is None else {**found[1], "run": found[0].name}


def claims(s: dict) -> str:
    """A pipeline summary's photos with no expiry in frame: how many claimed a date."""
    return f"{s['no_expiry']['claimed']} of {s['no_expiry']['n']}"


def outcome_counts(summary: dict, set_name: str) -> dict:
    """R5 and R6's count of a summary (m3.photo_outcomes): right, wrong (a claim
    counted), none."""
    rows = m3.photo_outcomes(summary, set_name)
    return {o: sum(r["outcome"] == o for r in rows) for o in ("right", "wrong", "none")}


# --- The blocks ---------------------------------------------------------------------------------------------

def r4_block(runs_dir: Path) -> tuple[str, dict]:
    inputs, found = m3.r4_inputs(runs_dir), m3.r4(runs_dir)
    rows = []
    for config, got in found.items():
        reads = inputs[config]["reads"]
        cells = [f"`{config}`", thr(got["threshold"])]
        for s in SETS:
            cells += [num(got["dates"][s]), rwn(at(reads[s], 0.0)), rwn(at(reads[s], got["threshold"]))]
        rows.append(cells)
    missing = [c for c, v in inputs.items() if v is None]
    text = ("**R4**, each reader configuration's confidence threshold: the lowest at which, on real-val and on "
            "store-val each, wrong reads kept are at most max(1, 2% of the set's dates). A CTC run and the "
            "VLM's crop arm on the sets' crop suites (every date box drawn by hand, its text known), the photo "
            "arm on its constrained answers (a date claimed where none is in view counted wrong). No detector "
            "takes part, so one threshold serves both.\n\n"
            + table(["Configuration", "R4", "real-val dates", "no threshold", "at R4", "store-val dates",
                     "no threshold", "at R4"], rows))
    if missing:
        text += "\n\nNot scored, so no R4: " + ", ".join(f"`{c}`" for c in missing) + "."
    return text, found


def sweep_block(detector: str, reader: str, r4: dict, b_wrong: int, runs_dir: Path) -> tuple[str, dict | None]:
    """R6's sweep for one reader configuration with one detector, both strip variants."""
    t = (r4.get(reader) or {}).get("threshold")
    recs = {s: pipeline(detector, reader, s, t, runs_dir) for s in SETS}
    if None in recs.values():
        return f"`{reader}` with {DETECTOR_LABEL[detector]}: not run end to end at its R4 yet.", None
    points = m3.operating_points(recs, b_wrong)
    real_n = sum(1 for _ in m3.photo_outcomes(recs["real-val"]["results"]["no_strip"][
        next(iter(recs["real-val"]["results"]["no_strip"]))], "real-val"))
    rows = []
    for key in sorted(recs["store-val"]["results"]["strip"], key=float):
        cells = [thr(float(key))]
        for v in m3.STRIP_VARIANTS:
            sv = outcome_counts(recs["store-val"]["results"][v][key], "store-val")
            rv = outcome_counts(recs["real-val"]["results"][v][key], "real-val")
            ok = sv["wrong"] <= b_wrong and rv["wrong"] <= m3.WRONG_CAP * real_n
            cells += [rwn(sv), rwn(rv), "yes" if ok else "no"]
        marks = [m for m, x in (("base", points["R6"]["base"]), ("**R6**", points["R6"]["threshold"]))
                 if x is not None and abs(x - float(key)) < 1e-12]
        rows.append(cells + [", ".join(marks)])
    head = ["Threshold", "store-val, no strip", "real-val, no strip", "within caps", "store-val, strip",
            "real-val, strip", "within caps", ""]
    text = (f"`{reader}` at its R4 ({thr(t)}), right / wrong / none by photo (a date claimed where no expiry is "
            f"in frame counted wrong); caps: store-val wrong at most B's {b_wrong}, real-val at most "
            f"{num(m3.WRONG_CAP * real_n)} ({m3.WRONG_CAP:.0%} of {real_n} photos).\n\n" + table(head, rows))
    return text, {"points": points, "records": recs}


def readers_block(detector: str, r4: dict, t: float, strip: bool, runs_dir: Path) -> str:
    """Every reader configuration end to end at one detector threshold."""
    variant = "strip" if strip else "no_strip"
    head = ["Reader", "R4"]
    for s in SETS:
        head += [f"{s} printed", "derived", "no expiry: claimed"]
    head += ["read s a photo (store-val)"]
    rows, lost_rows, tag_rows = [], [], []
    for config in [*m3.CTC_CONFIGS, *m3.VLM_CROP]:
        if config not in r4:
            continue
        recs = {s: pipeline(detector, config, s, r4[config]["threshold"], runs_dir) for s in SETS}
        if None in recs.values():
            rows.append([f"`{config}`", thr(r4[config]["threshold"])] + ["not run"] * (3 * len(SETS) + 1))
            continue
        keys = {s: next((k for k in recs[s]["results"][variant] if abs(float(k) - t) < 1e-12), None) for s in SETS}
        if None in keys.values():                       # its newest record didn't sweep this threshold
            rows.append([f"`{config}`", thr(r4[config]["threshold"])] + [f"not run at {thr(t)}"] * (3 * len(SETS) + 1))
            continue
        cells = [f"`{config}`", thr(r4[config]["threshold"])]
        for s in SETS:
            summ = recs[s]["results"][variant][keys[s]]
            cells += [rwn(summ["printed"]["all"]), rwn(summ["derived"]), claims(summ)]
        cells.append(f"{recs['store-val']['seconds']['read_per_photo']:.2f}")
        rows.append(cells)
        for s in SETS:
            lost = recs[s]["results"][variant][keys[s]]["lost"].get("printed", {})
            lost_rows.append([f"`{config}`", s] + [num(lost.get(x, 0)) for x in LOST if x != "derived"])
        by_tag = recs["store-val"]["results"][variant][keys["store-val"]]["printed"]["by_tag"]
        tag_rows.append([f"`{config}`"] + [rwn(by_tag.get(tg)) for tg in TAGS if tg != "other-face"])
    return ("\n\n".join([
        table(head, rows),
        "Where printed expiries were lost (the first stage that failed each):",
        table(["Reader", "Set", "detector", "reader", "role", "right"], lost_rows, left=2),
        "store-val's printed expiries by tag, right / wrong / none:",
        table(["Reader", *(tg for tg in TAGS if tg != "other-face")], tag_rows)]))


def photo_arm_block(r4: dict, runs_dir: Path) -> str:
    """The photo arm beside the pipeline: its own records, no detector."""
    rows = []
    for model, label in (("untrained", "untrained, free (S7)"), ("untrained-grammar", "untrained, constrained (S7b)"),
                         ("ft", "fine-tuned, free (S11)"), ("ft-grammar", "fine-tuned, constrained (S11)")):
        found = m3._newest(f"vlm-val-{model}", lambda r: all(s in (r.get("results") or {}) for s in SETS), runs_dir)
        if found is None:
            continue
        rec = found[1]["results"]
        config = next((c for c, m in m3.VLM_PHOTO.items() if m == model), None)
        cells = [label]
        for s in SETS:
            e = rec[s]["expiry"]
            cells += [rwn(e), num(e.get("claimed", 0))]
        if config in r4:
            reads = m3.r4_inputs(runs_dir)[config]["reads"]
            cells += [thr(r4[config]["threshold"])] + [rwn(at(reads[s], r4[config]["threshold"])) for s in SETS]
        else:
            cells += ["—"] * (1 + len(SETS))
        rows.append(cells)
    return ("The VLM's photo arm on the same photos (no detector, no rules; its own records), its expiry right / "
            "wrong / none, with the dates it claimed where none is in frame; at R4 a claim counts wrong:\n\n"
            + table(["Photo arm", "real-val", "claimed", "store-val", "claimed", "R4", "real-val at R4",
                     "store-val at R4"], rows))


def understanding_block(detector: str, t: float | None, strip: bool | None, runs_dir: Path) -> str:
    found = m3._newest(f"understanding-{detector}", lambda r: "results" in r, runs_dir)
    if found is None:
        return "Reading against understanding: understanding.py hasn't run with this detector."
    rec = found[1]
    warn = ""
    if t is None or abs(rec["config"]["threshold"] - t) > 1e-12 or rec["config"]["strip"] != strip:
        warn = (f"\n\n**Warning:** understanding.py ran at threshold {rec['config']['threshold']}, strip "
                f"{rec['config']['strip']}; R6 and R5 say {t}, {strip}.")
    rows, lost_rows = [], []
    for pair, label in (("untrained", "untrained"), ("ft", "fine-tuned")):
        for s in SETS:
            res = rec["results"][pair][s]
            for g in ["printed", *(f"printed:{tg}" for tg in TAGS), "derived"]:
                x = res["groups"].get(g)
                if not x:
                    continue
                rows.append([label, s, g.replace("printed:", "printed, "), num(x["n"]),
                             *(num(x[c]) for c in ("both", "only_pipeline", "only_photo", "neither"))])
            c = res["no_expiry_claims"]
            if c["n"]:
                rows.append([label, s, "no expiry in frame: claimed", num(c["n"]),
                             *(num(c[k]) for k in ("both", "only_pipeline", "only_photo", "neither"))])
            g = res["groups"].get("printed")
            if g:
                for cls in ("only_pipeline", "only_photo", "neither"):
                    if g[cls]:
                        lost_rows.append([label, s, cls.replace("_", " "),
                                          ", ".join(f"{k} {v}" for k, v in sorted(g["lost_where"][cls].items())),
                                          ", ".join(f"{k} {v}" for k, v in sorted(g["photo_outcome"][cls].items()))])
    return (f"Reading against understanding (decision 23, table 2) with {DETECTOR_LABEL[detector]} at "
            f"{thr(rec['config']['threshold'])}, strip {'on' if rec['config']['strip'] else 'off'}: the pipeline "
            "with the VLM's crop arm against its photo arm (constrained), each at its R4, photo by photo; "
            "the pipeline right, the photo arm right. For a claim, whether a date was claimed.\n\n"
            + table(["Model", "Set", "Expiries", "Photos", "both", "only the pipeline", "only the photo arm",
                     "neither"], rows, left=3)
            + "\n\nEach disagreement on printed expiries: where the pipeline lost it, and the photo arm's answer:\n\n"
            + table(["Model", "Set", "Which", "Pipeline lost at", "Photo arm"], [r for r in lost_rows], left=5)
            + warn)


def block(runs_dir: Path) -> str:
    decided = runs.read_json(runs_dir / m3.DECISIONS_PATH.name) or {}
    out = []
    r4_text, r4 = r4_block(runs_dir)
    out += ["### R4", r4_text]
    b = runs.read_json(runs_dir / m3.B_STORE_VAL_PATH.name)
    if b is None or "R3" not in decided:
        out.append("R5 and R6 wait for B's store-val count (b_store_val.py) and R3 in m3-decisions.json.")
        return "\n\n".join(out)
    reader = m3.r3_run(decided)
    out.append(f"**B on store-val** (R6's cap): v1-val {rwn(b['v1-val'])} of {b['v1-val']['scored']} scored, "
               f"{b['v1-val']['claimed']} of {b['v1-val']['unscored']} without an expiry claimed (M0, "
               f"`{b['v1-val']['run']}`); v3-val {rwn(b['v3-val'])} of {b['v3-val']['scored']}, "
               f"{b['v3-val']['claimed']} of {b['v3-val']['unscored']} claimed (S12, `{b['v3-val']['run']}`): "
               f"**{b['wrong']} wrong reads**.")
    warnings = []
    for detector in m3.DETECTORS:
        out.append(f"### {DETECTOR_LABEL[detector]}")
        text, found = sweep_block(detector, reader, r4, b["wrong"], runs_dir)
        out += [f"R6's sweep for R3's reader, seed {m3.R3_SEED}:", text]
        if found is None:
            continue
        p = found["points"]
        r5, r6 = p["R5"], p["R6"]
        if r6["base"] is not None:
            out.append(f"**R6 without the strip: {thr(r6['base'])}. R5 at it** on store-val: without the strip "
                       f"{rwn(r5['before'])}, with it {rwn(r5['after'])}: {r5['added']['right']:+d} right, "
                       f"{r5['added']['wrong']:+d} wrong, so the strip **{'stays' if r5['strip'] else 'goes'}**. "
                       f"**R6: {thr(r6['threshold'])}**" + (" (the base)." if r6['threshold'] == r6['base'] else "."))
        else:
            out.append("**No threshold keeps within both caps without the strip: R5 and R6 undecided.**")
        for seed in (s for s in m3.SEEDS if s != m3.R3_SEED):
            other = reader.rsplit("-s", 1)[0] + f"-s{seed}"
            t2, f2 = sweep_block(detector, other, r4, b["wrong"], runs_dir)
            if f2 is not None:
                q = f2["points"]["R6"]
                out.append(f"Seed {seed}, deciding nothing: R6 would be {thr(q['threshold'])} (base "
                           f"{thr(q['base'])}, strip {'kept' if q['strip'] else 'dropped'}).")
        mine = (decided.get("R6") or {}).get(detector) or {}
        if mine.get("threshold") != r6["threshold"] or (decided.get("R5") or {}).get(detector, {}).get("strip") != r5.get("strip"):
            warnings.append(f"{detector}: m3-decisions.json holds R5 {((decided.get('R5') or {}).get(detector) or {}).get('strip')}, "
                            f"R6 {mine.get('threshold')}; the records give {r5.get('strip')}, {r6['threshold']}")
        if r6["threshold"] is not None:
            out += [f"Every reader at R6's threshold ({thr(r6['threshold'])}), strip "
                    f"{'on' if r6['strip'] else 'off'}, each at its R4, right / wrong / none:",
                    readers_block(detector, r4, r6["threshold"], r6["strip"], runs_dir),
                    understanding_block(detector, r6["threshold"], r6["strip"], runs_dir)]
    out += ["### The photo arm", photo_arm_block(r4, runs_dir)]
    file_r4 = {c: v["threshold"] for c, v in (decided.get("R4") or {}).items()}
    if file_r4 != {c: v["threshold"] for c, v in r4.items()}:
        warnings.append("m3-decisions.json's R4 differs from the records'")
    if warnings:
        out.append("**Warning:** " + "; ".join(warnings) + ".")
    return "\n\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="update README.md")
    ap.add_argument("--decide", action="store_true", help="write m3.decisions() to m3-decisions.json first")
    ap.add_argument("--runs-dir", type=Path, default=runs.RUNS_DIR)
    args = ap.parse_args()
    if args.decide:
        decided = m3.decisions()
        runs.write_json(m3.DECISIONS_PATH, decided)
        print(f"R3 {decided.get('R3', {}).get('reader')}; R5 "
              f"{ {d: v.get('strip') for d, v in (decided.get('R5') or {}).items()} }; R6 "
              f"{ {d: v.get('threshold') for d, v in (decided.get('R6') or {}).items()} } -> {m3.DECISIONS_PATH}\n")
    text = block(args.runs_dir)
    print(text)
    if args.write:
        README.write_text(m1.replace_results(README.read_text(), text))
        print(f"\nupdated {README}")
    if "**Warning:**" in text:
        print("\nwarning: a check above failed", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
