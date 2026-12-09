"""Rebuild the VLM's results (M3 S11) from the run records: both arms,
untrained against fine-tuned, free against constrained, GGUF against HF;
and the reading table, every reader on the crop suites.

    scripts/pull_cluster_results.sh                       # runs -> laptop
    python experiments/m3-vlm/summarise.py                # print
    python experiments/m3-vlm/summarise.py --write        # and update README.md

Reads: the two fine-tunes' records (GPU job 74592; their validation, HF in
bf16 on the GPU, is a hint: decision 16); the GGUF files' checks
(score_vlm.py tensors, compare, crops-compare; train_vs_gguf.py on all the
photos); the photo arm on real-val and store-val photos (score_vlm.py val:
untrained free S7, constrained S7b, fine-tuned both S11) and what the
grammar changed; the crop arm on every crop suite (score_vlm.py crops:
untrained S7b, fine-tuned S11) and its kept turn against the right-way-up
read (turns.py); the CTC readers' suites.json (S10) and the laptop's
timings. Works R4 out for both fine-tuned arms with m3.threshold
(the photo arm on its constrained answers, a date claimed where none is in
view counted wrong; the crop arm on real-val's and store-val's crops).
Counts only: the store's records hold tallies by tag and confidences with
outcomes, never a key, a text or an answer.
"""
from __future__ import annotations

from pathlib import Path
from statistics import mean

from bestbefore import m2_results, m3, runs

SUITES = m3.SCORE_SUITES
SETS = ("real-val", "store-val")
STRATA = {"synth-val": ("clean", "curved", "dot-matrix", "mixed", "month-word", "sideways", "small"),
          "synth-val-v2": ("dense-panel", "embossed", "glued", "line-pair", "nozzle-rows", "upside-down",
                           "window", "worn")}
TAGS = ("clean", "dot-matrix", "sideways", "small-print", "other-face")
PHOTO_MODELS = (("untrained", "untrained, free (S7)"), ("untrained-grammar", "untrained, constrained (S7b)"),
                ("ft", "fine-tuned, free"), ("ft-grammar", "**fine-tuned, constrained**"))
CROP_MODELS = (("untrained", "untrained (S7b)"), ("crop-ft", "**fine-tuned**"))
R4_SETS = ("real-val", "store-val")      # R4's sets, each on its own


# --- The records ---------------------------------------------------------------------------------------

def record(name: str, runs_dir: Path, done=lambda r: True) -> dict | None:
    """The newest record of run m3-<name> that `done` accepts, with its folder's name as "run"."""
    for d in reversed(m3.run_dirs(name, runs_dir)):
        rec = runs.read_json(d / "run.json")
        if rec and done(rec):
            return {**rec, "run": d.name}
    return None


def val_record(model: str, runs_dir: Path) -> dict | None:
    return record(f"vlm-val-{model}", runs_dir, lambda r: all(s in (r.get("results") or {}) for s in SETS))


def crop_records(model: str, runs_dir: Path) -> dict[str, dict] | None:
    out = {s: record(f"vlm-crops-{model}-{s}", runs_dir, lambda r: "ended" in r) for s in SUITES}
    return None if None in out.values() else out


def seeds(name: str, runs_dir: Path, which=m3.SEEDS) -> list[dict] | None:
    out = []
    for s in which:
        d = m3.finished_run(name.format(s=s), runs_dir)
        suites = runs.read_json(d / m3.SUITES_FILE) if d else None
        if suites is None:
            return None
        out.append(suites["suites"])
    return out


def readers(runs_dir: Path) -> dict[str, list[dict]] | None:
    """Every reader of the reading table, as its runs' suites ({suite: {"tally": ...}}), seeds apart."""
    arm = (runs.read_json(runs_dir / m3.DECISIONS_PATH.name) or {}).get("R2", {}).get("arm")
    out = {f"CRNN `{arm}`": seeds(f"crnn-{arm}-s{{s}}", runs_dir) if arm else None,
           "PP-OCRv6 off the shelf": seeds("ppocrv6-off", runs_dir, (None,)),
           "PP-OCRv6 fine-tuned": seeds("ppocrv6-ft-s{s}", runs_dir)}
    for model, label in (("untrained", "VLM crop arm, untrained"), ("crop-ft", "VLM crop arm, fine-tuned")):
        recs = crop_records(model, runs_dir)
        out[label] = [{s: r for s, r in recs.items()}] if recs else None
    return out


# --- Formatting --------------------------------------------------------------------------------------

def num(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.1f}"


def rwn(t: dict) -> str:
    return f"{num(t.get('right', 0))} / {num(t.get('wrong', 0))} / {num(t.get('none', 0))}"


def secs(s: float) -> str:
    return f"{1000 * s:.1f} ms" if s < 1 else f"{s:.2f} s"


def table(head: list[str], rows: list[list[str]], left: int = 1) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def tally(runs_: list[dict], suite: str, group: str = "all") -> dict | None:
    """A reader's tally of one suite and group, the mean over its seeds; None where the group is empty."""
    rows = [r[suite]["tally"].get(group) for r in runs_]
    if any(r is None for r in rows):
        return None
    return {k: mean(r[k] for r in rows) for k in ("n", "exact", "cer", "right", "wrong", "none", "no_truth")}


# --- R4 ---------------------------------------------------------------------------------------------

PHOTO_OUTCOME = {"claimed": "wrong", "null": None}     # a date where none is in view is a wrong read


def photo_reads(rec: dict) -> dict[str, list[dict]]:
    """The photo arm's expiry answers as R4's reads: confidence (0 when none) and outcome."""
    return {s: [{"score": c or 0.0, "outcome": PHOTO_OUTCOME.get(o, o)} for c, o in rec["results"][s]["confidences"]]
            for s in R4_SETS}


def crop_reads(recs: dict[str, dict]) -> dict[str, list[dict]]:
    return {s: [{"score": c, "outcome": o} for c, o, _ in recs[s]["confidences"]] for s in R4_SETS}


def at(rows: list[dict], t: float) -> dict:
    """Right / wrong / none with reads under t made none."""
    dates = [r for r in rows if r["outcome"] is not None]
    kept = [r for r in dates if (r["score"] or 0.0) >= t]
    right = sum(r["outcome"] == "right" for r in kept)
    wrong = sum(r["outcome"] == "wrong" for r in kept)
    return {"right": right, "wrong": wrong, "none": len(dates) - right - wrong, "dates": len(dates)}


def r4_block(reads: dict[str, list[dict]], what: str) -> str:
    t = m3.threshold(reads)
    top = max((r["score"] or 0.0) for rows in reads.values() for r in rows)
    rows = []
    for s, rs in reads.items():
        free, kept = at(rs, 0.0), at(rs, t)
        cap = max(1.0, m3.WRONG_CAP * free["dates"])
        rows.append([s, num(free["dates"]), rwn(free), rwn(kept), f"{cap:g}"])
    head = (f"**R4 for {what}: threshold {t:.4g}**" + (" (above every read: it keeps nothing)" if t > top else "")
            + f": the lowest confidence at which, on each set alone, wrong reads kept are at most "
              f"max(1, {m3.WRONG_CAP} × its dates).")
    return head + "\n\n" + table(["Set", "Scored (a claimed date counts, as a wrong read)",
                                  "No threshold: right / wrong / none", "At R4", "Wrong allowed"], rows)


# --- The blocks -----------------------------------------------------------------------------------------

def training_block(runs_dir: Path) -> str:
    photo = record("vlm-ft-s0", runs_dir, lambda r: "ended" in r)
    crop = record("vlm-crop-ft-s0", runs_dir, lambda r: "ended" in r)
    if not (photo and crop):
        return "The fine-tunes' records aren't here."
    rows = []
    for label, r, kept in (("photo", photo, f"the last, step {photo['config']['steps']:,}"),
                           ("crop", crop, f"step {crop['best_step']:,} (best pooled)")):
        rows.append([label, f"`{r['run']}`", r["git_commit"][:7] + (" dirty" if r["git_dirty"] else ""),
                     f"{r['config']['steps']:,}", f"{r['examples_seen']:,}", f"{r['tokens_seen'] / 1e6:.1f}M",
                     f"{r['train_seconds'] / 60:.0f}", f"{r['examples_a_second']:.2f}", f"{r['tokens_a_second']:,.0f}",
                     f"{r['cuda_peak_gib']:.1f}", kept])
    out = [table(["Arm", "Run", "Commit", "Steps", "Examples", "Tokens", "Minutes", "Examples a second",
                  "Tokens a second", "Peak GiB", "Adapter kept"], rows)]
    ev = []
    for step, e in sorted(photo["evals"].items(), key=lambda kv: int(kv[0])):
        rv, sv = e["real-val"]["expiry"], e["store-val"]["expiry"]
        ev.append([f"{int(step):,}", f"{rwn(rv)}; claimed {rv.get('claimed', 0)}",
                   f"{rwn(sv)}; null {sv.get('null', 0)}, claimed {sv.get('claimed', 0)}",
                   f"{e['real-val']['mfg'].get('claimed', 0)}"])
    out += ["", "The photo arm's validation in training (HF, bf16 on the GPU, free answers: a hint), the expiry "
                "right / wrong / none:", "",
            table(["Step", "real-val (158 scored)", "store-val (34)", "real-val mfg claimed"], ev)]
    ev = [[f"{int(step):,}", f"{e['real-val']['exact']:.3f} ({round(e['real-val']['exact'] * e['real-val']['n'])})",
           f"{e['synth-val-v2']['exact']:.3f} ({round(e['synth-val-v2']['exact'] * e['synth-val-v2']['n']):,})",
           f"{e['pooled']:.4f}"] for step, e in sorted(crop["evals"].items(), key=lambda kv: int(kv[0]))]
    out += ["", "The crop arm's checkpoints (HF, bf16 on the GPU, batches of 32; decision 17 keeps the best "
                "pooled exact text):", "",
            table(["Step", "real-val exact (of 187)", "synth-val-v2 exact (of 2,400)", "pooled"], ev)]
    return "\n".join(out)


def gguf_block(runs_dir: Path) -> str:
    out, rows = [], []
    for arm, name in (("photo", "vlm-ft-files"), ("crop", "vlm-crop-ft-files")):
        r = record(name, runs_dir, lambda r: len(r.get("compared") or {}) == 2)
        if r is None:
            out.append(f"The {arm} arm's files: not checked yet.")
            continue
        m, p = r["compared"]["model"], r["compared"]["mmproj"]
        moved = m["tensors"]["differ"]
        rows.append([arm, f"{len(moved)} of {m['tensors']['count'][0]}",
                     f"{max((d.get('max_abs', 0) for d in moved.values()), default=0):.4f}",
                     f"{m['tensors']['identical']}", f"{p['tensors']['identical']} of {p['tensors']['count'][0]}",
                     f"{m['sizes'][0]:,}", ", ".join(sorted(m["keys"]["differ"])) or "none"])
    if rows:
        out.insert(0, table(["Arm", "Q8_0 tensors moved", "largest move", "Unchanged", "Projector tensors identical",
                             "Q8_0 bytes", "Keys differing"], rows))
    rows = []
    for arm, name, base in (("photo, untrained (S7): 50 real-val photos", "vlm-gguf-check", "ours"),
                            ("**photo, fine-tuned**: the same 50", "vlm-ft-gguf", "ft"),
                            ("crop, smoke (S7b): 20 real-val crops, both reads", "vlm-crop-smoke-gguf", "smoke"),
                            ("**crop, fine-tuned**: all 187, both reads", "vlm-crop-ft-gguf", "crop-ft")):
        r = record(name, runs_dir, lambda r: f"hf vs {base}" in (r.get("agreement") or {}))
        if r is None:
            rows.append([arm, "not checked yet", "", "", ""])
            continue
        label = {"hf": "HF (float32)", base: "Q8_0", f"{base}-bf16": "bf16"}
        photos = "by_reader" in r
        for i, (x, y) in enumerate((("hf", base), ("hf", f"{base}-bf16"), (base, f"{base}-bf16"))):
            a = r["agreement"][f"{x} vs {y}"]
            moves = a["expiry_confidence_max_diff"] if photos else a["score_max_diff"]
            where = ("" if photos else
                     ", ".join(f"{sum(d['k'] == k for d in a['differ'])} {turn}" for k, turn in ((0, "upright"),
                                                                                                (2, "turned"))))
            rows.append([arm if i == 0 else "", f"{label[x]} vs {label[y]}",
                         f"{a['same_text']} of {a['photos'] if photos else a['reads']}",
                         str(a["same_expiry"]) if photos else where, "" if moves is None else f"{moves:.3f}"])
        speed = {k: (r["by_reader"][k]["seconds_a_photo"]["mean"] if photos else r["info"][k]["seconds_a_read"])
                 for k in label}
        rows.append(["", f"seconds a {'photo' if photos else 'read'}, {r['config']['threads']} threads",
                     ", ".join(f"{label[k]} {v:.1f}" for k, v in speed.items()), "", ""])
    if rows:
        out += ["", "**The merged HF model (float32, CPU) against its GGUF files**, greedy, the same pixels:", "",
                table(["Arm", "Pair", "Same text", "Photos: same expiry; crops: texts apart, by turn",
                       "Confidence moves at most (same text)"], rows,
                      left=2)]
    tv = record("vlm-ft-train-vs-gguf", runs_dir, lambda r: "sets" in r)
    if tv:
        rows = [[s, str(x["photos"]), str(x["same_text"]), str(x["same_answer"]), str(x["same_expiry"]),
                 rwn(x["train"]), rwn(x["gguf"])] for s, x in tv["sets"].items()]
        out += ["", "**Training's last validation (HF, bf16 on the GPU, the adapter unmerged) against the Q8_0 "
                    "GGUF's free answers**, every photo (`train_vs_gguf.py`):", "",
                table(["Set", "Photos", "Same text", "Same answer", "Same expiry", "Training: right / wrong / none",
                       "GGUF: right / wrong / none"], rows)]
    return "\n".join(out) if out else "Not checked yet."


def photo_block(runs_dir: Path) -> str:
    recs = {m: val_record(m, runs_dir) for m, _ in PHOTO_MODELS}
    rows = []
    for s in SETS:
        for m, label in PHOTO_MODELS:
            r = recs[m]
            if r is None:
                rows.append([s if m == "untrained" else "", label, "not yet", "", "", "", ""])
                continue
            x = r["results"][s]
            e, f = x["expiry"], x["mfg"]
            sec = x["seconds_a_photo"]
            rows.append([s if m == "untrained" else "", label, f"{x['scored']}", rwn(e),
                         f"{e.get('null', 0)} / {e.get('claimed', 0)}",
                         f"{rwn(f)}; {f.get('null', 0)} / {f.get('claimed', 0)}",
                         f"{sec['mean']:.1f}, {sec['max']:.1f} ({x['server']['threads']})"])
    out = [table(["Set", "Photo arm", "Photos scored", "Expiry right / wrong / none",
                  "No expiry in view: null / claimed", "Mfg right / wrong / none; none in view: null / claimed",
                  "Seconds a photo: mean, max (threads)"], rows, left=2)]
    rows = []
    for tag in TAGS:
        cells = []
        for m, _ in PHOTO_MODELS:
            t = (recs[m] or {}).get("results", {}).get("store-val", {}).get("by_tag", {}).get(f"expiry: {tag}")
            cells.append("" if t is None else (f"null {t.get('null', 0)}, claimed {t.get('claimed', 0)}"
                                               if tag == "other-face" else rwn(t)))
        rows.append([tag, *cells])
    out += ["", "store-val's expiry by tag (right / wrong / none; `other-face` shows no expiry):", "",
            table(["Tag", *(label for _, label in PHOTO_MODELS)], rows)]
    held = recs["ft-grammar"]
    if held and held.get("grammar_diff"):
        g = held["grammar_diff"]
        moved = {s: [f"{k} {v}" for k, v in g[s]["expiry"].items() if k.split(" -> ")[0] != k.split(" -> ")[1]]
                 for s in SETS}
        moves = "; ".join(f"{s}: {g[s]['answers_changed']} answers changed"
                          + (f", the expiry {', '.join(moved[s])}" if moved[s] else "") for s in SETS)
        out += ["", f"**What the grammar changed** in the fine-tuned answers (`grammar-diff`, free → constrained): "
                    f"{moves}."]
    if held and all("confidences" in held["results"][s] for s in R4_SETS):
        out += ["", r4_block(photo_reads(held), "the photo arm's constrained answers")]
    return "\n".join(out)


def crop_block(runs_dir: Path) -> str:
    recs = {m: crop_records(m, runs_dir) for m, _ in CROP_MODELS}
    rows = []
    for s in SUITES:
        for m, label in CROP_MODELS:
            r = (recs[m] or {}).get(s)
            if r is None:
                rows.append([s if m == "untrained" else "", label, "not yet", "", "", "", "", ""])
                continue
            a = r["tally"]["all"]
            rows.append([s if m == "untrained" else "", label, num(a["n"]), num(a["exact"]), f"{a['cer']:.3f}",
                         f"{rwn(a)} ({num(a['no_truth'])})", num(a["upright"]),
                         f"{a['seconds']:.2f} ({r['config']['servers']} × {r['config']['threads']}, "
                         f"{r['config']['host']})"])
    out = [table(["Suite", "Crop arm", "Crops", "Exact text", "CER", "Right / wrong / none (no date)",
                  "Kept read right way up", "Seconds a crop, both reads (servers × threads)"], rows, left=2)]
    out += ["", "By stratum: the reading table below."]
    rows = []
    for suite in ("store-val", "store-train"):
        for group in ("all", *(f"tag:{t}" for t in TAGS), "shape:tall"):
            cells = []
            for m, _ in CROP_MODELS:
                t = None if recs[m] is None else recs[m][suite]["tally"].get(group)
                cells.append("" if t is None else f"{num(t['exact'])} of {num(t['n'])}; {rwn(t)}")
            rows.append([suite if group == "all" else "", group.split(":")[-1], *cells])
    out += ["", "The store by tag (exact text; right / wrong / none):", "",
            table(["Suite", "Group", *(label for _, label in CROP_MODELS)], rows, left=2)]
    turns = record("vlm-crop-turns", runs_dir, lambda r: "suites" in r)
    if turns:
        rows = []
        for s in SUITES:
            for m, label in CROP_MODELS:
                x = turns["suites"][m][s]
                rows.append([s if m == "untrained" else "", label, f"{num(x['kept_turned'])} of {num(x['crops'])}",
                             rwn(x["kept"]), rwn(x["upright_alone"])])
        out += ["", "**Decision 14's kept read against the right-way-up read alone** (`turns.py`: the crop's "
                    "`upright` tag, an oracle no reader has; right / wrong / none over the crops with a date):", "",
                table(["Suite", "Crop arm", "Kept read the wrong way up", "Decision 14", "Right way up alone"],
                      rows, left=2)]
    if recs["crop-ft"]:
        out += ["", r4_block(crop_reads(recs["crop-ft"]), "the fine-tuned crop arm (real-val's and store-val's crops)")]
    return "\n".join(out)


def reading_block(runs_dir: Path) -> str:
    rs = {k: v for k, v in readers(runs_dir).items() if v is not None}
    names = list(rs)
    rows = []
    for suite in SUITES:
        for k in names:
            t = tally(rs[k], suite)
            rows.append([suite if k == names[0] else "", k, num(t["exact"]), f"{t['cer']:.3f}", rwn(t)])
    out = ["Exact text, CER and right / wrong / none, no threshold (R4's columns wait for the CTC readers' R4, "
           "S12; the VLM's is under its arm above); CTC readers' seeds averaged (CRNN and PP-OCRv6 fine-tuned: "
           "3 seeds; each VLM arm: one run). real-val-rot's crops are all tall:", "",
           table(["Suite", "Reader", "Exact text", "CER", "Right / wrong / none"], rows, left=2)]
    for suite, strata in STRATA.items():
        rows = [[st, *((lambda t: f"{num(t['exact'])} ({num(t['wrong'])}, {num(t['none'])})")(
                    tally(rs[k], suite, f"stratum:{st}")) for k in names)] for st in strata]
        out += ["", f"**{suite} by stratum** (300 crops each): exact text (wrong, none)", "",
                table(["Stratum", *names], rows)]
    rows = [[st, *(num(tally(rs[k], "synth-val-v2", f"stratum:{st}")["wrong"]) for k in names)]
            for st in STRATA["synth-val-v2"]]
    rows.append(["**all 2,400**", *(f"**{num(tally(rs[k], 'synth-val-v2')['wrong'])}**" for k in names)])
    out += ["", "**Wrong reads by synth-val-v2's strata** (300 crops each), where a language model could write a "
                "plausible digit for a broken one:", "", table(["Stratum", *names], rows)]
    rows = []
    for suite in ("store-val", "store-train"):
        for group in (*(f"tag:{t}" for t in TAGS), "shape:tall"):
            cells = [tally(rs[k], suite, group) for k in names]
            if all(c is None for c in cells):
                continue
            rows.append([suite if group == "tag:clean" else "", group.split(":")[-1],
                         *("" if c is None else rwn(c) for c in cells)])
    out += ["", "The store by tag and tall crops (right / wrong / none):", "",
            table(["Suite", "Group", *names], rows, left=2)]
    return "\n".join(out)


WRONG_SUITES = ("real-val", "synth-val", "synth-val-v2")    # public: their per-crop rows are on the laptop


def wrong_block(runs_dir: Path) -> str:
    """The plan's "the VLM autocorrects" risk: the fine-tuned crop arm's wrong
    reads crop by crop against PP-OCRv6 fine-tuned's (each seed, averaged),
    on the public suites; a wrong read whose text is exact is the parser's,
    not the reader's (S7b: a day-first two-digit year read year first)."""
    vlm_recs = crop_records("crop-ft", runs_dir)
    pp = [m3.finished_run(f"ppocrv6-ft-s{s}", runs_dir) for s in m3.SEEDS]
    if not vlm_recs or None in pp:
        return "Not yet."
    rows = []
    for suite in WRONG_SUITES:
        mine = {r["key"]: r for r in runs.read_json(runs_dir / vlm_recs[suite]["run"] / "rows.json")}
        theirs = [{r["key"]: r for r in runs.read_json(d / "rows" / f"{suite}.json")} for d in pp]
        for who, a, others in (("VLM crop arm", [mine] * 3, theirs), ("PP-OCRv6", theirs, [mine] * 3)):
            wrong = [[k for k, r in x.items() if r["outcome"] == "wrong"] for x in a]
            other = [{o: sum(y[k]["outcome"] == o for k in w) for o in ("right", "wrong", "none")}
                     for w, y in zip(wrong, others)]
            exact = [sum(x[k]["exact"] for k in w) for x, w in zip(a, wrong)]
            turned = [sum(x[k]["k"] != x[k]["upright"] for k in w) for x, w in zip(a, wrong)]
            rows.append([suite if who.startswith("VLM") else "", who, num(mean(len(w) for w in wrong)),
                         num(mean(exact)), num(mean(turned)),
                         " / ".join(num(mean(o[x] for o in other)) for x in ("right", "wrong", "none"))])
    out = [table(["Suite", "Reader", "Wrong reads", "of them, its text exact (the parser's)",
                  "of them, kept the wrong way up", "The other's read of the same crops: right / wrong / none"],
                 rows, left=2)]
    mine = {r["key"]: r for r in runs.read_json(runs_dir / vlm_recs["synth-val-v2"]["run"] / "rows.json")}
    theirs = [{r["key"]: r for r in runs.read_json(d / "rows" / "synth-val-v2.json")} for d in pp]
    rows = []
    for st in STRATA["synth-val-v2"]:
        keys = [k for k, r in mine.items() if r["stratum"] == st]
        filled = mean(sum(mine[k]["outcome"] == "wrong" and t[k]["outcome"] == "none" for k in keys) for t in theirs)
        held = mean(sum(t[k]["outcome"] == "wrong" and mine[k]["outcome"] == "none" for k in keys) for t in theirs)
        rows.append([st, num(sum(mine[k]["outcome"] == "wrong" for k in keys)),
                     num(mean(sum(t[k]["outcome"] == "wrong" for k in keys) for t in theirs)), num(filled), num(held)])
    out += ["", "synth-val-v2 by stratum: a date written where the other reader gave none is the fill-in the "
                "risk names:", "",
            table(["Stratum", "VLM wrong", "PP-OCRv6 wrong (mean)", "VLM wrong where PP-OCRv6 none",
                   "PP-OCRv6 wrong where VLM none"], rows)]
    return "\n".join(out)


def cost_block(runs_dir: Path) -> str:
    lap = sorted(runs_dir.glob("*-m3-laptop-ms"))
    lap = runs.read_json(lap[-1] / "run.json")["result"] if lap else None
    rows = []
    if lap:
        for key, label in (("crnn", "CRNN `all` (seed 0)"), ("ppocrv6-off", "PP-OCRv6 off the shelf"),
                           ("ppocrv6", "PP-OCRv6 fine-tuned (seed 0)")):
            x = lap["readers"][key]
            rows.append([label, f"{x['onnx_bytes'] / 1e6:.0f} MB", f"{secs(x['cluster_ms_a_crop'] / 1000)} "
                         f"({x['cluster_threads']} threads of `cn6`)", secs(x['laptop']['4']['ms_a_crop'] / 1000),
                         "CPU, 4 threads"])
    files = {a: record(n, runs_dir, lambda r: len(r.get("compared") or {}) == 2)
             for a, n in (("ft", "vlm-ft-files"), ("crop-ft", "vlm-crop-ft-files"))}
    size = files["crop-ft"] or files["ft"]
    for model, label in (("untrained", "VLM crop arm, untrained"), ("crop-ft", "VLM crop arm, fine-tuned")):
        recs = crop_records(model, runs_dir)
        if not recs:
            continue
        own = mean(recs[s]["tally"]["all"]["seconds"] for s in SUITES)
        cfg = recs["real-val"]["config"]
        laptop = [(how, record(f"vlm-crop-speed-{model}-laptop-{key}", runs_dir, lambda r: "results" in r))
                  for key, how in (("cpu", "CPU, 4 threads"), ("metal", "Metal"))]
        laptop = [(how, r["results"]["1x4"]["read_seconds"]["median"]) for how, r in laptop if r]
        rows.append([label, (f"{sum(size['compared'][p]['sizes'][0] for p in ('model', 'mmproj')) / 1e9:.2f} GB"
                             if size else ""),
                     f"{secs(own)} ({cfg['threads']} threads a server, `{cfg['host']}`)",
                     ", ".join(secs(2 * s) for _, s in laptop) or "not measured",
                     ", ".join(how for how, _ in laptop)])
    return (table(["Reader", "On disk", "Seconds a crop, both reads, cluster", "Seconds a crop, laptop",
                   "Laptop's runtime"], rows)
            + "\n\nThe VLM's cluster seconds: each suite's mean seconds a crop (its two reads, one server's own "
              "time), averaged over the suites; the laptop's: twice the median read of 40 (20 real-val crops "
              "both ways, one server, the first reads warming up), `score_vlm.py crop-speed`. The CTC readers': "
              "S10's (`m3-ppocrv6/laptop_ms.py`), batches of 64 on the laptop.")


def block(runs_dir: Path) -> str:
    return "\n\n".join([
        "### The fine-tunes", training_block(runs_dir),
        "### The GGUF path", gguf_block(runs_dir),
        "### The photo arm", photo_block(runs_dir),
        "### The crop arm", crop_block(runs_dir),
        "### Reading: every reader on the crop suites", reading_block(runs_dir),
        "**The fine-tuned crop arm's wrong reads against PP-OCRv6 fine-tuned's**, crop by crop (PP-OCRv6's "
        "3 seeds averaged):", wrong_block(runs_dir),
        "**Size and seconds a crop** (both reads of a crop, decision 14; each machine's threads named, since "
        "thread counts reorder readers):", cost_block(runs_dir),
    ])


if __name__ == "__main__":
    m2_results.summarise(block, Path(__file__).with_name("README.md"), __doc__.split("\n")[0])
