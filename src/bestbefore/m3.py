"""M3's settings and decision rules (docs/m3-date-reader.md, "Decision
rules"). Each rule is written here before the run it judges: S2's crop
experiment, R1; S6's route for PP-OCRv6; S9's band, guard and R2 to R6,
with what passing means for the chain's GPU smokes, all committed before
any M3 run trains.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from . import runs
from .reader import parse
from .runs import RUNS_DIR

# M3's decisions, one file, each key written by the step that decides it
# (R1 by S2's scoring; the chain's later). Pulled with the run records.
DECISIONS_PATH = RUNS_DIR / "m3-decisions.json"

# reader/parse.py's SHA-256, frozen before S2's job ran (2026-11-13). A
# change to the parser is a new version: a new hash, recorded and re-scored.
PARSE_SHA256: str | None = "026755390a0392eca42dbf01391b9628f0ac27b434743b655fc3b576244613ea"


def parse_sha256() -> str:
    with open(parse.__file__, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_parser() -> str:
    """The parser's hash, once it is shown to be the frozen one."""
    digest = parse_sha256()
    if PARSE_SHA256 is None:
        raise RuntimeError("reader/parse.py isn't frozen yet: PARSE_SHA256 is unset in m3.py")
    if digest != PARSE_SHA256:
        raise RuntimeError(f"reader/parse.py has changed since it was frozen ({digest[:12]} is not "
                           f"{PARSE_SHA256[:12]}): a new parser is a new version, recorded first")
    return digest


# --- S2, the crop experiment ------------------------------------------------------

PADS = (0.0, 0.15, 0.4)            # padding, as a share of the box's short side
CROP_READERS = ("rapidocr", "ppocrv6")
# What runs on a crop: the reader's full pipeline; its recogniser on the
# crop as cut; its recogniser read both ways (decision 14).
CROP_MODES = ("full", "alone", "turned")


def crop_recipe(rows: Iterable[dict]) -> dict:
    """R1. `rows`: one per crop and configuration, each with `reader`,
    `mode`, `pad`, `shape` (wide or tall) and `outcome` (right, wrong,
    none, or None where the truth gives no date).

    pad: the most right reads, summed over both untrained readers alone
    with turning on, over every crop given (real-val and every store crop
    with a value; none of them test); a tie goes to the smaller pad.
    turn: kept if, at that pad, on tall crops (both readers summed), turning
    adds right reads and adds no wrong read."""
    rows = [r for r in rows if r["reader"] in CROP_READERS]

    def count(mode: str, pad: float, outcome: str, tall_only: bool = False) -> int:
        return sum(r["mode"] == mode and r["pad"] == pad and r["outcome"] == outcome
                   and (not tall_only or r["shape"] == "tall") for r in rows)

    right = {pad: count("turned", pad, "right") for pad in PADS}
    pad = max(PADS, key=lambda p: (right[p], -p))
    tall = {mode: {o: count(mode, pad, o, tall_only=True) for o in ("right", "wrong", "none")}
            for mode in ("alone", "turned")}
    turn = tall["turned"]["right"] > tall["alone"]["right"] and tall["turned"]["wrong"] <= tall["alone"]["wrong"]
    return {"pad": pad, "turn": turn, "right_alone_turned_by_pad": {str(p): right[p] for p in PADS},
            "tall_at_pad": tall}


# The owner's departures from R1, each tied to the run it was made on
# (docs/m3-date-reader.md, S2). m3-decisions.json keeps R1's own result.
# On run 20261113-185541, R1 dropped turning: on the 41 tall crops (82
# reads, both readers, pad 0) it took 0 / 0 / 82 to 71 / 2 / 9. Both wrong
# reads are one misread, PP-OCRv6 reading 'FEB 2025' as 'FE8 2025' in the
# right orientation; turning chose the right way up on every tall crop.
# Without it M3 reads none of them. Kept by the owner on 2026-11-13: a
# misread is for R4's threshold, not the orientation step.
CROP_DEPARTURES = {"20261113-185541-m3-crop-experiment": {
    "turn": True, "date": "2026-11-13",
    "why": "R1's two added wrong reads are one misread (FEB as FE8) in the right orientation; "
           "without turning no sideways crop is read"}}


def crop_recipe_used(decisions: dict) -> dict:
    """The crop recipe every M3 crop uses (S3's piles, baseline C): R1's
    result in m3-decisions.json, with the owner's recorded departures for
    that run applied. A departure made on another run doesn't carry over:
    if R1 is run again (a new parser, say), its result stands until the
    owner decides again."""
    recipe = decisions.get("crop_recipe")
    if recipe is None:
        raise RuntimeError("no crop recipe yet: S2's crop experiment writes it into m3-decisions.json")
    departure = CROP_DEPARTURES.get(recipe["run"], {})
    return {"pad": recipe["pad"], "turn": departure.get("turn", recipe["turn"]),
            "run": recipe["run"], "departures": sorted(k for k in departure if k in ("pad", "turn"))}


# --- S3, the crop shards ------------------------------------------------------------

# The loader's jitter (docs/m3-date-reader.md, "Augmentation"): each box
# edge moved by up to this share of the box's short side (its print height)
# round the recipe's padding. Crops are cut once with crops.MARGIN of the
# box's short side, so make_crops.py refuses to cut if the recipe's padding
# plus this won't fit.
EDGE_JITTER = 0.10


# --- S5, the training stream ----------------------------------------------------------

SEEDS = (0, 1, 2)
# Each sample picks a pile by weight, normalised over its arm's piles, then
# a record; the store pile picks a pack design first (docs/m3-date-reader.md, "The mix").
PILE_WEIGHT = {"expdate-real": 10.0, "expdate-synth": 20.0, "gen": 69.5, "store": 0.5}
ARMS = {"exp": ("expdate-real", "expdate-synth"),
        "exp+gen": ("expdate-real", "expdate-synth", "gen"),
        "all": ("expdate-real", "expdate-synth", "gen", "store")}
BUDGET = {"crnn": 10_000_000, "ppocrv6": 2_000_000, "vlm-crop": 100_000}     # crops seen per run
EVALS = 20                     # checkpoints scored per run (every 5%), decision 17
VLM_EVALS = 5                  # the VLM's crop arm: every 20% (decisions 17, 23)
VLM_ARMS = ("photo", "crop")   # decision 23; one adapter each (decision 24)
CHECKPOINT_SUITES = ("real-val", "synth-val-v2")        # decision 17: pooled exact text
# S5: training crops (piles.VISIBILITY_FILTERED) whose visibility
# (reader/data.py) is under this are never drawn. Set by eye with the owner
# on 2026-11-16, before any training, on the sheets of job 73966 (commit
# a15ee90): gen-bands, expdate-synth-bands and expdate-real-bands, then
# scripts/visibility.py check --cut 3.0 (gen-dropped-3, gen-kept-above-3), all
# in $GENERATED_DIR/m3/crops/sheets/visibility/. Under 3, nearly every crop
# is empty (noise, flat, black); above it, nearly every one is readable.
# It drops gen 1,168 of 676,218 (0.17%), expdate-synth 28 of 16,652 (0.17%),
# expdate-real none. None would refuse to train.
VISIBLE_MIN: float | None = 3.0


# --- S6, PP-OCRv6's fine-tuning route --------------------------------------------------

# The fine-tune (docs/m3-date-reader.md, "PP-OCRv6 small"): from the
# pretrained weights, the whole network, lr a tenth of its config's 5e-4,
# cosine with 3% warmup, batch 128, 2 million crops, the `all` mix.
PPOCR_RECIPE = {"budget": BUDGET["ppocrv6"], "batch": 128, "lr": 5e-5, "warmup": 0.03}
ROUTE_STEPS = 200              # the third condition: this many steps of M3's loop...
PROBE_CROPS = 2_000            # ...lower the CTC loss on this many crops of the mix
ROUTE_PARITY = 0.995           # the second: transformers reads real-val as the ONNX file does


def ppocr_route(loads: bool, parity: float, probe_before: float | None, probe_after: float | None) -> dict:
    """S6, decided by a check, not a preference. PyTorch if all three hold:
    PP-OCRv6's recogniser loads in transformers as a module whose CTC
    logits take gradients (`loads`); it reads real-val as the official
    ONNX file does on at least ROUTE_PARITY of the reads; ROUTE_STEPS
    steps of M3's training loop lower its CTC loss on PROBE_CROPS crops.
    Otherwise Paddle (~/venvs/paddle-gpu, PaddleOCR's own trainer)."""
    trains = probe_before is not None and probe_after is not None and probe_after < probe_before
    conditions = {"loads_with_gradients": bool(loads), "reads_as_onnx": parity >= ROUTE_PARITY,
                  "loop_lowers_loss": trains}
    return {"route": "pytorch" if all(conditions.values()) else "paddle", "conditions": conditions,
            "parity": parity, "parity_min": ROUTE_PARITY, "probe_loss": {"before": probe_before, "after": probe_after}}


# --- S9, the chain's rules (docs/m3-date-reader.md, "Decision rules") --------------------------
#
# Fixed and committed before any M3 run trains, so no result can tune them.
# A scored CTC run, as the rules read it: {"store_val_right": store-val's
# right reads (a count, of 62 crops with a date), "real_val_exact": real-val's
# exact texts as a share}, from its suites.json (crop_summary).

NOISE_STORE_MIN = 3            # store-val: one crop of 62 is 1.6 points
WRONG_CAP = 0.02               # wrong among kept reads: B's rate on v1, 2 of 87
GUARD = 0.01                   # the guard: exact text on real-val at most 1 point under its reference's
STORE_SET, GUARD_SET = "store-val", "real-val"
R2_ORDER = ("all", "exp+gen", "exp")     # within the band: `all` (it has seen store print), then `exp+gen`
PHONE_READERS = ("crnn", "ppocrv6")      # R3's only candidates: never the VLM (decision 26)
# Every crop suite a CTC run is scored on (scripts/score_reader.py, "The crop suites").
SCORE_SUITES = ("real-val", "real-val-rot", "real-val-rot180", "synth-val", "synth-val-v2", "store-val",
                "store-train")
SUITES_FILE = "suites.json"    # a CTC run's crop suites, beside its run.json
# S10 writes the laptop's milliseconds a crop here, by reader ({"crnn": ms, "ppocrv6": ms}):
# R3's tie-break. The cluster never has it, so there R3 waits.
LAPTOP_MS_PATH = RUNS_DIR / "m3-laptop-ms.json"


def at_least(value: float, floor: float) -> bool:
    return value >= floor - 1e-9       # float noise must not break a tie (M2's)


def seeds_mean(rows: Sequence[dict]) -> dict:
    """A reader configuration's runs as one: the mean of each measure."""
    return {k: sum(r[k] for r in rows) / len(rows) for k in ("store_val_right", "real_val_exact")}


def store_band(crnn_all: Sequence[dict]) -> int:
    """The band on store-val: the spread (highest minus lowest) of right
    reads over CRNN `all`'s 3 seeds, at least NOISE_STORE_MIN. Fixed once
    those are scored, before R2 reads anything else (decisions keeps it)."""
    if len(crnn_all) != len(SEEDS):
        raise ValueError(f"the band takes CRNN `all`'s {len(SEEDS)} seeds, not {len(crnn_all)}")
    values = [r["store_val_right"] for r in crnn_all]
    return max(max(values) - min(values), NOISE_STORE_MIN)


def guard(run: dict, ref: dict) -> bool:
    """No forgetting ExpDate: exact text on real-val at most 1 point (GUARD)
    under ref's. `run` may be a configuration's mean (seeds_mean)."""
    return at_least(run["real_val_exact"], ref["real_val_exact"] - GUARD)


def decide_crnn(arms: Mapping[str, Sequence[dict]], band: int) -> str:
    """R2. Eligible: the guard against `exp`'s mean (each arm's mean). The
    highest mean right reads on store-val; within the band (its edge
    counts), `all` (it has seen store print), then `exp+gen`. `exp` always
    passes its own guard, so R2 always names an arm."""
    means = {a: seeds_mean(arms[a]) for a in R2_ORDER}
    ok = [a for a in R2_ORDER if guard(means[a], means["exp"])]
    best = max(means[a]["store_val_right"] for a in ok)
    return next(a for a in ok if at_least(means[a]["store_val_right"], best - band))


def decide_reader(readers: Mapping[str, Sequence[dict]], band: int, ms: Mapping[str, float],
                  ref: dict) -> str | None:
    """R3, the reader for the phone. Eligible: CRNN (R2's arm's seeds) and
    PP-OCRv6 (the fine-tune's seeds) when they pass the guard against
    `ref` (CRNN `exp`'s mean, R2's reference), never the VLM (decision 26:
    any other key of `readers` is left out). The highest mean right reads
    on store-val; within the band, the fewer milliseconds a crop on the
    laptop's CPU (`ms`, S10's). None if neither passes the guard."""
    means = {r: seeds_mean(readers[r]) for r in PHONE_READERS if r in readers}
    ok = [r for r in means if guard(means[r], ref)]
    if not ok:
        return None
    best = max(means[r]["store_val_right"] for r in ok)
    return next(r for r in sorted(ok, key=lambda r: ms[r])
                if at_least(means[r]["store_val_right"], best - band))


def _kept_wrong(rows: Sequence[dict], t: float) -> int:
    return sum(r["outcome"] == "wrong" and (r["score"] or 0.0) >= t for r in rows)


def threshold(reads: Mapping[str, Sequence[dict]], cap: float = WRONG_CAP) -> float:
    """R4, per reader configuration (each CTC run, the VLM's crop arm, its
    photo arm's constrained answers). `reads`: each set's reads (real-val,
    store-val), each {"score": its confidence, "outcome": right, wrong,
    none, or None where the truth gives no date}. The lowest confidence at
    which, on each set on its own, wrong reads among those kept (score at
    least the threshold) are at most max(1, cap x the set's dates). When
    even the most confident reads hold too many, a threshold just above
    them, which keeps nothing."""
    scores = sorted({r["score"] or 0.0 for rows in reads.values() for r in rows})
    above = math.nextafter(max(scores, default=0.0), math.inf)
    for t in [0.0, *(s for s in scores if s > 0.0), above]:
        if all(_kept_wrong(rows, t) <= max(1.0, cap * sum(r["outcome"] is not None for r in rows))
               for rows in reads.values()):
            return t
    return above


def adopt_strip(before: Sequence[dict], after: Sequence[dict]) -> bool:
    """R5, end to end on store-val photos, the pipeline without the strip
    and with it (each row a photo's outcome: right, wrong or none). The
    strip only acts where the answer would be none, so it can only add
    right or wrong reads: it stays if it adds more right than wrong, and at
    most one wrong."""
    def count(rows: Sequence[dict], outcome: str) -> int:
        return sum(r["outcome"] == outcome for r in rows)
    right = count(after, "right") - count(before, "right")
    wrong = count(after, "wrong") - count(before, "wrong")
    return right > wrong and wrong <= 1


def detector_threshold(rows: Mapping[float, Sequence[dict]], b_wrong: int,
                       cap: float = WRONG_CAP) -> float | None:
    """R6, end to end on store-val and real-val photos (each row a photo:
    its "set" and "outcome"), by detector threshold: the threshold with the
    most right reads on store-val (the owner's reading, 2026-12-11: the
    store judges, real-val only caps wrong reads) whose wrong reads are at
    most B's on store-val (`b_wrong`: M0's reads on v1-val, S12's on
    v3-val) and at most cap x photos on real-val. A tie in right reads goes
    to fewer wrong reads on store-val, then on real-val, then to the higher
    threshold (fewer boxes to read): the owner's tie rule of 2026-12-14,
    after S12's sweep showed higher thresholds dropping the boxes that mark
    a manufacture date, which the rules then took for the expiry. None if
    no threshold keeps within both. Run again with M2b's detector before
    the final test."""
    ok = []
    for t, photos in rows.items():
        def count(name: str, outcome: str) -> int:
            return sum(p["set"] == name and p["outcome"] == outcome for p in photos)
        real = sum(p["set"] == GUARD_SET for p in photos)
        if count(STORE_SET, "wrong") <= b_wrong and count(GUARD_SET, "wrong") <= cap * real:
            ok.append((count(STORE_SET, "right"), -count(STORE_SET, "wrong"), -count(GUARD_SET, "wrong"), t))
    return max(ok)[-1] if ok else None


# --- The chain's GPU smokes: what passing means (S9) ----------------------------------------------

SMOKE_BUDGET = BUDGET["crnn"] // 100    # the CRNN's GPU smoke: 1% of the budget, `all` (the plan's chain)


def ctc_smoke(record: dict) -> str | None:
    """None if a CTC reader's GPU smoke passed, else why not. It must train
    to its end (a step whose loss or gradients aren't finite stops a run,
    S5), export a file that reads real-val as PyTorch did (decision 16),
    and its loss must fall: the last log window's mean under the first's.
    The smoke is 1% of a run, its schedule squeezed into 390 steps, still
    inside CTC's plateau (S5's CPU smoke: about 3 from step 100 to 600), so
    S5's "under half" would fail a smoke that trains; falling at all shows
    the GPU trains it."""
    if (record.get("failed") or {}).get("non_finite"):
        return "a non-finite step stopped the run"
    if "result" not in record or record.get("status") == "failed":
        return "it didn't finish"
    if not (record.get("export") or {}).get("passed"):
        return f"its export doesn't read as PyTorch did (parity {(record.get('export') or {}).get('parity')})"
    history = record["result"].get("history") or []
    if len(history) < 2 or not history[-1]["loss"] < history[0]["loss"]:
        return "its loss didn't fall: " + " -> ".join(f"{h['loss']:.3f}" for h in history[:1] + history[-1:])
    return None


def ctc_reads(record: dict) -> str | None:
    """None if a CTC run reads: one of its evaluations read at least one crop
    of the checkpoint suites exactly (its best pooled exact above 0), else
    why not. A run can finish without it: S9's CPU rehearsal's smoke
    trained, exported and passed ctc_smoke writing only blanks (CTC's
    plateau), its parity comparing empty reads. So the CRNN's other runs
    wait until seed 0 reads (the owner's, after the rehearsal)."""
    best = (record.get("result") or {}).get("best")
    if not best:
        return "its record holds no evaluation"
    if not best.get("pooled", 0) > 0:
        return (f"no evaluation read a crop exactly "
                f"(best pooled exact {best.get('pooled', 0):.3f}, step {best.get('step')})")
    return None


def vlm_smoke(record: dict) -> str | None:
    """None if a VLM arm's GPU smoke passed, else why not: its record says
    it ended with nothing failed (a non-finite loss stops it), and the loss
    on its probe, examples held apart from its steps, fell (S7's and S7b's
    CPU smokes' test)."""
    if (record.get("failed") or {}).get("non_finite"):
        return "a non-finite loss stopped the run"
    if "ended" not in record or record.get("status") == "failed":
        return "it didn't finish"
    probe = record.get("probe") or {}
    if probe.get("before") is None or probe.get("after") is None or not probe["after"] < probe["before"]:
        return f"its probe loss didn't fall: {probe.get('before')} -> {probe.get('after')}"
    return None


# --- M3's runs and their decisions ------------------------------------------------------------------

def run_dirs(name: str, root: Path | None = None) -> list[Path]:
    """Every attempt at run m3-<name>, oldest first (a name's own, not a
    longer one's: crnn-all-s1 isn't crnn-all-s11)."""
    root = root or runs.RUNS_DIR
    return sorted(d for d in root.glob(f"*-m3-{name}") if d.name[16:] == f"m3-{name}")


def finished(record: dict | None) -> bool:
    """A run that ended well: a CTC run trained and exported a file that
    passed its parity; a VLM run's record says ended; a record (PP-OCRv6
    off the shelf) says finished. Never one the chain marked failed."""
    if not record or record.get("status") == "failed" or record.get("failed"):
        return False
    if record.get("status") == "finished":
        return True
    if "result" in record:
        return bool((record.get("export") or {}).get("passed"))
    return "ended" in record


def finished_run(name: str, root: Path | None = None) -> Path | None:
    """The newest attempt at run m3-<name> that finished, if any."""
    for d in reversed(run_dirs(name, root)):
        if finished(runs.read_json(d / "run.json")):
            return d
    return None


def crop_summary(suites: dict) -> dict:
    """What the rules read of a CTC run's crop suites (scripts/score_reader.py):
    store-val's right reads and real-val's exact texts as a share."""
    store, real = (suites["suites"][s]["tally"]["all"] for s in (STORE_SET, GUARD_SET))
    return {"store_val_right": store["right"], "real_val_exact": real["exact"] / real["n"]}


def scored(name: str, root: Path | None = None) -> dict | None:
    """A finished run's crop_summary, once its suites are scored."""
    run_dir = finished_run(name, root)
    suites = runs.read_json(run_dir / SUITES_FILE) if run_dir else None
    if suites is None or not all(s in suites.get("suites", {}) for s in (STORE_SET, GUARD_SET)):
        return None
    return {**crop_summary(suites), "run": run_dir.name}


def decisions() -> dict:
    """m3-decisions.json as it should now be: what earlier steps wrote (R1's
    crop recipe, S6's route) kept, and every decision whose inputs are
    complete: the band (CRNN `all`'s three seeds scored; fixed once
    written), R2 (all nine CRNN runs scored), R3 (R2's arm and the three
    PP-OCRv6 fine-tunes scored, and the laptop's milliseconds a crop, S10's,
    in LAPTOP_MS_PATH); R4 for every reader configuration whose crop suites
    or photo answers are scored (S12); R5 and R6 for each of DETECTORS, once
    R3's reader has run end to end on both sets at its R4 and B's store-val
    count is in B_STORE_VAL_PATH (S12). Each is worked out again from the
    records every time, the band excepted."""
    out = _chain_decisions(dict(runs.read_json(DECISIONS_PATH) or {}))
    if found := r4():
        out["R4"] = found
    b = runs.read_json(B_STORE_VAL_PATH)
    if "R3" not in out or out["R3"]["reader"] is None or b is None:
        return out
    reader = r3_run(out)
    if reader not in out.get("R4", {}):
        return out
    for name in ("R5", "R6"):
        out[name] = {}
    for detector in DETECTORS:
        records = pipeline_records(detector, reader, out["R4"])
        if records is None:
            continue
        points = operating_points(records, b["wrong"])
        out["R5"][detector] = {"reader": reader, **points["R5"]}
        out["R6"][detector] = {"reader": reader, "b_wrong": b["wrong"], **points["R6"],
                               "runs": {s: r["run"] for s, r in records.items()}}
    return out


def _chain_decisions(out: dict) -> dict:
    """The chain's decisions (S9): the band, R2 and R3, as their inputs complete."""
    crnn = {arm: [scored(f"crnn-{arm}-s{s}") for s in SEEDS] for arm in R2_ORDER}
    if "band" not in out and None not in crnn["all"]:
        out["band"] = {"band": store_band(crnn["all"]), "store_val_right": [r["store_val_right"] for r in crnn["all"]],
                       "runs": [r["run"] for r in crnn["all"]], "floor": NOISE_STORE_MIN}
    if "band" not in out or any(None in rows for rows in crnn.values()):
        return out
    band = out["band"]["band"]
    ref = seeds_mean(crnn["exp"])
    out["R2"] = {"arm": decide_crnn(crnn, band), "band": band,
                 "means": {a: seeds_mean(crnn[a]) for a in R2_ORDER},
                 "guard": {a: guard(seeds_mean(crnn[a]), ref) for a in R2_ORDER},
                 "runs": {a: [r["run"] for r in crnn[a]] for a in R2_ORDER}}
    ppocr = [scored(f"ppocrv6-ft-s{s}") for s in SEEDS]
    ms = runs.read_json(LAPTOP_MS_PATH) or {}
    if None in ppocr or not all(r in ms for r in PHONE_READERS):
        return out
    readers = {"crnn": crnn[out["R2"]["arm"]], "ppocrv6": ppocr}
    out["R3"] = {"reader": decide_reader(readers, band, ms, ref), "band": band, "crnn_arm": out["R2"]["arm"],
                 "means": {r: seeds_mean(rows) for r, rows in readers.items()},
                 "guard": {r: guard(seeds_mean(rows), ref) for r, rows in readers.items()},
                 "laptop_ms": {r: ms[r] for r in PHONE_READERS}, "ref": ref}
    return out


# --- S12, the operating points (docs/m3-date-reader.md, "Operating points") -------------------------
#
# R4 reads each reader configuration's reads on real-val's and store-val's
# crop suites (a CTC run's suites.json, the VLM crop arm's records: every
# date box drawn by hand, its text known), or the photo arm's constrained
# answers on those sets' photos: no detector, so R4 is one threshold a
# configuration whatever detector feeds it. R5 and R6 read the pipeline's
# records (scripts/score_pipeline.py: counts by threshold, before and after
# the strip), R3's reader at its R4, one detector at a time.

R4_SETS = (GUARD_SET, STORE_SET)          # each set on its own (m3.threshold)
# The detectors S12's e2e job runs every reader on, the owner's choice of
# 2026-12-14 (M2b's detector was chosen before S12 began): decision 21's
# stand-in, M2's gen-rot-1280 seed 0, as the slice says; and M2b's detector
# (M2b's R3, n1280-ft-s0), R6 "run again" with it for the final test.
STAND_IN = "m2-gen-rot-1280-s0"
M2B_DETECTOR = "m2b-n1280-ft-s0"
DETECTORS = (STAND_IN, M2B_DETECTOR)
# R5 and R6 are chosen for R3's reader: its seed 0, the owner's choice of
# 2026-12-14 (as M2b's detector is its arm's seed 0: the file that would
# ship). The other seeds' rows are shown beside it and decide nothing.
R3_SEED = 0
# Every CTC run end to end: the CRNN's nine, PP-OCRv6's three fine-tunes, and
# PP-OCRv6 off the shelf (baseline C's reader: its official ONNX file).
CTC_CONFIGS = (*(f"crnn-{arm}-s{s}" for arm in R2_ORDER[::-1] for s in SEEDS),
               *(f"ppocrv6-ft-s{s}" for s in SEEDS), "ppocrv6-off")
# The VLM's arms as R4 names them, each with its model's name in its records
# (scripts/score_vlm.py crops: vlm-crops-<model>-<suite>; val: vlm-val-<model>).
VLM_CROP = {"vlm-crop-untrained": "untrained", "vlm-crop-ft": "crop-ft"}
VLM_PHOTO = {"vlm-photo-untrained": "untrained-grammar", "vlm-photo-ft": "ft-grammar"}
# The photo arm's answers as R4's reads (S11): a date claimed where none is in
# view is a wrong read; no date claimed there is no read.
PHOTO_OUTCOME = {"claimed": "wrong", "null": None}
# B's wrong reads on store-val (R6's cap): M0's on v1-val and S12's on
# v3-val, laptop-only as R3's milliseconds are (experiments/m3-pipeline/b_store_val.py).
B_STORE_VAL_PATH = RUNS_DIR / "m3-b-store-val.json"
STRIP_VARIANTS = ("no_strip", "strip")    # a pipeline record's answers before and after the strip


def _newest(name: str, done, root: Path | None = None) -> tuple[Path, dict] | None:
    """The newest record of run m3-<name> that `done` accepts, and its folder."""
    for d in reversed(run_dirs(name, root)):
        rec = runs.read_json(d / "run.json")
        if rec and done(rec):
            return d, rec
    return None


def ctc_suite_reads(name: str, root: Path | None = None) -> dict | None:
    """A CTC run's R4 input: each R4 set's crop reads, {"score", "outcome"},
    from its suites.json (scripts/score_reader.py)."""
    run_dir = finished_run(name, root)
    suites = runs.read_json(run_dir / SUITES_FILE) if run_dir else None
    if suites is None or not all("confidences" in suites.get("suites", {}).get(s, {}) for s in R4_SETS):
        return None
    return {"reads": {s: [{"score": c, "outcome": o} for c, o, _ in suites["suites"][s]["confidences"]]
                      for s in R4_SETS}, "runs": [run_dir.name]}


def crop_arm_reads(model: str, root: Path | None = None) -> dict | None:
    """The VLM crop arm's R4 input: its reads of each R4 set's crops through
    llama.cpp (score_vlm.py crops, one record a suite)."""
    found = {s: _newest(f"vlm-crops-{model}-{s}", lambda r: "ended" in r and "confidences" in r, root)
             for s in R4_SETS}
    if None in found.values():
        return None
    return {"reads": {s: [{"score": c, "outcome": o} for c, o, _ in rec["confidences"]]
                      for s, (_, rec) in found.items()}, "runs": [d.name for d, _ in found.values()]}


def photo_arm_reads(model: str, root: Path | None = None) -> dict | None:
    """The VLM photo arm's R4 input: its expiry answers on each R4 set's
    photos (score_vlm.py val), confidence and outcome (PHOTO_OUTCOME). From
    the pass's own record, or, for a pass recorded before records kept
    confidences (S7b's), from score_vlm.py confidences' record of it."""
    def has(rec: dict) -> bool:
        return all("confidences" in ((rec.get("results") or {}).get(s) or {}) for s in R4_SETS)
    found = _newest(f"vlm-val-{model}", has, root) or _newest(f"vlm-val-{model}-confidences", has, root)
    if found is None:
        return None
    d, rec = found
    return {"reads": {s: [{"score": c or 0.0, "outcome": PHOTO_OUTCOME.get(o, o)}
                          for c, o in rec["results"][s]["confidences"]] for s in R4_SETS}, "runs": [d.name]}


def r4_inputs(root: Path | None = None) -> dict[str, dict | None]:
    """Every reader configuration's R4 input, None where it isn't scored."""
    return {**{c: ctc_suite_reads(c, root) for c in CTC_CONFIGS},
            **{c: crop_arm_reads(m, root) for c, m in VLM_CROP.items()},
            **{c: photo_arm_reads(m, root) for c, m in VLM_PHOTO.items()}}


def r4(root: Path | None = None) -> dict[str, dict]:
    """R4 for every reader configuration that is scored: its threshold
    (m3.threshold, each R4 set on its own), the records it read, and each
    set's dates (the reads with a date to score)."""
    out = {}
    for config, found in r4_inputs(root).items():
        if found is None:
            continue
        out[config] = {"threshold": threshold(found["reads"]), "runs": found["runs"],
                       "dates": {s: sum(r["outcome"] is not None for r in rows) for s, rows in found["reads"].items()}}
    return out


def r3_run(decided: dict) -> str:
    """The run R5 and R6 are chosen for: R3's reader, seed R3_SEED."""
    reader = decided["R3"]["reader"]
    return f"ppocrv6-ft-s{R3_SEED}" if reader == "ppocrv6" else f"crnn-{decided['R2']['arm']}-s{R3_SEED}"


def pipeline_name(detector: str, reader: str, set_name: str) -> str:
    """A pipeline run's name (after m3-): the detector, the reader configuration, the set."""
    return f"pipeline-{detector}-{reader}-{set_name}"


def pipeline_records(detector: str, reader: str, thresholds: dict, root: Path | None = None) -> dict | None:
    """R3's reader end to end on each R4 set with one detector: the newest
    finished record of each over the whole set (not a smoke's --limit),
    read at its R4 (min_score equal to `thresholds`' R4 for it) with the
    strip read; None until both exist."""
    t = (thresholds.get(reader) or {}).get("threshold")
    if t is None:
        return None
    out = {}
    for s in R4_SETS:
        found = _newest(pipeline_name(detector, reader, s),
                        lambda r: ("results" in r and r["config"].get("min_score") == t and r["config"].get("strip")
                                   and r["config"].get("limit") is None),
                        root)
        if found is None:
            return None
        out[s] = {**found[1], "run": found[0].name}
    return out


def photo_outcomes(summary: dict, set_name: str) -> list[dict]:
    """A pipeline summary (reader/pipeline.summarise) as R5 and R6 read it,
    one row a photo: a printed or derived expiry right, wrong or none; on a
    photo with no expiry in frame a claimed date is a wrong read, else no
    outcome (None: counted among the set's photos, never right or wrong)."""
    rows = []
    for tally in (summary["printed"]["all"], summary["derived"]):
        for o in ("right", "wrong", "none"):
            rows += [{"set": set_name, "outcome": o}] * tally[o]
    none = summary["no_expiry"]
    rows += [{"set": set_name, "outcome": "wrong"}] * none["claimed"]
    rows += [{"set": set_name, "outcome": None}] * (none["n"] - none["claimed"])
    return rows


def _counts(rows: Sequence[dict]) -> dict:
    return {o: sum(r["outcome"] == o for r in rows) for o in ("right", "wrong", "none")}


def operating_points(records: Mapping[str, dict], b_wrong: int, cap: float = WRONG_CAP) -> dict:
    """R5 and R6 for one detector from R3's reader's pipeline records on
    real-val and store-val. The plan leaves their order open (each needs the
    other's answer), so: R6 on the pipeline without the strip (the base);
    R5 at that threshold on store-val (the strip is an add-on, judged on the
    base, as M2b judged its add-ons); R6 again on the pipeline R5 keeps.
    Thresholds are those both records swept."""
    common = sorted(set.intersection(*(set(r["results"]["strip"]) for r in records.values())), key=float)
    rows = {v: {float(t): [x for s, r in records.items() for x in photo_outcomes(r["results"][v][t], s)]
                for t in common} for v in STRIP_VARIANTS}
    base = detector_threshold(rows["no_strip"], b_wrong, cap)
    if base is None:
        return {"R5": {"strip": None, "why": "no threshold keeps within both caps without the strip"},
                "R6": {"threshold": None, "base": None, "strip": None}}

    def store(v: str) -> list[dict]:
        return [r for r in rows[v][base] if r["set"] == STORE_SET]
    keep = adopt_strip(store("no_strip"), store("strip"))
    before, after = _counts(store("no_strip")), _counts(store("strip"))
    final = detector_threshold(rows["strip" if keep else "no_strip"], b_wrong, cap)
    return {"R5": {"strip": keep, "at": base, "before": before, "after": after,
                   "added": {o: after[o] - before[o] for o in ("right", "wrong")}},
            "R6": {"threshold": final, "base": base, "strip": keep, "swept": [float(t) for t in common]}}
