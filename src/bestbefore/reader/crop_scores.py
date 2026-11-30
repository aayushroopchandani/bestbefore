"""S2's crop experiment, scored (docs/m3-date-reader.md, S2;
experiments/m3-crop-reading/README.md): each crop's read in each
configuration through the parser, against its truth. And the crop suites'
tallies (S7b on, `suite_row`, `suite_tally`): every reader on the same
crops, the same counts.

A configuration is a reader (rapidocr, ppocrv6), what runs (full: its own
pipeline; alone: its recogniser on the crop as cut; turned: its recogniser
read both ways, decision 14) and a padding. Pure functions over the cut
step's crop records and the read step's reads, so the job, the
experiment's summarise.py and the tests all score alike.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from .. import m3
from ..samples import Expiry
from ..scoring import OUTCOMES, score
from ..store import parse_date, TAGS
from . import crops, metrics, parse

# The parser's patterns that only a crop's whole read allows (parse._whole).
WHOLE_READ = ("MM.YY", "MON.YY", "DDMMYY", "MM.YY-MM.YY")


def fold(text: str) -> str:
    """Case folded, runs of spaces folded to one (decision 10)."""
    return " ".join((text or "").split()).upper()


def config_name(reader: str, mode: str, pad: float) -> str:
    return f"{reader}/{mode}/{pad:g}"


def truth_of(crop: dict) -> tuple[Expiry | None, bool]:
    """The crop's true date, and whether it took the parser's whole-read
    rule to get it. A store crop's is its frozen value; a real-val crop's
    is the parser's one date in its transcription, None if it gives none."""
    if crop["set"] == "store":
        return parse_date(crop["truth"]), False
    found = parse.read_dates(crop["truth_text"])
    date = parse.crop_date(found)
    longest = min(found, key=lambda f: (f.start - f.end, f.start)) if found else None
    return date, bool(longest and longest.pattern in WHOLE_READ)


def holds_date(read: dict) -> bool:
    return bool(parse.read_dates(read["text"]))


def choose_turn(reads: list[dict]) -> dict:
    """Decision 14: of a crop's two reads, the one that holds a date; if
    both or neither do, the more confident; a tie, the first."""
    def key(r: dict) -> tuple:
        return (holds_date(r), r["score"] if r["score"] is not None else -1.0)
    return max(reads, key=key)       # max keeps the first of equals


def the_read(crop: dict, reads: dict, reader: str, mode: str, pad: float) -> dict:
    """The read a configuration scores, from the crop's reads keyed by
    (reader, full or alone, pad, quarter turn); a turned one carries its
    two reads' milliseconds summed and the turn it chose."""
    if mode == "full":
        return reads[(reader, "full", pad, 0)]
    if mode == "alone":
        return reads[(reader, "alone", pad, 0)]
    both = [reads[(reader, "alone", pad, k)] for k in crops.turns(crop["shape"] == "tall")]
    chosen = choose_turn(both)
    return {**chosen, "ms": sum(r["ms"] for r in both)}


def score_rows(crop_records: list[dict], reads: Iterable[dict], readers: Sequence[str] = m3.CROP_READERS,
               modes: Sequence[str] = m3.CROP_MODES, pads: Sequence[float] = m3.PADS) -> list[dict]:
    """One row per crop and configuration: the read, the parser's dates, the
    outcome against the truth (None when the truth gives no date) and, for
    real-val, whether the text is exact. By default S2's 18 configurations;
    a reader added later (the VLM's crop arm, S7b) names its own."""
    by_crop: dict[str, dict] = {}
    for r in reads:
        by_crop.setdefault(r["key"], {})[(r["reader"], r["mode"], r["pad"], r["k"])] = r
    rows = []
    for c in crop_records:
        truth, whole = truth_of(c)
        for reader in readers:
            for mode in modes:
                for pad in pads:
                    read = the_read(c, by_crop[c["key"]], reader, mode, pad)
                    found = parse.read_dates(read["text"])
                    date = parse.crop_date(found)
                    rows.append({
                        "key": c["key"], "set": c["set"], "part": c["part"], "tag": c.get("tag"),
                        "shape": c["shape"], "label": c["label"], "photo": c["photo"],
                        "reader": reader, "mode": mode, "pad": pad, "config": config_name(reader, mode, pad),
                        "text": read["text"], "score": read["score"], "k": read["k"], "ms": read["ms"],
                        "dates": len(found), "date": str(date) if date else None,
                        "truth": str(truth) if truth else None, "truth_whole_read": whole,
                        "outcome": score(truth, date) if truth else None,
                        "exact": fold(read["text"]) == fold(c["truth_text"]) if c.get("truth_text") else None})
    return rows


def group_of(row: dict) -> list[str]:
    """The groups a row counts in: its set and part, and for store crops its
    tag, shape and label."""
    if row["set"] != "store":
        return [row["set"]]
    return ["store", f"store-{row['part']}", f"tag:{row['tag']}", f"shape:{row['shape']}",
            f"label:{row['label']}"]


def tally(rows: Iterable[dict]) -> dict[str, dict[str, dict]]:
    """config -> group -> {n, right, wrong, none, no_truth, exact, multi}:
    `none` holds reads with no date; `no_truth` crops whose truth gives no
    date (left out of right, wrong and none); `exact` real-val's exact
    texts; `multi` reads holding more than one date."""
    out: dict[str, dict[str, Counter]] = {}
    for r in rows:
        for g in group_of(r):
            c = out.setdefault(r["config"], {}).setdefault(g, Counter())
            c["n"] += 1
            if r["outcome"] is None:
                c["no_truth"] += 1
            else:
                c[r["outcome"]] += 1
            c["exact"] += bool(r["exact"])
            c["multi"] += r["dates"] > 1
    keys = ("n", *OUTCOMES, "no_truth", "exact", "multi")
    return {cfg: {g: {k: c[k] for k in keys} for g, c in groups.items()} for cfg, groups in out.items()}


def mean_ms(rows: Iterable[dict]) -> dict[str, float]:
    """Milliseconds a crop, by configuration (a turned one: both reads)."""
    total: dict[str, list[float]] = {}
    for r in rows:
        total.setdefault(r["config"], []).append(r["ms"])
    return {cfg: round(sum(v) / len(v), 1) for cfg, v in total.items()}


def group_order(groups: Iterable[str]) -> list[str]:
    """Groups in report order: sets, then tags in store.TAGS order, shapes, labels."""
    order = ["real-val", "store", "store-train", "store-val",
             *(f"tag:{t}" for t in TAGS), "shape:wide", "shape:tall", "label:expiry", "label:mfg"]
    groups = set(groups)
    return [g for g in order if g in groups] + sorted(groups - set(order))


# --- The crop suites (S7b on; S10's CTC readers the same) -----------------------------------

def suite_row(suite: str, crop, read: dict, shape: str) -> dict:
    """One crop of a suite (a shards.Crop) and the read decision 14 kept:
    exact text and character error rate (metrics: case, spaces and
    characters outside the set folded, decision 10), the parser's date
    against the crop's own parts (None when it has none: an `other` store
    date, a real-val text that gives no date), and whether the read was
    taken the right way up (its turn k against the crop's tags["upright"])."""
    truth = Expiry(*crop.parts) if crop.parts else None
    found = parse.read_dates(read["text"])
    date = parse.crop_date(found)
    return {"key": crop.key, "suite": suite, "shape": shape, "cls": crop.cls, "role": crop.role,
            "stratum": crop.tags.get("stratum"), "tag": crop.tags.get("tag"), "upright": crop.tags.get("upright", 0),
            "k": read["k"], "text": read["text"], "truth_text": crop.text, "score": read["score"],
            "seconds": read["seconds"], "exact": metrics.exact(read["text"], crop.text),
            "cer": metrics.cer(read["text"], crop.text), "dates": len(found), "date": str(date) if date else None,
            "truth": str(truth) if truth else None, "outcome": score(truth, date) if truth else None}


def suite_groups(row: dict) -> list[str]:
    """The groups a suite row counts in: all, its stratum (synth-val,
    synth-val-v2), its tag (store), wide or tall."""
    out = ["all", f"shape:{row['shape']}"]
    if row["stratum"]:
        out.append(f"stratum:{row['stratum']}")
    if row["tag"]:
        out.append(f"tag:{row['tag']}")
    return out


def suite_tally(rows: Iterable[dict]) -> dict[str, dict]:
    """group -> {n, exact, cer (mean), right, wrong, none, no_truth,
    upright (reads taken the right way up), seconds (a crop, both reads)}."""
    acc: dict[str, dict] = {}
    for r in rows:
        for g in suite_groups(r):
            a = acc.setdefault(g, {"n": 0, "exact": 0, "cer": [], **{o: 0 for o in OUTCOMES}, "no_truth": 0,
                                   "upright": 0, "seconds": []})
            a["n"] += 1
            a["exact"] += bool(r["exact"])
            a["cer"].append(r["cer"])
            if r["outcome"] is None:
                a["no_truth"] += 1
            else:
                a[r["outcome"]] += 1
            a["upright"] += r["k"] == r["upright"]
            a["seconds"].append(r["seconds"])
    out = {}
    for g in sorted(acc, key=lambda g: (g != "all", g)):
        a = acc[g]
        out[g] = {**a, "cer": round(float(np.mean(a["cer"])), 4), "seconds": round(float(np.mean(a["seconds"])), 3)}
    return out


def merge_tallies(tallies: Sequence[dict[str, dict]]) -> dict[str, dict]:
    """Tallies of a suite's parts as one: counts summed, the CER and the
    seconds averaged with each part's crops as weights."""
    acc: dict[str, dict] = {}
    for t in tallies:
        for g, a in t.items():
            m = acc.setdefault(g, {k: 0 for k in a})
            for k, v in a.items():
                m[k] += v * a["n"] if k in ("cer", "seconds") else v
    out = {}
    for g in sorted(acc, key=lambda g: (g != "all", g)):
        m = acc[g]
        out[g] = {**m, "cer": round(m["cer"] / m["n"], 4), "seconds": round(m["seconds"] / m["n"], 3)}
    return out
