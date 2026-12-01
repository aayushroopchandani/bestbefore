"""M3 S8: the role measure and the rules' upper bound, on the store's
training photos (docs/m3-date-reader.md, "What the store photos hold",
decisions 11 to 13; this folder's README).

    python experiments/m3-pipeline/measure_roles.py

Reads the numbered store export ($STORE_TRAIN_DIR: its upright copies,
label files, manifest.json and S4's text.json) through piles.store_layouts.
Every number comes from v1-train and v3-train; v1-val and v3-val are only
counted (photos and boxes), never looked into. Prints markdown tables of
counts only: no photo name, no photo number, no text.

1. What the photos hold: photos and date boxes by set and label (the
   export's, with the frozen labels' counts worked back: the one slip the
   export dropped, the dates M2b's keyword review added), keyword boxes,
   which dates each training photo shows.
2. The role measure: each expiry and mfg box's role from the keyword boxes
   (roles.beside), against its label. First as the plan first measured it
   (2026-11-11, scratch scripts): wide boxes only, unturned. Then every
   box, turned upright by S4's turn; then with a keyword inside the read
   (roles.role_of, S4's text as the read). 2b: a what-if on GLUE.
3. The rules' upper bound: roles.choose_expiry on every training photo with
   true boxes and true reads (S4's text and turn), by what the photo shows.
4. The "other" dates on the training photos with no expiry.
5. The shelf-life strip (decision 12) on the photos that print a shelf life.
6. A what-if: the strip at other lengths (12 as planned, 24 as set).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bestbefore import store_text                     # noqa: E402
from bestbefore.reader import crops, parse, piles, roles, vlm   # noqa: E402
from bestbefore.store import parse_date               # noqa: E402

LABELS = ("expiry", "mfg", "other_date")
WANT = {"expiry": "expiry", "mfg": "mfg"}             # the role each label should take
# The plan's first measure (2026-11-11), from its scratch scripts.
PLAN_FIRST = {"expiry": {"right": 39, "wrong": 3, "none": 8}, "mfg": {"right": 40, "wrong": 8, "none": 10}}


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def keywords_of(layout: piles.StoreLayout) -> list:
    return [b for b in layout.boxes if b.label in ("due", "prod", "code")]


def dates_of(layout: piles.StoreLayout) -> list[tuple[dict, tuple]]:
    """Each date box's text.json entry and its box in pixels."""
    return [(b, layout.boxes[b["index"]].xyxy) for b in layout.entry["boxes"]]


def outcome(role: str | None, label: str) -> str:
    return "none" if role is None else "right" if role == WANT[label] else "wrong"


# --- 1. What the photos hold ---------------------------------------------------------------

def holdings(train: list, val: list) -> str:
    rows = []
    for part, layouts in (("train", train), ("val", val)):
        for version in ("v1", "v3", None):
            group = [p for p in layouts if version is None or p.name.startswith(version)]
            labels = Counter(b["label"] for p in group for b in p.entry["boxes"])
            added = sum(p.meta.get("added_dates", 0) for p in group)
            dropped = Counter(label for p in group for label in p.meta.get("dropped", []))
            name = f"{version or 'all'}-{part}"
            rows.append([name, len(group), sum(labels.values()), labels["expiry"], labels["mfg"],
                         labels["other_date"], added, ", ".join(f"{k} {v}" for k, v in dropped.items()) or "0",
                         f"{labels['expiry'] + dropped['expiry']} / {labels['mfg'] + dropped['mfg']} / "
                         f"{labels['other_date'] - added + dropped['other_date']}"])
    keywords = Counter(b.label for p in train for b in keywords_of(p))
    shows = Counter()
    for p in train:
        labels = {b["label"] for b in p.entry["boxes"]}
        how = vlm.store_answer(p.entry)[1]
        if "expiry" in labels:
            shows["the expiry and the mfg date" if "mfg" in labels else "the expiry only"] += 1
        elif "mfg" in labels:
            shows[f"an mfg date, no expiry: {'derived' if how == 'derived' else 'other-face'}"] += 1
        elif labels:
            shows["other dates only"] += 1
        else:
            shows["no date"] += 1
    return "\n\n".join([
        "### 1. What the photos hold (validation counted only)",
        table(["part", "photos", "date boxes", "expiry", "mfg", "other", "added by M2b's review",
               "dropped (slips)", "frozen labels: expiry / mfg / other"], rows),
        "Keyword boxes on the training photos: " + ", ".join(f"{k} {keywords[k]}" for k in ("due", "prod", "code")),
        table(["a training photo shows", "photos"], [[k, v] for k, v in sorted(shows.items(), key=lambda kv: -kv[1])])])


# --- 2. The role measure ----------------------------------------------------------------------

def role_measure(train: list) -> tuple[str, dict]:
    first = {label: Counter() for label in WANT}
    first_file_order = {label: Counter() for label in WANT}
    turned = {(label, shape): Counter() for label in WANT for shape in ("wide", "tall")}
    with_read = {label: Counter() for label in WANT}
    tall_left_out = Counter()
    upside_down = Counter()
    other_roles = Counter()
    ties = 0
    for p in train:
        kws = keywords_of(p)
        # The plan's scratch script broke a tie between two keywords at the
        # same gap by the keyword's name, due before prod; nearest() takes
        # the first given, so due words first reproduces it.
        due_first = sorted(kws, key=lambda k: k.label)
        for b, box in dates_of(p):
            tall = crops.is_tall(box)
            if b["label"] == "other_date":
                other_roles[str(roles.role_of(b["text"], box, kws, b["turn"]))] += 1
                continue
            near = roles.nearest(box, kws, b["turn"])
            ties += bool(near) and sum(
                (n := roles.nearest(box, [k], b["turn"])) is not None and n.side == near.side
                and abs(n.gap - near.gap) < 1e-9 for k in kws) > 1
            if tall:
                tall_left_out[b["label"]] += 1
            else:
                first[b["label"]][outcome(roles.beside(box, due_first, 0), b["label"])] += 1
                first_file_order[b["label"]][outcome(roles.beside(box, kws, 0), b["label"])] += 1
            upside_down[b["label"]] += b["turn"] == 2
            turned[(b["label"], "tall" if tall else "wide")][outcome(roles.beside(box, kws, b["turn"]), b["label"])] += 1
            with_read[b["label"]][outcome(roles.role_of(b["text"], box, kws, b["turn"]), b["label"])] += 1
    o = ("right", "wrong", "none")
    matches = all(first[label][k] == PLAN_FIRST[label][k] for label in WANT for k in o)
    rows_first = [[f"{label} ({sum(first[label].values())} wide boxes)", *(first[label][k] for k in o),
                   " / ".join(str(PLAN_FIRST[label][k]) for k in o),
                   " / ".join(str(first_file_order[label][k]) for k in o)] for label in WANT]
    rows_turned = []
    for label in WANT:
        for shape in ("wide", "tall"):
            c = turned[(label, shape)]
            rows_turned.append([f"{label}, {shape} ({sum(c.values())})", *(c[k] for k in o)])
        c = sum((turned[(label, s)] for s in ("wide", "tall")), Counter())
        rows_turned.append([f"**{label}, all ({sum(c.values())})**", *(f"**{c[k]}**" for k in o)])
    rows_read = [[f"{label} ({sum(with_read[label].values())})", *(with_read[label][k] for k in o)] for label in WANT]
    text = "\n\n".join([
        "### 2. The role measure (training photos)",
        "The plan's first measure: wide boxes only, unturned (`beside(box, keywords, 0)`), "
        "a tie between two keywords at the same gap going to the due word, as the plan's scratch script broke it.",
        table(["true label", "right", "wrong", "none", "the plan's", "ties in the label file's order"], rows_first),
        f"Reproduces the plan's numbers: **{'yes' if matches else 'no'}**. Boxes whose nearest keyword "
        f"ties with another (turned): {ties}. Tall boxes left out: "
        + ", ".join(f"{k} {v}" for k, v in tall_left_out.items())
        + f" ({sum(tall_left_out.values())}).",
        "Every expiry and mfg box, turned upright by S4's turn (`beside(box, keywords, turn)`); "
        "upside-down wide boxes among them: " + ", ".join(f"{k} {v}" for k, v in upside_down.items()) + ".",
        table(["true label", "right", "wrong", "none"], rows_turned),
        "With a keyword inside the read first (`role_of(text, box, keywords, turn)`, S4's text as the read):",
        table(["true label", "right", "wrong", "none"], rows_read),
        "Other dates' roles (turned, with the read): " + ", ".join(f"{k} {v}" for k, v in sorted(other_roles.items()))])
    return text, {"first_matches_plan": matches}


# --- 3. to 5. The rules with true boxes and true reads --------------------------------------

def strip_read(strip: tuple, life: dict, layout: piles.StoreLayout, turn: int) -> str:
    """What a perfect reader would read in `strip`, estimated from the
    shelf-life box S4 drew round the phrase (the whole phrase, its due word
    included) and its text: nothing if the strip holds under half the
    phrase's height; else the characters whose share of the phrase's
    length falls inside the strip, the characters taken as evenly spread
    along one line (an estimate: the phrase may wrap, or run at a tilt)."""
    s = roles.upright(strip, turn)
    lx1, ly1, lx2, ly2 = roles.upright(crops.to_pixels(life["xyxy"], layout.size), turn)
    held = min(s[3], ly2) - max(s[1], ly1)
    if held < 0.5 * (ly2 - ly1) or s[2] <= lx1 or s[0] >= lx2:
        return ""
    text = life["text"]
    a = max(0.0, (s[0] - lx1) / (lx2 - lx1))
    b = min(1.0, (s[2] - lx1) / (lx2 - lx1))
    return text[round(a * len(text)):round(b * len(text))]


def phrase_reach(life: dict, due, layout: piles.StoreLayout, turn: int) -> tuple[float, float, float]:
    """Where a shelf-life phrase runs, in its due word's heights in their
    upright frame: how far past the word's right edge the phrase ends, how
    far the part the parser needs ends (estimated as strip_read does), and
    the phrase box's height."""
    dx1, dy1, dx2, dy2 = roles.upright(due, turn)
    lx1, ly1, lx2, ly2 = roles.upright(crops.to_pixels(life["xyxy"], layout.size), turn)
    h = dy2 - dy1
    m = parse._LIFE.search(life["text"])
    needed = lx1 + (lx2 - lx1) * (m.end() / len(life["text"])) if m else lx2
    return (lx2 - dx2) / h, (needed - dx2) / h, (ly2 - ly1) / h


def rules_on(layout: piles.StoreLayout) -> dict:
    """roles.choose_expiry on one training photo with its true date boxes,
    S4's text as each box's read and S4's turn as its turn; then decision
    12's strips, read as strip_read estimates."""
    kws = keywords_of(layout)
    month = layout.entry["month"]
    reads = dates_of(layout)
    found = [x for i, (b, box) in enumerate(reads)
             for x in roles.dates_in(b["text"], roles.role_of(b["text"], box, kws, b["turn"]), i)]
    choice = roles.choose_expiry(found, month)
    truth, how = vlm.store_answer(layout.entry)
    answer, why, strip_texts = choice.expiry, choice.why, []
    boxes_turns = [(box, b["turn"]) for b, box in reads]
    for strip in roles.strips(choice, boxes_turns, kws, layout.size):
        turn = boxes_turns[choice.date.read][1]
        text = next((t for life in layout.entry["life"] if (t := strip_read(strip, life, layout, turn))), "")
        strip_texts.append(text)
        if (derived := roles.derive(roles.manufactured(found, choice, month), text, month)) is not None:
            answer, why = derived, "derived"
            break
    expiry = truth.expiry
    score = None if expiry is None else "none" if answer is None else (
        "right" if (answer.year, answer.month) == (expiry.year, expiry.month)
        and (expiry.day is None or answer.day == expiry.day) else "wrong")
    return {"how": how, "choice": choice, "answer": answer, "why": why, "score": score, "month": month,
            "strips": len(strip_texts), "strip_texts": strip_texts, "found": found, "reads": reads, "kws": kws}


def upper_bound(train: list) -> str:
    rows, whys, no_month = [], Counter(), Counter()
    groups = {"expiry printed": [], "derived (mfg and a shelf life)": [], "other-face, a date shown": [],
              "no date shown": []}
    for p in train:
        r = rules_on(p)
        labels = {b["label"] for b in p.entry["boxes"]}
        key = ("expiry printed" if r["how"] == "printed" else "derived (mfg and a shelf life)" if r["how"] == "derived"
               else "other-face, a date shown" if labels else "no date shown")
        groups[key].append(r)
        no_month[key] += r["month"] is None
    for key, rs in groups.items():
        rules_only = Counter("claimed" if r["choice"].expiry is not None and r["score"] is None else
                             r["score"] if r["choice"].why != "derived" and r["choice"].expiry is not None
                             else ("none" if r["score"] is not None else "nothing claimed") for r in rs)
        with_strip = Counter(r["score"] or ("claimed" if r["answer"] is not None else "nothing claimed") for r in rs)
        whys = Counter(r["why"] for r in rs)
        rows.append([key, len(rs), no_month[key],
                     " / ".join(f"{rules_only[k]}" for k in ("right", "wrong", "none")) if key.startswith(("expiry", "derived"))
                     else f"{rules_only['claimed']} claimed",
                     " / ".join(f"{with_strip[k]}" for k in ("right", "wrong", "none")) if key.startswith(("expiry", "derived"))
                     else f"{with_strip['claimed']} claimed",
                     ", ".join(f"{k} {v}" for k, v in sorted(whys.items()))])
    plausibility = Counter()
    for rs in groups.values():
        for r in rs:
            for f in r["found"]:
                label = r["reads"][f.read][0]["label"]
                if r["month"] is None:
                    plausibility["on photos with no month (the window off)"] += 1
                elif roles.plausible(f.date, r["month"]):
                    plausibility["kept"] += 1
                else:
                    plausibility[f"dropped: {label}"] += 1
    return "\n\n".join([
        "### 3. The rules' upper bound: true boxes, true reads (training photos)",
        "Each photo's true date boxes, S4's text as the read, S4's turn; `choose_expiry` with the photo's "
        "month (the window off where it has none); then the strip, read as estimated (section 5).",
        table(["the photo shows", "photos", "no EXIF month", "the rules alone: right / wrong / none",
               "with the strip: right / wrong / none", "why (with the strip)"], rows),
        "Dates the window saw: " + ", ".join(f"{k} {v}" for k, v in sorted(plausibility.items())) + "."])


def other_dates(train: list) -> str:
    """The other dates on the training photos with no expiry: the plan's 4
    (in the frozen labels) and the ones M2b's keyword review added."""
    rows = Counter()
    for p in train:
        if any(b["label"] == "expiry" for b in p.entry["boxes"]):
            continue
        r = rules_on(p)
        frozen_lines = len(p.entry["boxes"]) - p.meta.get("added_dates", 0)
        mfgs = [parse_date(b["value"]) for b in p.entry["boxes"] if b["label"] == "mfg" and b["value"]]
        for k, (b, box) in enumerate(r["reads"]):
            if b["label"] != "other_date":
                continue
            date = parse.crop_date(parse.read_dates(b["text"]))
            role = roles.role_of(b["text"], box, r["kws"], b["turn"])
            later = bool(date and mfgs and (date.year, date.month, date.day or 31) > max(
                (m.year, m.month, m.day or 31) for m in mfgs))
            same = bool(date and date in mfgs)
            rows[("the plan's (frozen labels)" if b["index"] < frozen_lines else "added by M2b's review",
                  "after the mfg date" if later else "the mfg date's own value" if same else "before the mfg date",
                  f"role {role}", f"photo answered {r['why']}" + (f" ({r['score']})" if r["score"] else ""))] += 1
    return "\n\n".join([
        "### 4. The other dates on the training photos with no expiry",
        table(["other date", "against the mfg date", "its role", "the photo, with the strip", "dates"],
              [[*k, v] for k, v in sorted(rows.items())])])


def strip_geometry(train: list) -> str:
    """Decision 12's strip on every training photo with a shelf-life box."""
    rows = []
    for p in train:
        if not p.entry["life"]:
            continue
        r = rules_on(p)
        kws = r["kws"]
        free = roles.free_due([(box, b["turn"]) for b, box in r["reads"]], kws)
        turn = p.entry["life"][0]["turn"]
        reach = [phrase_reach(p.entry["life"][0], kws[i].xyxy, p, turn) for i in free]
        ends, needs, highs = zip(*reach) if reach else ((), (), ())
        holds = ("no strip read" if not r["strips"] else
                 "the phrase's shelf life" if r["why"] == "derived" else "cut short")
        rows.append([r["how"], len(free), r["choice"].why,
                     f"{min(ends):.1f}" if ends else "-", f"{min(needs):.1f}" if needs else "-",
                     f"{min(highs):.2f}" if highs else "-", holds, r["score"] or "-"])
    rows.sort(key=lambda r: (r[0], r[3]))
    return "\n\n".join([
        "### 5. The shelf-life strip on the training photos that print a shelf life",
        f"The strip: from the free due word's right edge, {roles.STRIP_LENGTH:g} of its heights long, "
        f"{roles.STRIP_HEIGHT:g} high. Distances in that word's heights, past its right edge "
        "(the nearest free due word's): where the phrase box ends, where the part the parser needs "
        "ends (estimated from the characters' share of the phrase), and the phrase box's height.",
        table(["the photo's expiry", "free due words", "the rules said", "phrase ends", "parser's part ends", "phrase height",
               "the strip holds (estimate)", "with the strip"], rows)])


WHAT_IF_GLUE = (0.3, 0.4, 0.5, 0.6)


def glue_what_if(train: list) -> str:
    """A what-if, not a setting: the role measure (turned, with the read)
    with GLUE other than the plan's; roles.GLUE is put back afterwards."""
    kept, rows = roles.GLUE, []
    try:
        for glue in WHAT_IF_GLUE:
            roles.GLUE = glue
            c = {label: Counter() for label in WANT}
            for p in train:
                kws = keywords_of(p)
                for b, box in dates_of(p):
                    if b["label"] in WANT:
                        c[b["label"]][outcome(roles.role_of(b["text"], box, kws, b["turn"]), b["label"])] += 1
            rows.append([f"{glue:g}" + (" (the plan's)" if glue == kept else ""),
                         *(" / ".join(str(c[label][k]) for k in ("right", "wrong", "none")) for label in WANT)])
    finally:
        roles.GLUE = kept
    return "\n\n".join([
        "### 2b. What if a glued word could overlap its date more (a what-if, not a setting)",
        table(["GLUE (date-heights)", "expiry: right / wrong / none", "mfg: right / wrong / none"], rows)])


WHAT_IF_LENGTHS = (12.0, 16.0, 20.0, 24.0)


def strip_lengths(train: list) -> str:
    """A what-if: the derived training photos with the strip at other
    lengths, read as estimated (S8's evidence for the owner's change to
    decision 12, 12 heights to 24). roles.STRIP_LENGTH is put back afterwards."""
    kept, rows = roles.STRIP_LENGTH, []
    try:
        for length in WHAT_IF_LENGTHS:
            roles.STRIP_LENGTH = length
            c = Counter(r["score"] for p in train if (r := rules_on(p))["how"] == "derived")
            label = " (set: the owner's, after S8)" if length == kept else " (decision 12 as planned)" if length == 12 else ""
            rows.append([f"{length:g}{label}", c["right"], c["wrong"], c["none"]])
    finally:
        roles.STRIP_LENGTH = kept
    return "\n\n".join([
        "### 6. The strip at other lengths (a what-if on the derived training photos)",
        table(["strip length (due-word heights)", "right", "wrong", "none"], rows)])


def main() -> None:
    if why := piles.store_missing():
        sys.exit(f"the store export can't be read: {why}")
    if store_text.TEXT_SHA256 is None:
        sys.exit("the store text isn't frozen")
    train = list(piles.store_layouts("train"))
    val = list(piles.store_layouts("val"))
    print(holdings(train, val))
    print()
    text, _ = role_measure(train)
    print(text)
    print()
    print(glue_what_if(train))
    print()
    print(upper_bound(train))
    print()
    print(other_dates(train))
    print()
    print(strip_geometry(train))
    print()
    print(strip_lengths(train))


if __name__ == "__main__":
    main()
