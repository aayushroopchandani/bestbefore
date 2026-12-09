"""How much of the crop arm's wrong reading is decision 14's turn (M3 S11).

Decision 14 reads a crop twice (a wide one upright and upside down, a tall
one on each side) and keeps the read that holds a date, the more confident
if both do. The CTC readers make no date of upside-down print, so their
upright read wins; a VLM writes a date either way up, and then its
confidence picks. This sets the read decision 14 kept against the crop's
right-way-up read alone (its `upright` tag: an oracle, which a reader in
the pipeline doesn't have), crop by crop, for both crop arms on every
suite. Each read is scored as `crop_scores.suite_row` scores it; the kept
read's outcome must come out as its row's, or it stops.

Runs on the cluster's login node, where each run's reads are (public
suites in its run folder, the store's in owner-only folders); light:

    cd ~/bestbefore && module load Python/3.11.11 && source .venv/bin/activate
    python experiments/m3-vlm/turns.py

Writes a run record, m3-vlm-crop-turns, with counts only: never a crop's
key or text.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from bestbefore import m3, runs
from bestbefore.reader import parse
from bestbefore.scoring import score
from bestbefore.store import parse_date

MODELS = ("untrained", "crop-ft")


def outcome(truth: str | None, text: str) -> str | None:
    """A read's outcome as suite_row gives it: None where the crop has no date."""
    return None if truth is None else score(parse_date(truth), parse.crop_date(parse.read_dates(text)))


def ended(name: str) -> Path:
    for d in reversed(m3.run_dirs(name)):
        if "ended" in (runs.read_json(d / "run.json") or {}):
            return d
    raise SystemExit(f"no ended run m3-{name}")


def one(folder: Path) -> dict:
    rows = json.loads((folder / "rows.json").read_text())
    reads = {}
    with open(folder / "reads.jsonl") as f:
        for line in f:
            r = json.loads(line)
            reads[(r["key"], r["k"])] = r
    kept, alone, pairs = Counter(), Counter(), Counter()
    turned = 0
    for row in rows:
        if outcome(row["truth"], reads[(row["key"], row["k"])]["text"]) != row["outcome"]:
            raise SystemExit(f"{folder.name}: a kept read scores otherwise than its row")
        up = outcome(row["truth"], reads[(row["key"], row["upright"])]["text"])
        turned += row["k"] != row["upright"]
        if row["truth"] is None:
            continue
        kept[row["outcome"]] += 1
        alone[up] += 1
        if up != row["outcome"]:
            pairs[f"{row['outcome']} -> {up}"] += 1
    return {"crops": len(rows), "kept_turned": turned, "kept": dict(kept), "upright_alone": dict(alone),
            "moves": dict(sorted(pairs.items()))}


def main() -> None:
    out, used = {}, {}
    for model in MODELS:
        out[model] = {}
        for suite in m3.SCORE_SUITES:
            d = ended(f"vlm-crops-{model}-{suite}")
            used[f"{model} {suite}"] = d.name
            out[model][suite] = one(Path(runs.read_json(d / "run.json")["reads_folder"]))
            print(f"{model} {suite}: {out[model][suite]}", flush=True)
    record = runs.start_run("m3-vlm-crop-turns", {"runs": used})
    runs.update_run(record, suites=out)
    print(f"run record {record}")


if __name__ == "__main__":
    main()
