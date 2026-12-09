"""Where each CRNN arm's store reads miss the exact text (M3 S10): the kinds
of characters a read drops, adds or changes against the typed text. Runs
on the cluster, where the store suites' per-crop rows are (owner-only,
$CHECKPOINT_DIR/m3/<run>/suites/); light, niced.

    cd ~/bestbefore && module load Python/3.11.11 && source .venv/bin/activate
    nice python experiments/m3-crnn-data/store_chars.py

Each arm's three seeds (m3.finished_run), every store crop whose read isn't
exact: both texts folded as scoring folds them (charset.fold), aligned with
difflib, and each character dropped, added or changed counted by kind
(letter, digit, space, punctuation), with the date outcomes of those reads.
Prints counts only: never a crop's key, text or read.
"""
from __future__ import annotations

import difflib
import json
from collections import Counter

from bestbefore import m3
from bestbefore.config import checkpoint_dir
from bestbefore.reader.charset import fold

ARMS = m3.R2_ORDER[::-1]
SUITES = ("store-val", "store-train")


def kind(ch: str) -> str:
    return "digit" if ch.isdigit() else "letter" if ch.isalpha() else "space" if ch == " " else "punctuation"


def main() -> None:
    for arm in ARMS:
        for suite in SUITES:
            edits, outcomes, chars = Counter(), Counter(), Counter()
            for seed in m3.SEEDS:
                run = m3.finished_run(f"crnn-{arm}-s{seed}")
                with open(checkpoint_dir() / "m3" / run.name / "suites" / f"{suite}.json") as f:
                    rows = json.load(f)
                for r in rows:
                    truth, read = fold(r["truth_text"]), fold(r["text"])
                    chars.update(kind(c) for c in truth)
                    if truth == read:
                        continue
                    outcomes[r["outcome"] or "no date to score"] += 1
                    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, read, autojunk=False).get_opcodes():
                        if op in ("delete", "replace"):
                            edits.update(f"{kind(c)} {'dropped' if op == 'delete' else 'changed'}" for c in truth[i1:i2])
                        if op == "insert":
                            edits.update(f"{kind(c)} added" for c in read[j1:j2])
            print(f"{arm}, {suite}, 3 seeds: {sum(outcomes.values())} reads not exact {dict(outcomes)}; "
                  f"characters wrong {sum(edits.values())}: {dict(edits.most_common())}; "
                  f"the typed texts hold {dict(chars)}")


if __name__ == "__main__":
    main()
