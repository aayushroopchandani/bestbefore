"""The photo arm's hint against its result (M3 S11, decision 16): the
fine-tune's last validation in training (the HF model with its adapter, bf16
on the GPU, free answers) against the merged model's Q8_0 GGUF through
llama.cpp on the cluster's CPUs (free answers, score_vlm.py val), photo by
photo, on every real-val and store-val photo. score_vlm.py compare checks
the merged HF model in float32 on 50 real-val photos; this covers store-val
too, at no cost: both sets of answers already exist.

Runs on the cluster's login node, where both sets of answers are
(owner-only, $CHECKPOINT_DIR/m3/vlm/); light:

    cd ~/bestbefore && module load Python/3.11.11 && source .venv/bin/activate
    python experiments/m3-vlm/train_vs_gguf.py

Writes a run record, m3-vlm-ft-train-vs-gguf, with counts only (the same
text, answer and expiry; each reader's expiry tally; how the expiry's score
moves between them): never a photo's key, text or answer.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from bestbefore import m3, runs
from bestbefore.reader import vlm


def main() -> None:
    train = m3.finished_run("vlm-ft-s0")
    gguf = next(d for d in reversed(m3.run_dirs("vlm-val-ft"))
                if all(s in (runs.read_json(d / "run.json").get("results") or {}) for s in vlm.VAL_SETS))
    rec = runs.read_json(train / "run.json")
    step = max(int(s) for s in rec["evals"])
    held = Path(rec["checkpoint"])
    answers = Path(runs.read_json(gguf / "run.json")["answers"])
    out = {}
    for name in vlm.VAL_SETS:
        a = {r["key"]: r for r in json.loads((held / f"val-{name}-step{step}.json").read_text())}
        b = {r["key"]: r for r in json.loads((answers / f"{name}.json").read_text())}
        if set(a) != set(b):
            raise SystemExit(f"{name}: the two passes read other photos")
        moves, tallies = Counter(), {"train": Counter(), "gguf": Counter()}
        same = Counter()
        for key, x in a.items():
            y = b[key]
            truth = None if y["truth"] is None else vlm.Answer(*(vlm.to_expiry(y["truth"][f]) for f in vlm.FIELDS))
            sx, sy = vlm.score_answer(truth, x["answer"]), vlm.score_answer(truth, y["answer"])
            same["text"] += x["text"] == y["text"]
            same["answer"] += x["answer"] == y["answer"]
            same["expiry"] += x["answer"]["expiry"] == y["answer"]["expiry"]
            if sx:
                tallies["train"][sx["expiry"]] += 1
                tallies["gguf"][sy["expiry"]] += 1
                if sx["expiry"] != sy["expiry"]:
                    moves[f"{sx['expiry']} -> {sy['expiry']}"] += 1
        out[name] = {"photos": len(a), "same_text": same["text"], "same_answer": same["answer"],
                     "same_expiry": same["expiry"], "train": dict(tallies["train"]), "gguf": dict(tallies["gguf"]),
                     "expiry_moves": dict(moves)}
        print(f"{name}: {out[name]}")
    record = runs.start_run("m3-vlm-ft-train-vs-gguf", {"train_run": train.name, "step": step, "gguf_run": gguf.name})
    runs.update_run(record, sets=out)
    print(f"run record {record}")


if __name__ == "__main__":
    main()
