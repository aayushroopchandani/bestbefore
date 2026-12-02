"""M3: a CTC run's exported reader on every crop suite, through ONNX Runtime
(docs/m3-date-reader.md, "The crop suites"; the chain's scoring, S9).

    python scripts/score_reader.py --reader crnn-all-s0          # m3-crnn-all-s0, every suite (--suite m3)
    python scripts/score_reader.py --reader ppocrv6-off --threads 8 --suite real-val --suite store-val

`--reader` names a run (m3-<reader>): its newest finished attempt (trained
and exported with its parity passed, or a record that says finished, as
PP-OCRv6 off the shelf) is scored with the ONNX file its record names
(`export.onnx`), its reader's onnx_run.Spec (train.reader_spec), and R1's
padding as it trained (`config.pad`). Each crop is read at decision 14's
two quarter turns and the read holding a date kept (onnx_run.read_oriented:
the same step as training's evaluation), then scored by
crop_scores.suite_row: exact text and CER (case, spaces and characters
outside the set folded), the frozen parser's date against the crop's own
parts, right / wrong / none, by stratum, store tag and wide or tall, with
no threshold; R4's comes later (S12), and every read's confidence is kept
with its outcome so any threshold can be read off the record. Also the
milliseconds a crop on this machine's CPUs (both reads).

Into the run's folder, suites.json (m3.SUITES_FILE): each suite's tally,
its confidences ([score, outcome, exact], no key, no text) and its
milliseconds a crop; which the chain's decisions read (m3.scored). Per-crop
rows of ExpDate's and the generated suites go beside it (rows/<suite>.json);
the store suites' rows, which name the store's numbered photos and their
reads, into an owner-only folder beside the run's checkpoints
($CHECKPOINT_DIR/m3/<run>/suites/, never under results/), written under
umask 077.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from bestbefore import m3, runs
from bestbefore.config import checkpoint_dir, generated_dir
from bestbefore.reader import crop_scores, data, onnx_run, piles, shards, train

BATCH = 64                      # crops a call, in width batches (onnx_run.read)


def default_root() -> Path:
    return generated_dir() / "m3" / "crops"


def job_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def private_dir(run_dir: Path) -> Path:
    """Where a run's store rows go: owner-only, beside its checkpoints."""
    folder = checkpoint_dir() / "m3" / run_dir.name / "suites"
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    return folder


def score_suite(probs, spec, root: Path, suite: str, pad: float) -> tuple[list[dict], float]:
    """Every crop of a suite read both ways and scored; the seconds it took."""
    env = shards.open_pile(root / suite)
    try:
        found = list(shards.records(env, suite))
    finally:
        env.close()
    views = [data.plain_view(np.asarray(c.image()), c.box, pad) for c in found]
    t0 = time.perf_counter()
    reads = onnx_run.read_oriented(probs, views, BATCH, spec)
    seconds = time.perf_counter() - t0
    each = seconds / max(1, len(views))
    rows = [crop_scores.suite_row(suite, c, {"text": r.text, "score": r.confidence, "k": k, "seconds": each},
                                  "tall" if v.shape[0] > v.shape[1] else "wide")
            for c, (r, k), v in zip(found, reads, views)]
    return rows, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reader", required=True, help="the run, as m3-<reader>: crnn-all-s0, ppocrv6-off, ...")
    parser.add_argument("--suite", action="append",
                        help=f"a suite (repeatable); m3, the default, is every one: {', '.join(m3.SCORE_SUITES)}")
    parser.add_argument("--threads", type=int, help="ONNX Runtime's threads (default: the job's CPUs)")
    parser.add_argument("--root", type=Path, help="where the piles are (default $GENERATED_DIR/m3/crops)")
    args = parser.parse_args()
    os.umask(0o077)                     # the store suites' reads: owner-only (CLAUDE.md)

    run_dir = m3.finished_run(args.reader)
    if run_dir is None:
        sys.exit(f"no finished run m3-{args.reader} to score")
    record = runs.read_json(run_dir / "run.json")
    suites = m3.SCORE_SUITES if not args.suite or args.suite == ["m3"] else tuple(args.suite)
    unknown = [s for s in suites if s not in m3.SCORE_SUITES]
    if unknown:
        sys.exit(f"not M3 crop suites: {', '.join(unknown)}")
    reader, pad = record["config"]["reader"], record["config"]["pad"]
    onnx = Path(record["export"]["onnx"])
    threads = args.threads or job_cpus()
    root = args.root or default_root()
    probs = onnx_run.OnnxReader(onnx, threads)
    spec = train.reader_spec(reader)
    out = {"run": run_dir.name, "reader": reader, "onnx": str(onnx), "onnx_sha256": piles.sha256_file(onnx),
           "pad": pad, "threads": threads, "host": os.uname().nodename, "root": str(root),
           "parse_sha256": m3.check_parser(), **runs.git_state(), "suites": {}}
    for suite in suites:
        rows, seconds = score_suite(probs, spec, root, suite, pad)
        folder = private_dir(run_dir) if suite in piles.PRIVATE else run_dir / "rows"
        folder.mkdir(parents=True, exist_ok=True)
        runs.write_json(folder / f"{suite}.json", rows)
        tally = crop_scores.suite_tally(rows)
        out["suites"][suite] = {
            "tally": tally, "crops": len(rows), "ms_a_crop": round(1000 * seconds / max(1, len(rows)), 3),
            "manifest_sha256": piles.sha256_file(root / suite / "manifest.json"), "rows": str(folder / f"{suite}.json"),
            "confidences": [[round(r["score"], 4), r["outcome"], r["exact"]] for r in rows]}
        a = tally["all"]
        print(f"{suite}: {a['n']} crops, exact {a['exact']}, cer {a['cer']}, right / wrong / none {a['right']} / "
              f"{a['wrong']} / {a['none']} (no truth {a['no_truth']}), {out['suites'][suite]['ms_a_crop']} ms a crop",
              flush=True)
    out["scored"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    runs.write_json(run_dir / m3.SUITES_FILE, out)
    print(f"scored {run_dir.name} on {len(suites)} suites -> {run_dir / m3.SUITES_FILE}", flush=True)


if __name__ == "__main__":
    main()
