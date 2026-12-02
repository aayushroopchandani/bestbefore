"""A CPU rehearsal of M3's chain on its CRNN smoke, while GPU job 74592 waits
(after S9). It runs the chain's own code: m3_chain.run_task on a copy of the
chain's CRNN smoke task under another run name, so the watchdog reads the
trainer's progress.json and m3.ctc_smoke judges the smoke's record; then the
chain's own scoring task on that run (scripts/score_reader.py on every crop
suite). The command is the one the GPU job builds, plus --device cpu,
--threads and --no-amp: bf16 gave NaN on these CPUs (S5).

It writes nothing the chain reads: its run is m3-crnn-smoke-rehearsal, a name
no task of the chain has, and it neither claims, saves decisions nor records
failures. It lives outside the checkout, so the GPU job's checkout stays
clean.

    python rehearse_crnn_smoke.py --plan    # what it would run; runs nothing
    python rehearse_crnn_smoke.py           # inside a CPU job, from ~/bestbefore
"""
import importlib.util
import json
import os
import sys
import time
from dataclasses import replace

from bestbefore import chain, m3, runs
from bestbefore.config import REPO_ROOT

RUN = "crnn-smoke-rehearsal"


def load_chain():
    spec = importlib.util.spec_from_file_location("m3_chain", REPO_ROOT / "scripts" / "m3_chain.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module         # its dataclasses look their module up while it loads
    spec.loader.exec_module(module)
    return module


def summary(mc, run_dir) -> dict:
    record = mc.record_of(run_dir)
    result, export = record.get("result") or {}, record.get("export") or {}
    history = result.get("history") or []
    config = record.get("config") or {}
    return {"run": run_dir.name, "commit": record.get("git_commit"), "dirty": record.get("git_dirty"),
            "status": record.get("status"), "failed": record.get("failed"), "retry_of": config.get("retry_of"),
            "amp": config.get("amp"), "device": config.get("device"), "steps": config.get("steps"),
            "budget": config.get("budget"), "batch": config.get("batch"), "workers": config.get("workers"),
            "threads": config.get("threads"), "cpus": config.get("cpus"), "seconds": result.get("seconds"),
            "loss_first_last": [h.get("loss") for h in history[:1] + history[-1:]], "windows": len(history),
            "evals": len(result.get("evals") or []), "export_passed": export.get("passed"),
            "parity": export.get("parity"), "onnx_ms_per_read": export.get("onnx_ms_per_read"),
            "progress": runs.read_json(run_dir / runs.PROGRESS_FILE)}


def main() -> None:
    mc = load_chain()
    if any(t.run == RUN for t in mc.TASKS) or m3.run_dirs(RUN):
        sys.exit(f"m3-{RUN} is a chain task's run or exists already: pick another name")
    smoke = replace(mc.CRNN_SMOKE, name=f"m3-{RUN}", run=RUN)
    scoring = mc.scoring(smoke)
    threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")) - 2)
    built = mc.command
    mc.command = lambda task: built(task) + ["--device", "cpu", "--threads", str(threads), "--no-amp"]

    def measure(run_dir):           # the chain's own measure, each change logged
        got = runs.read_progress(run_dir)
        if measure.last != got:
            chain.log(f"[watchdog] {run_dir.name}: started {got[0]}, step {got[1]}")
            measure.last = got
        return got
    measure.last = None
    mc.CHAIN = replace(mc.CHAIN, measure=measure)

    gpu_smoke = [d.name for d in m3.run_dirs(mc.CRNN_SMOKE.run)]
    print(f"smoke task {smoke.name}, run m3-{smoke.run}; scoring task {scoring.name}", flush=True)
    print("command:", " ".join(mc.command(smoke)[1:]), flush=True)
    print(f"watchdog: poll {mc.CHAIN.poll:g} s, stall {mc.CHAIN.stall / 3600:g} h, unit {mc.CHAIN.unit}; "
          f"the GPU smoke's attempts now: {gpu_smoke or 'none'}", flush=True)
    if "--plan" in sys.argv:
        return

    t0 = time.time()
    why = mc.run_task(smoke, {})
    chain.log(f"[smoke] {'FAILED: ' + why if why else 'passed'} after {(time.time() - t0) / 60:.1f} min")
    attempts = m3.run_dirs(RUN)
    for d in attempts:
        print(json.dumps(summary(mc, d)), flush=True)
    if why:
        sys.exit(1)

    t1 = time.time()
    why = mc.run_task(scoring, {})
    chain.log(f"[score] {'FAILED: ' + why if why else 'done'} after {(time.time() - t1) / 60:.1f} min")
    if why:
        sys.exit(1)
    run_dir = m3.finished_run(RUN)
    suites = runs.read_json(run_dir / m3.SUITES_FILE) or {}
    for name, got in suites.get("suites", {}).items():
        tally = got["tally"]["all"]
        print(f"  {name:16s} crops {got['crops']:5d}  exact {tally['exact']:5d}  right/wrong/none "
              f"{tally['right']}/{tally['wrong']}/{tally['none']} (no truth {tally['no_truth']})  "
              f"{got['ms_a_crop']} ms a crop", flush=True)
    print("what the rules read (m3.scored):", m3.scored(RUN), flush=True)
    print("the chain calls them done:", {t.name: bool(mc.done(t)) for t in (smoke, scoring)}, flush=True)
    after = [d.name for d in m3.run_dirs(mc.CRNN_SMOKE.run)]
    print(f"the GPU smoke's attempts after: {after or 'none'} "
          f"({'unchanged' if after == gpu_smoke else 'CHANGED'})", flush=True)
    chain.log(f"rehearsal done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
