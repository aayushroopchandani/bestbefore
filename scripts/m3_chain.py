"""M3's GPU work queue, run by every M3 GPU job (slurm/m3_chain.sh).

    python scripts/m3_chain.py            # what a GPU job runs
    python scripts/m3_chain.py --dry-run  # every task's state; runs, claims and writes nothing

docs/m3-date-reader.md, "The chain" and S9. It runs on M2's machinery
(bestbefore.chain): claims in results/runs/m3-claims/, the watchdog, time
left, failures in results/runs/m3-failures/, replacements and the dry run
work as in M2 and M2b. One task list, in the plan's order:

  first   m3-crnn-smoke: 1% of the CRNN's budget on `all`, the GPU job's own
          settings (bf16, batch 256, 16 workers); m3-crnn-all-s0,
          m3-ppocrv6-ft-s0; m3-vlm-smoke, m3-vlm-ft-s0 (the photo arm);
          m3-vlm-crop-smoke, m3-vlm-crop-ft-s0 (the crop arm, decision 23)
  then    the CRNN's other runs: all s1 and s2, exp+gen and exp s0 to s2;
          PP-OCRv6's s1 and s2; m3-ppocrv6-off, a record of the official
          ONNX file, no training
  scoring every CTC run on every crop suite (scripts/score_reader.py, ONNX
          Runtime on the job's CPUs), first as soon as it is ready, as in M2

Gates, so that a failed check doesn't burn GPU hours:
- the CRNN smoke must pass (m3.ctc_smoke) before any CTC run trains (the
  CRNN's and PP-OCRv6's: one loop, one loader, one export); each VLM arm's
  smoke (m3.vlm_smoke) before its fine-tune;
- seed 0 of the CRNN (`all`) and of PP-OCRv6 must finish before that
  reader's other runs;
- a gate whose task failed MAX_FAILURES times, or is blocked, blocks what
  waits on it: left for the owner.

A CRNN run stopped by a non-finite step (its run.json's failed.non_finite,
bf16) is run again at once, once, in float32 (--no-amp, --retry-of the
attempt it follows); both stay recorded. A float32 run that stops too is
left for the owner, never retried. Only the CRNN's (S9, the owner's word
after S5); any other failure is tried once more, as in M2.

Readiness: each crop pile a task reads checked (make_crops.py --check's
check.json, the training piles' visibility measured for their manifests),
the store text frozen and the store piles cut from it, the VLM set, the
pretrained models, R1's recipe, S6's route, m3.VISIBLE_MIN; and the code:
every run records its commit, so nothing starts unless the checkout is
clean, at a commit on origin/main (pushed), with the frozen parser.

The watchdog reads each run's progress.json (runs.Progress; M3's trainers
write no results.csv): 2 hours without a step stops it.

Decisions go to results/runs/m3-decisions.json (m3.decisions), beside
R1's recipe and S6's route: the band, R2 and R3 (which waits for the
laptop's milliseconds a crop, S10's). R4 to R6 come from S12's CPU job.
Nothing ready and nothing to wait for: the job ends, and with tasks left
submits its replacement (held unless one is ready), as M2's did.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from bestbefore import chain, m3, runs, slurm
from bestbefore.config import REPO_ROOT, checkpoint_dir, expdate_dir, generated_dir
from bestbefore.reader import data, piles, ppocr

GPU_SCRIPT = "slurm/m3_gpu.sbatch"
JOB_NAME = "m3"                  # its #SBATCH --job-name
SCORE_TIMEOUT = 3600             # every suite of a CTC run takes minutes
WAIT_LIMIT = 4 * 3600            # a second job waits this long for one running what it needs (> a VLM fine-tune)
WAIT_POLL = 600


# --- The tasks ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    name: str                        # m3-crnn-all-s0, score-m3-crnn-all-s0
    run: str                         # its run, m3-<run>: crnn-all-s0, crnn-smoke-gpu, vlm-ft-s0
    reader: str                      # crnn, ppocrv6, vlm-photo, vlm-crop
    arm: str                         # the mix: all, exp+gen, exp
    hours: float                     # the plan's estimate ("Compute budget")
    seed: int = 0
    smoke: bool = False
    record: bool = False             # PP-OCRv6 off the shelf: a record, no training
    score: bool = False              # the crop suites (scripts/score_reader.py)


def crnn(arm: str, seed: int) -> Task:
    return Task(f"m3-crnn-{arm}-s{seed}", f"crnn-{arm}-s{seed}", "crnn", arm, 0.6, seed)


def ppocrv6(seed: int) -> Task:
    return Task(f"m3-ppocrv6-ft-s{seed}", f"ppocrv6-ft-s{seed}", "ppocrv6", "all", 0.5, seed)


def scoring(task: Task) -> Task:
    return replace(task, name=f"score-{task.name}", hours=0.1, smoke=False, record=False, score=True)


CRNN_SMOKE = Task("m3-crnn-smoke", "crnn-smoke-gpu", "crnn", "all", 0.1, smoke=True)
VLM_SMOKE = Task("m3-vlm-smoke", "vlm-smoke-gpu", "vlm-photo", "all", 0.2, smoke=True)
VLM_FT = Task("m3-vlm-ft-s0", "vlm-ft-s0", "vlm-photo", "all", 3.0)
CROP_SMOKE = Task("m3-vlm-crop-smoke", "vlm-crop-smoke-gpu", "vlm-crop", "all", 0.2, smoke=True)
CROP_FT = Task("m3-vlm-crop-ft-s0", "vlm-crop-ft-s0", "vlm-crop", "all", 3.0)
OFF = Task("m3-ppocrv6-off", "ppocrv6-off", "ppocrv6", "all", 0.02, record=True)

TRAINED = [CRNN_SMOKE, crnn("all", 0), ppocrv6(0), VLM_SMOKE, VLM_FT, CROP_SMOKE, CROP_FT,
           crnn("all", 1), crnn("all", 2), *(crnn(arm, s) for arm in ("exp+gen", "exp") for s in m3.SEEDS),
           ppocrv6(1), ppocrv6(2), OFF]
TASKS = TRAINED + [scoring(t) for t in TRAINED if t.reader in m3.PHONE_READERS and not t.smoke]
NAMED = {t.name: t for t in TASKS}
SMOKE_OF = {"crnn": CRNN_SMOKE, "ppocrv6": CRNN_SMOKE, "vlm-photo": VLM_SMOKE, "vlm-crop": CROP_SMOKE}
FIRST_SEED = {"crnn": NAMED["m3-crnn-all-s0"], "ppocrv6": NAMED["m3-ppocrv6-ft-s0"]}

# What a pass over the tasks has looked at (piles, the store text, the code), so
# each is read once a pass, not once a task: task_list() clears it.
_SEEN: dict = {}


def once(key, compute):
    if key not in _SEEN:
        _SEEN[key] = compute()
    return _SEEN[key]


def task_list(decisions: dict) -> list[Task]:
    """Every task, in the order the chain takes them; a new pass over them
    looks at the cluster afresh."""
    _SEEN.clear()
    return TASKS


# --- Where each task stands -------------------------------------------------------------------

def record_of(run_dir: Path) -> dict:
    return runs.read_json(run_dir / "run.json") or {}


def smoke_verdict(task: Task, record: dict) -> str | None:
    """Why a smoke's record doesn't pass, or None (m3.ctc_smoke, m3.vlm_smoke)."""
    return (m3.ctc_smoke if task.reader in m3.PHONE_READERS else m3.vlm_smoke)(record)


def done(task: Task) -> Path | None:
    """The attempt that makes a task done: a finished run (m3.finished), a
    smoke's that passed, or a scored run's with every suite in suites.json."""
    if task.smoke:
        for d in reversed(m3.run_dirs(task.run)):
            record = record_of(d)
            if m3.finished(record) and smoke_verdict(task, record) is None:
                return d
        return None
    run_dir = m3.finished_run(task.run)
    if run_dir is None or not task.score:
        return run_dir
    suites = runs.read_json(run_dir / m3.SUITES_FILE) or {}
    return run_dir if all(s in suites.get("suites", {}) for s in m3.SCORE_SUITES) else None


def fp32_attempts(task: Task) -> list[tuple[Path, dict]]:
    """A CRNN run's float32 attempts (--no-amp) and their records."""
    if task.reader != "crnn":
        return []
    return [(d, r) for d in m3.run_dirs(task.run) if ((r := record_of(d)).get("config") or {}).get("amp") is False]


def recent(run_dir: Path) -> bool:
    """Whether an attempt has written anything (a step, its record) within
    the watchdog's STALL: then it is still running somewhere."""
    times = [p.stat().st_mtime for p in (run_dir / runs.PROGRESS_FILE, run_dir / "run.json") if p.exists()]
    return bool(times) and time.time() - max(times) < chain.STALL


def fp32_stopped(task: Task) -> Path | None:
    """A CRNN run's float32 attempt that stopped without finishing: failed,
    or killed with its job (no step for the watchdog's STALL). Left for the
    owner, never retried."""
    for d, record in fp32_attempts(task):
        if not m3.finished(record) and (record.get("status") == "failed" or record.get("failed") or not recent(d)):
            return d
    return None


def nan_attempt(task: Task) -> Path | None:
    """The CRNN run's bf16 attempt a non-finite step stopped, if no float32
    attempt has followed it yet: the one a retry names."""
    if task.reader != "crnn":
        return None
    records = [(d, record_of(d)) for d in m3.run_dirs(task.run)]
    if any((r.get("config") or {}).get("amp") is False for _, r in records):
        return None
    return next((d for d, r in records if (r.get("failed") or {}).get("non_finite")), None)


def left_for_owner(task: Task) -> bool:
    return (CHAIN.failures(task) >= CHAIN.max_failures or fp32_stopped(task) is not None
            or (task.reader == "ppocrv6" and not task.record and route_blocked() is not None))


def gate(task: Task) -> str | None:
    """A training run's smoke must pass, and its reader's seed 0 finish; the
    CRNN's seed 0 must also read (m3.ctc_reads): its smoke can't show that.
    PP-OCRv6 starts from trained weights, so it reads from its first step."""
    if task.smoke or task.record or task.score:
        return None
    smoke = SMOKE_OF[task.reader]
    if done(smoke) is None:
        if left_for_owner(smoke):
            return f"blocked: {smoke.name} failed: left for the owner"
        return f"waiting for {smoke.name} to pass"
    first = FIRST_SEED.get(task.reader)
    if first is None or task == first:
        return None
    if (seed0 := done(first)) is None:
        if left_for_owner(first):
            return f"blocked: {first.name} failed: left for the owner"
        return f"waiting for {first.name} first"
    if task.reader == "crnn" and (why := m3.ctc_reads(record_of(seed0))) is not None:
        return f"blocked: {first.name} reads nothing: {why}: left for the owner"
    return None


def route_blocked() -> str | None:
    route = ((runs.read_json(m3.DECISIONS_PATH) or {}).get("ppocr_route") or {}).get("route")
    if route != "pytorch":
        return f"blocked: S6's route is {route}: PP-OCRv6 fine-tunes in Paddle, not in this chain"
    return None


def crops_root() -> Path:
    return generated_dir() / "m3" / "crops"


def pile_missing(name: str) -> str | None:
    """Why a crop pile can't be read yet, or None: make_crops.py --check
    passed on it, and a training pile's visibility (S5) was measured for
    the pile as it is (its manifest's hash)."""
    folder = crops_root() / name
    check = runs.read_json(folder / "check.json")
    if check is None:
        return f"crop pile {name}"
    if not check.get("ok"):
        return f"crop pile {name}: its check failed"
    if name in piles.VISIBILITY_FILTERED:
        measured = runs.read_json(folder / data.VISIBILITY_RECORD) or {}
        manifest = folder / "manifest.json"
        if not manifest.exists() or measured.get("manifest_sha256") != piles.sha256_file(manifest):
            return f"crop pile {name}'s visibility measure for its manifest (S5)"
    return None


def store_text_missing(names: tuple[str, ...]) -> str | None:
    """Why the store's text isn't ready, or None: the export's text.json is
    S4's frozen text made for this export (piles.store_missing), and each
    store pile among `names` was cut from that very file."""
    if why := piles.store_missing():
        return f"the store text: {why}"
    digest = piles.sha256_file(piles.store_text_path())
    for name in names:
        manifest = runs.read_json(crops_root() / name / "manifest.json") if name in piles.STORE_PILES else None
        if manifest is not None:        # a pile not made yet is pile_missing's to say
            if manifest.get("sources", {}).get("store/text.json") != digest:
                return f"the store text: crop pile {name} was cut from another store text than the export's"
    return None


def on_remote() -> bool:
    """HEAD is on origin/main as this checkout last fetched it: a pushed commit."""
    out = subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", "refs/remotes/origin/main"],
                         cwd=REPO_ROOT, capture_output=True)
    return out.returncode == 0


def code_missing() -> str | None:
    """Why the code can't run a recorded run yet, or None: a clean checkout
    at a pushed commit, the frozen parser, S5's cut-off and R1's recipe."""
    state = runs.git_state()
    if state["git_dirty"]:
        return "a clean checkout: it has uncommitted changes, and every run records its commit"
    if not on_remote():
        return "HEAD on origin/main: every run records its commit, so push it and pull it here"
    try:
        m3.check_parser()
    except RuntimeError as e:
        return str(e)
    if m3.VISIBLE_MIN is None:
        return "m3.VISIBLE_MIN, S5's cut-off"
    try:
        m3.crop_recipe_used(runs.read_json(m3.DECISIONS_PATH) or {})
    except RuntimeError:
        return "R1's crop recipe in m3-decisions.json (S2)"
    return None


def reads(task: Task) -> tuple[str, ...]:
    """The crop piles a task reads."""
    if task.score:
        return m3.SCORE_SUITES
    if task.record or task.reader == "vlm-photo":
        return ()
    return (*m3.ARMS[task.arm], *m3.CHECKPOINT_SUITES)


def data_missing(task: Task) -> str | None:
    """The data and models a task still waits for, or None."""
    names = reads(task)
    why = [w for n in names if (w := once(("pile", n), lambda n=n: pile_missing(n)))]
    unmade = [w for w in why if w.startswith("crop pile ") and " " not in w[len("crop pile "):]]
    if unmade:                          # piles not made yet: one line for them all
        why = [f"crop piles {', '.join(w[len('crop pile '):] for w in unmade)}, made and checked "
               "(make_crops.py --check, S3/S4)"] + [w for w in why if w not in unmade]
    if any(n in piles.STORE_PILES for n in names) or task.reader == "vlm-photo":
        if w := once(("store", names), lambda: store_text_missing(names)):
            why.append(w)
    pretrained = checkpoint_dir() / "pretrained"
    if task.reader == "vlm-photo":
        if not (runs.read_json(generated_dir() / "m3" / "vlm-set" / "check.json") or {}).get("ok"):
            why.append("the VLM set, checked (make_vlm_set.py --check, S7)")
        if not (expdate_dir() / "yolo" / "val.txt").exists():
            why.append("ExpDate's yolo/val.txt (real-val's photos)")
    if task.reader.startswith("vlm") and not (pretrained / "Qwen3-VL-2B-Instruct" / "config.json").exists():
        why.append("Qwen3-VL-2B-Instruct in $CHECKPOINT_DIR/pretrained (fetch_m3_models.py)")
    if task.reader == "ppocrv6" and not task.score:
        need = ppocr.ONNX_FILE if task.record else f"{ppocr.SAFETENSORS}/model.safetensors"
        if not (pretrained / need).exists():
            why.append(f"PP-OCRv6's {need} in $CHECKPOINT_DIR/pretrained (fetch_m3_models.py)")
    return "; ".join(why) or None


def waiting_for(task: Task, decisions: dict) -> str | None:
    """What a task still needs, or None if it can start: first what it
    follows (a finished run to score, a float32 stop, its smoke, its seed
    0, S6's route), then its data, then the code."""
    if task.score and m3.finished_run(task.run) is None:
        return f"waiting for m3-{task.run} to finish"
    if stopped := fp32_stopped(task):
        return f"blocked: float32 run {stopped.name} stopped: left for the owner, never retried"
    if why := gate(task):
        return why
    if task.reader == "ppocrv6" and not (task.record or task.score) and (why := route_blocked()):
        return why
    if why := data_missing(task):
        return f"waiting for {why}"
    if why := once("code", code_missing):
        return f"waiting for {why}"
    return None


def wait(current: dict) -> str | None:
    """Why a job with nothing ready should wait rather than end: another job
    runs a task that tasks here wait for (a smoke, a seed 0). Ending would
    queue a replacement that would find the same and end too."""
    for task, state in current.items():
        if state.status == "claimed" and any(
                s.status == "waiting" and s.note.startswith(f"waiting for {task.name} ")
                for s in current.values()):
            return f"job {state.note.rsplit(' ', 1)[-1]} runs {task.name}, which other tasks wait for"
    return None


# --- Running a task -------------------------------------------------------------------------------

def command(task: Task) -> list[str]:
    if task.reader in m3.PHONE_READERS:
        cmd = [sys.executable, "scripts/train_reader.py", "--reader", task.reader, "--arm", task.arm,
               "--seed", str(task.seed), "--name", f"m3-{task.run}"]
        return cmd + (["--budget", str(m3.SMOKE_BUDGET)] if task.smoke else [])
    cmd = [sys.executable, "scripts/train_vlm.py", "train", "--seed", str(task.seed)]
    return cmd + (["--task", "crops"] if task.reader == "vlm-crop" else []) + (["--smoke"] if task.smoke else [])


def smoke_failure(task: Task) -> str | None:
    """Why a smoke that ran to its end didn't pass, from its newest attempt."""
    attempts = m3.run_dirs(task.run)
    why = smoke_verdict(task, record_of(attempts[-1])) if attempts else "no record of it"
    return f"the smoke didn't pass: {why}" if why else None


def train_crnn(task: Task, cmd: list[str]) -> str | None:
    """A CRNN run, and once in float32 if a non-finite step stops it. Never
    in bf16 again once a float32 attempt exists (waiting_for leaves a
    stopped one to the owner; a running one is another job's claim)."""
    if attempts := fp32_attempts(task):
        return f"a float32 attempt, {attempts[-1][0].name}, exists: not run again, here or in bf16"
    first = nan_attempt(task)
    if first is None:
        why = CHAIN.train(cmd, task.run)
        first = nan_attempt(task) if why else None
        if first is None:
            return why
        chain.log(f"[retry] {task.name}: a non-finite step stopped {first.name} in bf16: once more in float32")
    return CHAIN.train([*cmd, "--no-amp", "--retry-of", first.name], task.run)


def write_off_the_shelf() -> Path:
    """PP-OCRv6 small off the shelf, m3-ppocrv6-off: a record that names the
    official ONNX file (checked by its SHA-256) and R1's padding, and says
    finished; nothing trained. score_reader.py reads it as any run."""
    path = ppocr.checked(ppocr.pretrained() / ppocr.ONNX_FILE, ppocr.ONNX_SHA256)
    pad = m3.crop_recipe_used(runs.read_json(m3.DECISIONS_PATH) or {})["pad"]
    run_dir = runs.start_run("m3-ppocrv6-off", {"reader": "ppocrv6", "arm": None, "trained": False, "pad": pad,
                                                "onnx": str(path)})
    runs.update_run(run_dir, status="finished",
                    export={"onnx": str(path), "sha256": ppocr.ONNX_SHA256, "passed": True, "parity": None,
                            "note": "the official file as it ships: nothing exported"})
    return run_dir


def run_task(task: Task, decisions: dict) -> str | None:
    """Run one task; None if it succeeded, else why it failed."""
    if task.score:
        return chain.score([sys.executable, "scripts/score_reader.py", "--reader", task.run], SCORE_TIMEOUT)
    if task.record:
        try:
            write_off_the_shelf()
        except Exception as e:          # the task's failure, recorded as a run's would be
            return f"the record failed: {e!r}"
        return None
    cmd = command(task)
    why = train_crnn(task, cmd) if task.reader == "crnn" else CHAIN.train(cmd, task.run)
    return why or (smoke_failure(task) if task.smoke else None)


# --- Main ------------------------------------------------------------------------------------------

def first(task: Task) -> bool:
    return task.smoke or task.seed == 0 and task.arm == "all" and not task.record


GROUPS = (("first: the smokes, seed 0 of each reader, the VLM's two arms",
           lambda t: not t.score and first(t)),
          ("then: the CRNN's other runs, PP-OCRv6's other seeds, PP-OCRv6 off the shelf",
           lambda t: not t.score and not first(t)),
          ("scoring: every CTC run on every crop suite (suites.json)", lambda t: t.score))


def summary(decisions: dict) -> str:
    """The dry run's line of decisions."""
    parts = []
    if "crop_recipe" in decisions:
        used = m3.crop_recipe_used(decisions)
        parts.append(f"R1 pad {used['pad']:g}, turning {'on' if used['turn'] else 'off'}"
                     + (" (the owner's departure)" if used["departures"] else ""))
    if "ppocr_route" in decisions:
        parts.append(f"S6's route {decisions['ppocr_route']['route']}")
    if "band" in decisions:
        parts.append(f"band {decisions['band']['band']}")
    if "R2" in decisions:
        parts.append(f"R2 {decisions['R2']['arm']}")
        parts.append(f"R3 {decisions['R3']['reader'] or 'no reader passed the guard'}" if "R3" in decisions
                     else "R3 waits for PP-OCRv6's seeds and the laptop's milliseconds a crop (S10)")
    return ", ".join(parts) or "none yet"


CHAIN = chain.Chain(milestone="m3", title="M3", gpu_script=GPU_SCRIPT, job_name=JOB_NAME,
                    tasks=task_list, done=done, waiting_for=waiting_for, run_task=run_task,
                    decide=m3.decisions, run_dirs=m3.run_dirs, groups=GROUPS, summary=summary,
                    wait=wait, wait_limit=WAIT_LIMIT, wait_poll=WAIT_POLL,
                    measure=runs.read_progress, unit="step", width=28)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="print every task's state; run, claim and write nothing")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    claims = slurm.Claims(CHAIN.claims_dir(), job)
    if args.dry_run:
        CHAIN.dry_run(claims)
        return
    if job is None:
        raise SystemExit("m3_chain.py runs inside a Slurm job; elsewhere, use --dry-run")
    CHAIN.run_job(job, claims)


if __name__ == "__main__":
    main()
