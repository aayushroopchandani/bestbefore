"""M3's GPU chain (scripts/m3_chain.py, docs/m3-date-reader.md, "The chain"
and S9), on a made-up cluster: its order, what each task waits for (each
crop pile, the store text, the code), the smokes before their fine-tunes,
seed 0 first, a CRNN run stopped as non-finite run again once in float32,
the commands, the dry run and the job scripts."""
import json
from pathlib import Path

import pytest

from bestbefore import chain, m3, runs, slurm, store_text
from bestbefore.reader import data, piles, ppocr

REPO = Path(__file__).resolve().parents[1]

TRAINING = ["m3-crnn-smoke", "m3-crnn-all-s0", "m3-ppocrv6-ft-s0", "m3-vlm-smoke", "m3-vlm-ft-s0",
            "m3-vlm-crop-smoke", "m3-vlm-crop-ft-s0", "m3-crnn-all-s1", "m3-crnn-all-s2",
            "m3-crnn-exp+gen-s0", "m3-crnn-exp+gen-s1", "m3-crnn-exp+gen-s2",
            "m3-crnn-exp-s0", "m3-crnn-exp-s1", "m3-crnn-exp-s2", "m3-ppocrv6-ft-s1", "m3-ppocrv6-ft-s2",
            "m3-ppocrv6-off"]
CTC_RUNS = [n for n in TRAINING if n not in ("m3-crnn-smoke", "m3-vlm-smoke", "m3-vlm-ft-s0",
                                              "m3-vlm-crop-smoke", "m3-vlm-crop-ft-s0")]


def write(path: Path, content) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


@pytest.fixture
def cluster(tmp_path, monkeypatch, load_script):
    """The cluster as S9 finds it: every crop pile made and checked (the
    training piles measured), the store export with S4's frozen text, the
    VLM set, the pretrained models, R1 and S6's route decided, a clean
    checkout on origin/main; no M3 run yet. Returns the chain's script."""
    monkeypatch.setenv("GENERATED_DIR", str(tmp_path / "generated"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("EXPDATE_DIR", str(tmp_path / "expdate"))
    monkeypatch.setenv("STORE_TRAIN_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(m3, "DECISIONS_PATH", tmp_path / "runs" / "m3-decisions.json")
    monkeypatch.setattr(m3, "LAPTOP_MS_PATH", tmp_path / "runs" / "m3-laptop-ms.json")
    write(m3.DECISIONS_PATH, {"crop_recipe": {"pad": 0.0, "turn": False, "run": "r1-run"},
                              "ppocr_route": {"route": "pytorch"}})
    # the store export, its text.json S4's, made from the frozen text for this export
    manifest = write(tmp_path / "store" / "manifest.json", {"photos": {}})
    text = write(tmp_path / "store" / "text.json", {"version": "text", "text_sha256": store_text.TEXT_SHA256,
                                                     "export_manifest_sha256": piles.sha256_file(manifest)})
    for name in (*piles.JOB_PILES, *piles.STORE_PILES):
        folder = tmp_path / "generated" / "m3" / "crops" / name
        sources = {"store/text.json": piles.sha256_file(text)} if name in piles.STORE_PILES else {}
        m = write(folder / "manifest.json", {"pile": name, "sources": sources})
        write(folder / "check.json", {"pile": name, "ok": True, "issues": []})
        if name in piles.VISIBILITY_FILTERED:
            write(folder / data.VISIBILITY_RECORD, {"manifest_sha256": piles.sha256_file(m)})
    write(tmp_path / "generated" / "m3" / "vlm-set" / "check.json", {"ok": True, "issues": []})
    write(tmp_path / "expdate" / "yolo" / "val.txt", "./images/real-train/v.jpg\n")
    pretrained = tmp_path / "ckpt" / "pretrained"
    write(pretrained / ppocr.SAFETENSORS / "model.safetensors", "weights")
    onnx = write(pretrained / ppocr.ONNX_FILE, "the official file")
    monkeypatch.setattr(ppocr, "ONNX_SHA256", piles.sha256_file(onnx))
    write(pretrained / "Qwen3-VL-2B-Instruct" / "config.json", "{}")
    script = load_script("m3_chain")
    monkeypatch.setattr(script.runs, "git_state", lambda: {"git_commit": "c0ffee", "git_dirty": False})
    monkeypatch.setattr(script, "on_remote", lambda: True)
    return script


def states(script, live=frozenset()) -> dict:
    claims = slurm.Claims(script.CHAIN.claims_dir(), "75000")
    return {t.name: s for t, s in script.CHAIN.states(script.CHAIN.decide(), claims, set(live)).items()}


def finish(name: str, **fields) -> Path:
    """A finished attempt at run m3-<name>: a CTC run's (trained, exported,
    reading) by default."""
    run_dir = runs.start_run(f"m3-{name}", {"amp": True, "reader": "crnn", "pad": 0.0})
    runs.update_run(run_dir, **({"result": {"history": [{"loss": 6.0}, {"loss": 3.0}],
                                            "best": {"step": 100, "pooled": 0.5}},
                                  "export": {"passed": True, "onnx": "/x.onnx"}} if not fields else fields))
    return run_dir


def test_the_task_list_is_the_plans_order(load_script):
    """The CRNN smoke first, seed 0 of each reader before the other seeds,
    each VLM smoke before its fine-tune, the crop arm after the photo arm;
    then every CTC run's scoring."""
    script = load_script("m3_chain")
    assert [t.name for t in script.TASKS if not t.score] == TRAINING
    assert [t.name for t in script.TASKS if t.score] == [f"score-{n}" for n in CTC_RUNS]
    ready = {t: chain.State("ready") for t in script.TASKS if not t.score}
    order = []
    while (task := script.CHAIN.pick(ready, 72 * 3600)) is not None:
        order.append(task.name)
        del ready[task]
    assert order == TRAINING
    # scoring goes first once it is ready, as in M2
    both = {script.TASKS[1]: chain.State("ready"), script.TASKS[-1]: chain.State("ready")}
    assert script.CHAIN.pick(both, 72 * 3600).score


def test_at_first_the_smokes_and_the_record_are_ready_the_rest_wait_for_them(cluster):
    current = states(cluster)
    assert [n for n, s in current.items() if s.status == "ready"] == [
        "m3-crnn-smoke", "m3-vlm-smoke", "m3-vlm-crop-smoke", "m3-ppocrv6-off"]
    for name in ("m3-crnn-all-s0", "m3-ppocrv6-ft-s0", "m3-crnn-exp-s2", "m3-ppocrv6-ft-s1"):
        assert current[name].note == "waiting for m3-crnn-smoke to pass", name
    assert current["m3-vlm-ft-s0"].note == "waiting for m3-vlm-smoke to pass"
    assert current["m3-vlm-crop-ft-s0"].note == "waiting for m3-vlm-crop-smoke to pass"
    assert current["score-m3-crnn-all-s0"].note == "waiting for m3-crnn-all-s0 to finish"


def test_once_the_smoke_passes_seed_0_comes_before_the_other_seeds(cluster):
    finish("crnn-smoke-gpu")
    current = states(cluster)
    assert current["m3-crnn-smoke"].status == "done"
    assert current["m3-crnn-all-s0"].status == "ready" and current["m3-ppocrv6-ft-s0"].status == "ready"
    for name in ("m3-crnn-all-s1", "m3-crnn-exp+gen-s0", "m3-crnn-exp-s2"):
        assert current[name].note == "waiting for m3-crnn-all-s0 first", name
    assert current["m3-ppocrv6-ft-s2"].note == "waiting for m3-ppocrv6-ft-s0 first"
    finish("crnn-all-s0")
    current = states(cluster)
    assert all(current[n].status == "ready" for n in ("m3-crnn-all-s1", "m3-crnn-exp-s2", "score-m3-crnn-all-s0"))


def test_the_crnns_other_runs_wait_until_seed_0_reads(cluster):
    """A CRNN run can finish (trained, exported, its parity passed) reading
    nothing: S9's CPU rehearsal's smoke did, on CTC's plateau. So the CRNN's
    other 8 runs start only once seed 0 reads; its scoring still runs, and
    PP-OCRv6, which starts from trained weights, keeps its own gate."""
    finish("crnn-smoke-gpu")
    seed0 = finish("crnn-all-s0", result={"history": [{"loss": 5.2}, {"loss": 3.2}],
                                          "best": {"step": 19, "pooled": 0.0}},
                   export={"passed": True, "parity": 1.0, "onnx": "/x.onnx"})
    current = states(cluster)
    assert current["m3-crnn-all-s0"].status == "done"
    why = ("blocked: m3-crnn-all-s0 reads nothing: no evaluation read a crop exactly "
           "(best pooled exact 0.000, step 19): left for the owner")
    for name in ("m3-crnn-all-s1", "m3-crnn-all-s2", "m3-crnn-exp+gen-s0", "m3-crnn-exp-s2"):
        assert current[name] == chain.State("blocked", why), name
    assert current["score-m3-crnn-all-s0"].status == "ready"
    assert current["m3-ppocrv6-ft-s0"].status == "ready"
    assert current["m3-ppocrv6-ft-s1"].note == "waiting for m3-ppocrv6-ft-s0 first"
    runs.update_run(seed0, result={"history": [{"loss": 5.2}, {"loss": 0.9}], "best": {"step": 3900, "pooled": 0.62}})
    current = states(cluster)
    assert all(current[n].status == "ready" for n in ("m3-crnn-all-s1", "m3-crnn-exp+gen-s0", "m3-crnn-exp-s2"))


def test_a_smoke_that_failed_leaves_its_fine_tunes_to_the_owner(cluster):
    for task in ("m3-crnn-smoke", "m3-vlm-smoke"):
        for why in ("train_reader.py exited with 1", "the smoke didn't pass: its loss didn't fall"):
            cluster.CHAIN.record_failure(cluster.NAMED[task], why, "75000")
    current = states(cluster)
    assert current["m3-crnn-smoke"].status == "failed"
    for name in ("m3-crnn-all-s0", "m3-ppocrv6-ft-s0", "m3-crnn-exp-s1"):
        assert current[name] == chain.State("blocked", "blocked: m3-crnn-smoke failed: left for the owner"), name
    assert current["m3-vlm-ft-s0"] == chain.State("blocked", "blocked: m3-vlm-smoke failed: left for the owner")
    assert current["m3-vlm-crop-smoke"].status == "ready"              # the crop arm has its own smoke


def test_a_smoke_that_trained_but_didnt_pass_is_not_done(cluster, monkeypatch):
    def train(cmd, run):          # a CRNN smoke that trains and exports, its loss flat
        finish("crnn-smoke-gpu", result={"history": [{"loss": 3.2}, {"loss": 3.3}]},
               export={"passed": True, "onnx": "/x.onnx"})
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", lambda self, cmd, run: train(cmd, run))
    why = cluster.run_task(cluster.NAMED["m3-crnn-smoke"], {})
    assert why.startswith("the smoke didn't pass: its loss didn't fall")
    assert states(cluster)["m3-crnn-smoke"].status == "ready"           # tried again once, then the owner's


@pytest.mark.parametrize("missing, waits, fine", [
    ("gen", ["m3-crnn-smoke", "m3-vlm-crop-smoke"], ["m3-vlm-smoke", "m3-ppocrv6-off"]),
    ("synth-val-v2", ["m3-crnn-smoke", "m3-vlm-crop-smoke"], ["m3-vlm-smoke"]),
    ("store", ["m3-crnn-smoke", "m3-vlm-crop-smoke"], ["m3-vlm-smoke"]),
])
def test_readiness_waits_for_each_crop_pile(cluster, missing, waits, fine):
    folder = Path(cluster.crops_root()) / missing
    (folder / "check.json").unlink()
    current = states(cluster)
    for name in waits:
        assert current[name].status == "waiting" and "crop piles" in current[name].note, name
        assert f"{missing}, made and checked" in current[name].note or f"{missing}," in current[name].note, name
    for name in fine:
        assert current[name].status == "ready", name
    write(folder / "check.json", {"ok": False, "issues": ["12 records, the manifest says 13"]})
    assert "its check failed" in states(cluster)[waits[0]].note
    if missing in piles.VISIBILITY_FILTERED:
        write(folder / "check.json", {"ok": True})
        write(folder / data.VISIBILITY_RECORD, {"manifest_sha256": "another manifest's"})
        assert "visibility" in states(cluster)[waits[0]].note


def test_scoring_waits_for_every_suite(cluster):
    finish("crnn-smoke-gpu")
    finish("crnn-all-s0")
    assert states(cluster)["score-m3-crnn-all-s0"].status == "ready"
    for suite in ("real-val-rot180", "store-train"):
        (Path(cluster.crops_root()) / suite / "check.json").unlink()
        assert suite in states(cluster)["score-m3-crnn-all-s0"].note


def test_readiness_waits_for_the_store_text(cluster, tmp_path, monkeypatch):
    finish("crnn-smoke-gpu")
    finish("crnn-all-s0")
    text = tmp_path / "store" / "text.json"
    record = json.loads(text.read_text())
    write(text, {**record, "text_sha256": "a text never frozen"})
    current = states(cluster)
    for name in ("m3-crnn-all-s1", "m3-ppocrv6-ft-s0", "m3-vlm-smoke", "m3-vlm-crop-smoke", "score-m3-crnn-all-s0"):
        assert "store text" in current[name].note, name
    assert current["m3-crnn-exp-s0"].status == "ready"               # `exp` and `exp+gen` never read the store
    # a store pile cut from another text than the export's
    write(text, record)
    manifest = Path(cluster.crops_root()) / "store-val" / "manifest.json"
    write(manifest, {"pile": "store-val", "sources": {"store/text.json": "another text's"}})
    write(manifest.parent / "check.json", {"ok": True})
    assert "store-val was cut from another store text" in states(cluster)["score-m3-crnn-all-s0"].note
    assert states(cluster)["m3-crnn-all-s1"].status == "ready"       # store-val isn't a training pile


FIRST_READY = ("m3-crnn-smoke", "m3-vlm-smoke", "m3-vlm-crop-smoke", "m3-ppocrv6-off")


def test_readiness_waits_for_the_code(cluster, monkeypatch):
    """Every run records its commit: nothing starts unless the checkout is
    clean at a commit on origin/main, with the parser the frozen one."""
    def notes():
        current = states(cluster)
        return [current[n] for n in FIRST_READY]
    monkeypatch.setattr(cluster.runs, "git_state", lambda: {"git_commit": "c0ffee", "git_dirty": True})
    assert all(s.status == "waiting" and "uncommitted" in s.note for s in notes())
    monkeypatch.setattr(cluster.runs, "git_state", lambda: {"git_commit": "c0ffee", "git_dirty": False})
    monkeypatch.setattr(cluster, "on_remote", lambda: False)
    assert all(s.status == "waiting" and "origin/main" in s.note for s in notes())
    monkeypatch.setattr(cluster, "on_remote", lambda: True)
    monkeypatch.setattr(m3, "PARSE_SHA256", "f" * 64)
    assert all(s.status == "waiting" and "parse.py" in s.note for s in notes())


def test_readiness_waits_for_r1_the_cut_off_and_s6s_route(cluster, monkeypatch):
    finish("crnn-smoke-gpu")
    write(m3.DECISIONS_PATH, {"ppocr_route": {"route": "pytorch"}})
    assert "R1's crop recipe" in states(cluster)["m3-crnn-all-s0"].note
    write(m3.DECISIONS_PATH, {"crop_recipe": {"pad": 0.0, "turn": False, "run": "r1-run"},
                              "ppocr_route": {"route": "paddle"}})
    current = states(cluster)
    assert current["m3-ppocrv6-ft-s0"] == chain.State(
        "blocked", "blocked: S6's route is paddle: PP-OCRv6 fine-tunes in Paddle, not in this chain")
    assert current["m3-crnn-all-s0"].status == "ready"
    monkeypatch.setattr(m3, "VISIBLE_MIN", None)
    assert "VISIBLE_MIN" in states(cluster)["m3-crnn-all-s0"].note


def test_readiness_waits_for_the_pretrained_models_and_the_vlm_set(cluster, tmp_path):
    (tmp_path / "ckpt" / "pretrained" / "Qwen3-VL-2B-Instruct" / "config.json").unlink()
    (tmp_path / "generated" / "m3" / "vlm-set" / "check.json").unlink()
    current = states(cluster)
    assert "Qwen3-VL-2B" in current["m3-vlm-smoke"].note and "VLM set" in current["m3-vlm-smoke"].note
    assert "Qwen3-VL-2B" in current["m3-vlm-crop-smoke"].note and "VLM set" not in current["m3-vlm-crop-smoke"].note
    (tmp_path / "ckpt" / "pretrained" / ppocr.ONNX_FILE).unlink()
    assert "PP-OCRv6" in states(cluster)["m3-ppocrv6-off"].note


# --- Running tasks ------------------------------------------------------------------------------

def test_each_kind_of_task_runs_as_planned(cluster, monkeypatch):
    asked = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", lambda self, cmd, run: asked.append(cmd[1:]))
    monkeypatch.setattr(cluster.chain, "score", lambda cmd, timeout: asked.append(cmd[1:]))
    monkeypatch.setattr(cluster, "smoke_failure", lambda task: None)
    for name in ("m3-crnn-smoke", "m3-crnn-exp+gen-s1", "m3-ppocrv6-ft-s0", "m3-vlm-smoke", "m3-vlm-ft-s0",
                 "m3-vlm-crop-smoke", "m3-vlm-crop-ft-s0", "score-m3-crnn-all-s2", "score-m3-ppocrv6-off"):
        cluster.run_task(cluster.NAMED[name], {})
    assert asked == [
        ["scripts/train_reader.py", "--reader", "crnn", "--arm", "all", "--seed", "0", "--name", "m3-crnn-smoke-gpu",
         "--budget", "100000"],
        ["scripts/train_reader.py", "--reader", "crnn", "--arm", "exp+gen", "--seed", "1", "--name",
         "m3-crnn-exp+gen-s1"],
        ["scripts/train_reader.py", "--reader", "ppocrv6", "--arm", "all", "--seed", "0", "--name",
         "m3-ppocrv6-ft-s0"],
        ["scripts/train_vlm.py", "train", "--seed", "0", "--smoke"],
        ["scripts/train_vlm.py", "train", "--seed", "0"],
        ["scripts/train_vlm.py", "train", "--seed", "0", "--task", "crops", "--smoke"],
        ["scripts/train_vlm.py", "train", "--seed", "0", "--task", "crops"],
        ["scripts/score_reader.py", "--reader", "crnn-all-s2"],
        ["scripts/score_reader.py", "--reader", "ppocrv6-off"]]
    assert m3.SMOKE_BUDGET == 100_000                                 # 1% of the CRNN's budget


def test_pp_ocrv6_off_the_shelf_is_a_record_of_the_official_file(cluster, tmp_path):
    assert cluster.run_task(cluster.NAMED["m3-ppocrv6-off"], {}) is None
    run_dir = m3.finished_run("ppocrv6-off")
    record = json.loads((run_dir / "run.json").read_text())
    assert record["config"]["reader"] == "ppocrv6" and record["config"]["pad"] == 0.0
    assert record["config"]["trained"] is False
    assert record["export"]["onnx"] == str(tmp_path / "ckpt" / "pretrained" / ppocr.ONNX_FILE)
    assert record["export"]["sha256"] == ppocr.ONNX_SHA256
    assert states(cluster)["m3-ppocrv6-off"].status == "done"
    assert states(cluster)["score-m3-ppocrv6-off"].status == "ready"


def nan_train(outcomes: list, calls: list):
    """A stand-in for Chain.train: each call makes an attempt's record as
    train_reader.py and the chain would, by the next outcome: "nan" (a
    non-finite step stopped it), "fails", or "ok"."""
    def train(self, cmd, run):
        calls.append(cmd[1:])
        amp = "--no-amp" not in cmd
        retry_of = cmd[cmd.index("--retry-of") + 1] if "--retry-of" in cmd else None
        run_dir = runs.start_run(f"m3-{run}", {"amp": amp, "reader": "crnn", "pad": 0.0, "retry_of": retry_of})
        runs.RUNS_DIR.joinpath(run_dir.name).rename(runs.RUNS_DIR / f"2026120{len(calls)}-000000-m3-{run}")
        run_dir = runs.RUNS_DIR / f"2026120{len(calls)}-000000-m3-{run}"
        outcome = outcomes.pop(0)
        if outcome == "nan":
            runs.update_run(run_dir, failed={"non_finite": {"step": 34}}, status="failed",
                            failure="train_reader.py exited with 1")
            return "train_reader.py exited with 1"
        if outcome == "fails":
            runs.update_run(run_dir, status="failed", failure="train_reader.py exited with 1")
            return "train_reader.py exited with 1"
        runs.update_run(run_dir, result={"history": [{"loss": 6.0}, {"loss": 2.0}],
                                         "best": {"step": 100, "pooled": 0.5}},
                        export={"passed": True, "onnx": "/x.onnx"})
        return None
    return train


def test_a_crnn_run_stopped_as_non_finite_runs_again_once_in_float32(cluster, monkeypatch):
    finish("crnn-smoke-gpu")
    calls = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["nan", "ok"], calls))
    assert cluster.run_task(cluster.NAMED["m3-crnn-all-s0"], {}) is None
    first, second = m3.run_dirs("crnn-all-s0")
    assert "--no-amp" not in calls[0] and calls[1][-3:] == ["--no-amp", "--retry-of", first.name]
    record = json.loads((second / "run.json").read_text())
    # the second names the first
    assert record["config"]["amp"] is False and record["config"]["retry_of"] == first.name
    assert json.loads((first / "run.json").read_text())["failed"]["non_finite"]               # both stay recorded
    assert states(cluster)["m3-crnn-all-s0"].status == "done"


def test_a_float32_run_that_stops_is_left_for_the_owner(cluster, monkeypatch):
    finish("crnn-smoke-gpu")
    calls = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["nan", "fails"], calls))
    why = cluster.run_task(cluster.NAMED["m3-crnn-all-s0"], {})
    assert why == "train_reader.py exited with 1" and len(calls) == 2
    cluster.CHAIN.record_failure(cluster.NAMED["m3-crnn-all-s0"], why, "75000")
    current = states(cluster)
    second = m3.run_dirs("crnn-all-s0")[-1].name
    assert current["m3-crnn-all-s0"] == chain.State(
        "blocked", f"blocked: float32 run {second} stopped: left for the owner, never retried")
    assert current["m3-crnn-all-s1"].status == "blocked"            # the other seeds wait for the owner too


def test_a_job_that_ended_after_the_nan_starts_with_the_float32_retry(cluster, monkeypatch):
    finish("crnn-smoke-gpu")
    calls = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["nan"], calls))
    nan = cluster.CHAIN.train(["python", "scripts/train_reader.py"], "crnn-all-s1")   # an earlier job's attempt
    assert nan and states(cluster)["m3-crnn-all-s1"].status in ("waiting", "ready")
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["ok"], calls))
    finish("crnn-all-s0")
    assert cluster.run_task(cluster.NAMED["m3-crnn-all-s1"], {}) is None
    assert calls[-1][-3:] == ["--no-amp", "--retry-of", m3.run_dirs("crnn-all-s1")[0].name] and len(calls) == 2


def test_only_the_crnn_is_retried_in_float32(cluster, monkeypatch):
    finish("crnn-smoke-gpu")
    calls = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["nan"], calls))
    assert cluster.run_task(cluster.NAMED["m3-ppocrv6-ft-s0"], {}) == "train_reader.py exited with 1"
    assert len(calls) == 1


# --- The chain's records, the watchdog, the dry run, the job scripts ----------------------------

def test_the_watchdog_reads_m3s_progress_files(cluster):
    assert cluster.CHAIN.measure is runs.read_progress and cluster.CHAIN.unit == "step"
    assert cluster.CHAIN.stall == chain.STALL                       # 2 hours without a step
    run_dir = finish("vlm-ft-s0", ended="now")
    runs.Progress(run_dir)(812, 1521)
    assert cluster.CHAIN.measure(run_dir) == (True, 812)


def test_checkpoints_are_kept_by_the_public_suites_only():
    """Decision 17: a run keeps its checkpoint by real-val and synth-val-v2;
    store-val only decides between runs (R2, R3)."""
    from bestbefore.reader import train
    assert m3.CHECKPOINT_SUITES == ("real-val", "synth-val-v2")
    assert not set(m3.CHECKPOINT_SUITES) & set(piles.PRIVATE)
    assert train.Config().suites == m3.CHECKPOINT_SUITES
    assert "for name in m3.CHECKPOINT_SUITES" in (REPO / "scripts" / "train_vlm.py").read_text()


def test_decisions_keep_what_s2_and_s6_wrote(cluster):
    cluster.CHAIN.save(cluster.CHAIN.decide())
    saved = json.loads(m3.DECISIONS_PATH.read_text())
    assert saved["crop_recipe"]["run"] == "r1-run" and saved["ppocr_route"]["route"] == "pytorch"


def test_m3s_chain_keeps_its_own_records_and_writes_nothing_in_a_dry_run(cluster, tmp_path, capsys):
    chain_ = cluster.CHAIN
    assert (chain_.claims_dir(), chain_.failures_dir(), chain_.decisions_path()) == (
        runs.RUNS_DIR / "m3-claims", runs.RUNS_DIR / "m3-failures", m3.DECISIONS_PATH)
    before = sorted((p, p.stat().st_mtime) for p in tmp_path.rglob("*"))
    chain_.dry_run(slurm.Claims(chain_.claims_dir(), None))
    assert sorted((p, p.stat().st_mtime) for p in tmp_path.rglob("*")) == before
    out = capsys.readouterr().out
    assert out.startswith("first: the smokes, seed 0 of each reader, the VLM's two arms\n"
                          f"  {'m3-crnn-smoke':28s} ready")
    assert out.endswith("decisions: R1 pad 0, turning off, S6's route pytorch\n")


def test_the_decisions_file_is_m3s_own_on_the_cluster(load_script):
    script = load_script("m3_chain")
    assert script.CHAIN.decisions_path() == m3.DECISIONS_PATH == runs.RUNS_DIR / "m3-decisions.json"


def test_the_job_scripts_run_this_chain_offline(load_script):
    script = load_script("m3_chain")
    sbatch = (REPO / "slurm" / "m3_gpu.sbatch").read_text()
    chain_sh = (REPO / "slurm" / "m3_chain.sh").read_text()
    assert script.GPU_SCRIPT == "slurm/m3_gpu.sbatch" and f"#SBATCH --job-name={script.JOB_NAME}\n" in sbatch
    for line in ("#SBATCH --partition=gpu\n", "#SBATCH --gres=gpu:1\n", "#SBATCH --cpus-per-task=24\n",
                 "#SBATCH --mem=96G\n", "#SBATCH --time=3-00:00:00\n", "exec bash slurm/m3_chain.sh\n"):
        assert line in sbatch
    assert chain_sh.rstrip().endswith("python scripts/m3_chain.py")
    for needed in ("module load Python/3.11.11", "source .venv/bin/activate", "HF_HUB_OFFLINE=1",
                   "TRANSFORMERS_OFFLINE=1", "OMP_WAIT_POLICY=PASSIVE", 'OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"',
                   "torch.cuda.is_available()"):
        assert needed in chain_sh, needed
    assert "/dev/stderr" not in chain_sh                             # tee truncates the job's log (CLAUDE.md)


def test_a_second_job_waits_while_the_first_runs_what_it_needs(cluster):
    """With two M3 jobs, one that finds nothing ready while the other runs
    a task the rest wait for (a smoke, a seed 0) waits for it rather than
    ending and queueing a replacement that would end at once."""
    assert cluster.CHAIN.wait_limit >= 2 * 3.0 * 3600 / 2 and cluster.CHAIN.wait_poll == 600
    smoke = cluster.NAMED["m3-crnn-smoke"]
    busy = {smoke: chain.State("claimed", "claimed by job 75001"),
            cluster.NAMED["m3-crnn-all-s0"]: chain.State("waiting", "waiting for m3-crnn-smoke to pass")}
    assert cluster.wait(busy) == "job 75001 runs m3-crnn-smoke, which other tasks wait for"
    idle = {**busy, smoke: chain.State("failed", "failed 2 times")}
    assert cluster.wait(idle) is None


def test_the_pull_brings_m3s_records_and_never_its_checkpoints():
    """pull_cluster_results.sh: JSON and logs only; nothing of
    $CHECKPOINT_DIR/m3/, where the store's per-crop rows, the VLM's store
    answers, adapters and weights stay (S9)."""
    pull = (REPO / "scripts" / "pull_cluster_results.sh").read_text()
    code = [line for line in pull.splitlines() if not line.lstrip().startswith("#")]
    assert "for milestone in m2 m2b; do" in code                    # results.csv: M2's and M2b's only
    assert not any("m3" in line and "checkpoints" in line for line in code)
    assert "--include '*.json' --exclude '*'" in pull and "-m(1|2|2b|3)-" in pull


def test_a_float32_attempt_killed_midway_is_left_for_the_owner_too(cluster, monkeypatch):
    """A job killed while its float32 retry ran (its time limit, a node)
    leaves no failure in the record: once it has written nothing for the
    watchdog's 2 hours it counts as stopped, and nothing goes back to bf16."""
    import os
    import time
    finish("crnn-smoke-gpu")
    calls = []
    monkeypatch.setattr(cluster.CHAIN.__class__, "train", nan_train(["nan"], calls))
    cluster.CHAIN.train(["python", "scripts/train_reader.py"], "crnn-all-s0")
    killed = runs.start_run("m3-crnn-all-s0", {"amp": False, "reader": "crnn", "pad": 0.0})
    runs.Progress(killed)(5000, 39062)
    assert states(cluster)["m3-crnn-all-s0"].status == "ready"       # fresh: running elsewhere, claimed there
    assert cluster.run_task(cluster.NAMED["m3-crnn-all-s0"], {}).startswith("a float32 attempt")
    assert len(calls) == 1                                            # never back to bf16
    old = time.time() - chain.STALL - 60
    for f in killed.iterdir():
        os.utime(f, (old, old))
    assert states(cluster)["m3-crnn-all-s0"] == chain.State(
        "blocked", f"blocked: float32 run {killed.name} stopped: left for the owner, never retried")
