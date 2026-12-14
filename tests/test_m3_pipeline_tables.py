"""M3 S12's tables (experiments/m3-pipeline/understanding.py, summarise.py)
on made-up records: the understanding table photo by photo, and the README
block's R4 to R6 against m3-decisions.json."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from bestbefore import m3, runs

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "m3-pipeline"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"m3_pipeline_{name}", EXPERIMENT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pipe_row(key, how, truth, tag, score, claimed, lost, no_strip=None):
    answer = {"score": score, "claimed": claimed, "lost": lost}
    return {"key": key, "how": how, "truth": truth, "tag": tag,
            "answers": {"0.2": {**answer, "no_strip": no_strip or answer}}}


def photo_row(key, truth, said, confidence):
    return {"key": key, "truth": None if truth is None else {"expiry": truth, "mfg": None},
            "answer": {"expiry": said, "mfg": None}, "confidence": confidence}


def test_the_understanding_table_photo_by_photo():
    u = load("understanding")
    pipe = [pipe_row("s/1", "printed", "2027-03", "clean", "right", True, "right"),
            pipe_row("s/2", "printed", "2027-04", "sideways", "none", False, "detector"),
            pipe_row("s/3", "printed", "2027-05", "clean", "right", True, "right"),
            pipe_row("s/4", "printed", "2027-06", "clean", "wrong", True, "reader"),
            pipe_row("s/5", "derived", "2027-07", "clean", "right", True, "right",
                     no_strip={"score": "none", "claimed": False, "lost": "derived"}),
            pipe_row("s/6", "none", None, "other-face", None, True, "role")]
    photo = [photo_row("s/1", "2027-03", "2027-03", 0.9), photo_row("s/2", "2027-04", "2027-04", 0.9),
             photo_row("s/3", "2027-05", "2027-05", 0.3),          # under the photo arm's R4: none
             photo_row("s/4", "2027-06", "2027-01", 0.9), photo_row("s/5", "2027-07", "2027-07", 0.9),
             photo_row("s/6", None, None, None)]
    got = u.compare(pipe, photo, 0.2, True, 0.5)
    p = got["groups"]["printed"]
    assert (p["n"], p["both"], p["only_pipeline"], p["only_photo"], p["neither"]) == (4, 1, 1, 1, 1)
    assert p["lost_where"]["only_photo"] == {"detector": 1} and p["photo_outcome"]["only_pipeline"] == {"none": 1}
    assert p["photo_outcome"]["neither"] == {"wrong": 1} and p["lost_where"]["neither"] == {"reader": 1}
    assert got["groups"]["printed:sideways"]["only_photo"] == 1
    assert got["groups"]["derived"]["both"] == 1
    assert got["no_expiry_claims"] == {"n": 1, "both": 0, "only_pipeline": 1, "only_photo": 0, "neither": 0}
    # before the strip, the derived photo is the photo arm's alone
    assert u.compare(pipe, photo, 0.2, False, 0.5)["groups"]["derived"]["only_photo"] == 1
    with pytest.raises(SystemExit):
        u.compare(pipe, photo[:-1], 0.2, True, 0.5)                 # a photo the photo arm didn't answer


def summary(right, wrong, none, claimed=0, no_expiry=0):
    t = {"n": right + wrong + none, "right": right, "wrong": wrong, "none": none}
    return {"printed": {"all": t, "by_tag": {"clean": t}}, "derived": {"n": 0, "right": 0, "wrong": 0, "none": 0},
            "no_expiry": {"n": no_expiry, "claimed": claimed}, "lost": {"printed": {"right": right, "reader": wrong}}}


@pytest.fixture
def runs_dir(monkeypatch, tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr(runs, "RUNS_DIR", d)
    monkeypatch.setattr(m3, "DECISIONS_PATH", d / "m3-decisions.json")
    monkeypatch.setattr(m3, "B_STORE_VAL_PATH", d / "m3-b-store-val.json")
    monkeypatch.setattr(m3, "LAPTOP_MS_PATH", d / "m3-laptop-ms.json")
    return d


def test_summarise_rebuilds_r4_to_r6_and_warns_when_the_decisions_file_differs(runs_dir):
    s = load("summarise")
    run_dir = runs_dir / "20261202-164612-m3-ppocrv6-ft-s0"
    run_dir.mkdir()
    runs.write_json(run_dir / "run.json", {"config": {"reader": "ppocrv6"}, "result": {},
                                           "export": {"passed": True, "onnx": "x"}})
    conf = [[0.99, "right", True]] * 50 + [[0.4, "wrong", False]]
    runs.write_json(run_dir / m3.SUITES_FILE, {"suites": {x: {"confidences": conf} for x in m3.R4_SETS}})
    t = m3.r4()["ppocrv6-ft-s0"]["threshold"]
    for i, (det, set_name) in enumerate((d, x) for d in m3.DETECTORS for x in m3.R4_SETS):
        d = runs_dir / f"20261214-1300{i:02d}-m3-{m3.pipeline_name(det, 'ppocrv6-ft-s0', set_name)}"
        d.mkdir()
        sweep = ({"0.1": summary(25, 3, 2, no_expiry=4), "0.2": summary(24, 1, 5, no_expiry=4)} if set_name == "store-val"
                 else {"0.1": summary(30, 1, 0), "0.2": summary(30, 0, 1)})
        runs.write_json(d / "run.json", {"config": {"min_score": t, "strip": True, "limit": None},
                                         "seconds": {"read_per_photo": 0.05},
                                         "results": {"strip": sweep, "no_strip": sweep}})
    runs.write_json(m3.DECISIONS_PATH, {"crop_recipe": {"pad": 0.0, "run": "x"}, "R2": {"arm": "all"},
                                        "R3": {"reader": "ppocrv6"}})
    b = {p: {"run": "r", "scored": 25, "right": 20, "wrong": 1, "none": 4, "unscored": 4, "claimed": 0}
         for p in ("v1-val", "v3-val")}
    runs.write_json(m3.B_STORE_VAL_PATH, {**b, "wrong": 2})
    text = s.block(runs_dir)
    assert "**Warning:**" in text                                  # the file has no R4 to R6 yet
    runs.write_json(m3.DECISIONS_PATH, m3.decisions())
    text = s.block(runs_dir)
    assert "**Warning:**" not in text
    assert "**R6: 0.2**" in text and "the strip **goes**" in text and "**2 wrong reads**" in text
    assert "`ppocrv6-ft-s0`" in text and "understanding.py hasn't run" in text


def test_a_reader_not_swept_at_r6s_threshold_shows_as_not_run(runs_dir):
    s = load("summarise")
    run_dir = runs_dir / "20261202-164612-m3-ppocrv6-ft-s0"
    run_dir.mkdir()
    runs.write_json(run_dir / "run.json", {"config": {"reader": "ppocrv6"}, "result": {},
                                           "export": {"passed": True, "onnx": "x"}})
    conf = [[0.99, "right", True]] * 50
    runs.write_json(run_dir / m3.SUITES_FILE, {"suites": {x: {"confidences": conf} for x in m3.R4_SETS}})
    r4 = m3.r4()
    for i, set_name in enumerate(m3.R4_SETS):
        d = runs_dir / f"20261214-1300{i:02d}-m3-{m3.pipeline_name(m3.M2B_DETECTOR, 'ppocrv6-ft-s0', set_name)}"
        d.mkdir()
        sweep = {"0.5": summary(24, 1, 5)}
        runs.write_json(d / "run.json", {"config": {"min_score": r4["ppocrv6-ft-s0"]["threshold"], "strip": True,
                                                    "limit": None},
                                         "seconds": {"read_per_photo": 0.05},
                                         "results": {"strip": sweep, "no_strip": sweep}})
    assert "24 / 1 / 5" in s.readers_block(m3.M2B_DETECTOR, r4, 0.5, False, runs_dir)
    text = s.readers_block(m3.M2B_DETECTOR, r4, 0.7, False, runs_dir)    # R6 moved past the reader's sweep
    assert "not run at 0.7" in text and "24 / 1 / 5" not in text

