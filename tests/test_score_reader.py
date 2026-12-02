"""scripts/score_reader.py: a CTC run's exported reader on every crop suite
through ONNX Runtime (docs/m3-date-reader.md, "The crop suites"; the
chain's scoring, S9), on made-up suites and a tiny exported CRNN."""
import json
import stat

import numpy as np
import pytest

from bestbefore import m3, runs
from bestbefore.reader import crnn, onnx_run, piles, shards

from conftest import render_crop

# suite: (text, parts) of its crops; every suite of m3.SCORE_SUITES, a date or two each,
# and one crop whose truth gives no date
SUITE_CROPS = {s: [("04/12/2026", (2026, 12, 4)), ("10/2027", (2027, 10, None)), ("L2245", None)]
               for s in m3.SCORE_SUITES}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Made-up suites, a tiny CRNN exported to ONNX, and its run's record,
    finished, under temporary run and checkpoint folders."""
    import torch
    root = tmp_path / "crops"
    rng = np.random.default_rng(0)
    for suite, crops in SUITE_CROPS.items():
        with shards.Writer(root / suite, suite) as w:
            for i, (text, parts) in enumerate(crops):
                image, box = render_crop(text, rng)
                tags = {"upright": 0, **({"tag": "clean", "part": "val"} if suite in piles.PRIVATE else {})}
                w.add(jpeg=shards.encode_jpeg(image), box=box, text=text, cls="date" if parts else "code",
                      source=f"{suite}#{i}", parts=parts, tags=tags)
        (root / suite / "manifest.json").write_text(json.dumps({"pile": suite, "count": len(crops)}))
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    torch.manual_seed(0)
    model = crnn.CRNN(channels=(8, 16, 24, 32), hidden=16).eval()
    (tmp_path / "exported").mkdir()
    onnx = onnx_run.export(model, tmp_path / "exported" / "reader.onnx")
    run_dir = runs.start_run("m3-crnn-all-s0", {"reader": "crnn", "arm": "all", "pad": 0.0, "amp": True})
    runs.update_run(run_dir, result={"history": []}, export={"passed": True, "parity": 1.0, "onnx": str(onnx)})
    return root, run_dir


def test_a_run_is_scored_on_every_suite_with_its_reads_confidences(world, load_script, monkeypatch):
    root, run_dir = world
    script = load_script("score_reader")
    monkeypatch.setattr("sys.argv", ["score_reader.py", "--reader", "crnn-all-s0", "--root", str(root),
                                     "--threads", "2"])
    script.main()
    record = json.loads((run_dir / m3.SUITES_FILE).read_text())
    assert list(record["suites"]) == list(m3.SCORE_SUITES)
    assert record["reader"] == "crnn" and record["threads"] == 2 and record["parse_sha256"] == m3.PARSE_SHA256
    for suite, got in record["suites"].items():
        tally = got["tally"]["all"]
        assert tally["n"] == 3 and tally["no_truth"] == 1
        assert tally["right"] + tally["wrong"] + tally["none"] == 2
        assert len(got["confidences"]) == 3 and got["ms_a_crop"] > 0
    # what the rules read of it
    assert set(m3.scored("crnn-all-s0")) == {"store_val_right", "real_val_exact", "run"}


def test_store_crops_reads_stay_owner_only_and_out_of_results(world, load_script, monkeypatch):
    root, run_dir = world
    script = load_script("score_reader")
    monkeypatch.setattr("sys.argv", ["score_reader.py", "--reader", "crnn-all-s0", "--root", str(root),
                                     "--threads", "2"])
    script.main()
    record = json.loads((run_dir / m3.SUITES_FILE).read_text())
    private = runs.RUNS_DIR.parent / "ckpt" / "m3" / run_dir.name / "suites"
    for suite in m3.SCORE_SUITES:
        rows_file = record["suites"][suite]["rows"]
        if suite in piles.PRIVATE:
            assert rows_file == str(private / f"{suite}.json")
            assert len(json.loads((private / f"{suite}.json").read_text())) == 3
        else:
            assert rows_file == str(run_dir / "rows" / f"{suite}.json")
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in private.iterdir())
    # results/runs/ holds no store crop's key, text or read: counts and confidences only
    held = "".join(p.read_text() for p in runs.RUNS_DIR.rglob("*.json"))
    assert "store-val/" not in held and "store-train/" not in held
    assert not any(s in p.name for p in run_dir.rglob("*") for s in piles.PRIVATE)


def test_a_run_that_didnt_finish_isnt_scored(world, load_script, monkeypatch):
    root, run_dir = world
    runs.update_run(run_dir, status="failed", failure="train_reader.py exited with 1")
    script = load_script("score_reader")
    monkeypatch.setattr("sys.argv", ["score_reader.py", "--reader", "crnn-all-s0", "--root", str(root)])
    with pytest.raises(SystemExit, match="no finished run"):
        script.main()
