"""M3's decision rules on made-up records (m3.py). So far R1 (S2) and the
parser's freeze."""
import pytest

from bestbefore import m3


def rows(spec):
    """spec: (reader, mode, pad, shape, outcome, count) -> that many rows."""
    return [{"reader": r, "mode": m, "pad": p, "shape": s, "outcome": o}
            for r, m, p, s, o, k in spec for _ in range(k)]


def test_pad_is_the_most_right_alone_turned_over_both_readers():
    got = m3.crop_recipe(rows([
        ("rapidocr", "turned", 0.0, "wide", "right", 5), ("ppocrv6", "turned", 0.0, "wide", "right", 5),
        ("rapidocr", "turned", 0.15, "wide", "right", 4), ("ppocrv6", "turned", 0.15, "wide", "right", 7),
        ("rapidocr", "turned", 0.4, "wide", "right", 9),
        # the full pipeline and as-cut reads don't count toward the pad
        ("rapidocr", "full", 0.4, "wide", "right", 50), ("ppocrv6", "alone", 0.0, "wide", "right", 50),
    ]))
    assert got["pad"] == 0.15
    assert got["right_alone_turned_by_pad"] == {"0.0": 10, "0.15": 11, "0.4": 9}


def test_a_tie_goes_to_the_smaller_pad():
    got = m3.crop_recipe(rows([("rapidocr", "turned", p, "wide", "right", 3) for p in (0.4, 0.15)]))
    assert got["pad"] == 0.15


@pytest.mark.parametrize("alone, turned, keep", [
    ({"right": 2, "wrong": 1}, {"right": 5, "wrong": 1}, True),
    ({"right": 2, "wrong": 1}, {"right": 5, "wrong": 2}, False),     # adds a wrong read
    ({"right": 2, "wrong": 1}, {"right": 2, "wrong": 0}, False),     # adds no right read
])
def test_turning_judged_on_tall_crops_at_the_chosen_pad(alone, turned, keep):
    spec = [("ppocrv6", "turned", 0.0, "wide", "right", 10)]          # pad 0 wins
    for mode, counts in (("alone", alone), ("turned", turned)):
        spec += [("rapidocr", mode, 0.0, "tall", o, k) for o, k in counts.items()]
        spec += [("rapidocr", mode, 0.4, "tall", "wrong", 9)]        # another pad: ignored
    spec += [("ppocrv6", "alone", 0.0, "wide", "wrong", 9)]           # wide crops: ignored
    got = m3.crop_recipe(rows(spec))
    assert got["pad"] == 0.0 and got["turn"] is keep


def test_unknown_readers_and_untruthed_crops_count_nothing():
    got = m3.crop_recipe(rows([("other", "turned", 0.4, "wide", "right", 9),
                               ("rapidocr", "turned", 0.4, "wide", None, 9),
                               ("rapidocr", "turned", 0.15, "wide", "right", 1)]))
    assert got["pad"] == 0.15


def test_recipe_used_applies_departures_to_their_own_run_only():
    run = next(iter(m3.CROP_DEPARTURES))
    decided = {"crop_recipe": {"pad": 0.0, "turn": False, "run": run}}
    assert m3.crop_recipe_used(decided) == {"pad": 0.0, "turn": True, "run": run, "departures": ["turn"]}
    rerun = {"crop_recipe": {"pad": 0.15, "turn": False, "run": "20991231-000000-m3-crop-experiment"}}
    assert m3.crop_recipe_used(rerun)["turn"] is False
    with pytest.raises(RuntimeError):
        m3.crop_recipe_used({})


def test_the_parser_is_frozen():
    assert m3.PARSE_SHA256 is not None
    assert m3.check_parser() == m3.PARSE_SHA256


# --- S9: the band, the guard and R2 to R6, on made-up records --------------------------------

def run(right: int, exact: float, **kw) -> dict:
    """A scored CTC run as the rules read it: store-val's right reads, real-val's exact share."""
    return {"store_val_right": right, "real_val_exact": exact, **kw}


def test_the_rules_numbers_are_the_plans():
    assert m3.NOISE_STORE_MIN == 3 and m3.WRONG_CAP == 0.02 and m3.GUARD == 0.01
    assert m3.SEEDS == (0, 1, 2) and m3.EVALS == 20 and m3.VLM_EVALS == 5
    assert m3.BUDGET == {"crnn": 10_000_000, "ppocrv6": 2_000_000, "vlm-crop": 100_000}
    assert m3.R2_ORDER == ("all", "exp+gen", "exp") and m3.PHONE_READERS == ("crnn", "ppocrv6")


def test_the_band_is_the_spread_over_crnn_alls_seeds_at_least_3():
    assert m3.store_band([run(50, 0.9), run(51, 0.9), run(52, 0.9)]) == 3        # spread 2: the floor
    assert m3.store_band([run(44, 0.9), run(52, 0.9), run(49, 0.9)]) == 8
    with pytest.raises(ValueError):
        m3.store_band([run(50, 0.9), run(52, 0.9)])                            # all three seeds, or no band


def test_the_guard_allows_one_point_under_its_reference():
    ref = {"real_val_exact": 0.85}
    assert m3.guard(run(0, 0.84), ref) and m3.guard(run(0, 0.95), ref)      # exactly 1 point under: in
    assert not m3.guard(run(0, 0.8399), ref)


def arms(all_, exp_gen, exp, exact=(0.9, 0.9, 0.9)) -> dict:
    """Each arm's 3 seeds with these store-val right reads; exact text on real-val by arm."""
    return {a: [run(r, x) for r in rights] for a, rights, x in zip(m3.R2_ORDER, (all_, exp_gen, exp), exact)}


def test_r2_takes_the_highest_mean_on_store_val():
    assert m3.decide_crnn(arms((40, 41, 42), (50, 51, 52), (30, 30, 30)), band=3) == "exp+gen"
    assert m3.decide_crnn(arms((40, 41, 42), (30, 31, 32), (50, 51, 52)), band=3) == "exp"


def test_r2_a_tie_goes_to_all_then_exp_gen():
    assert m3.decide_crnn(arms((50, 50, 50), (50, 50, 50), (50, 50, 50)), band=3) == "all"
    assert m3.decide_crnn(arms((40, 40, 40), (50, 50, 50), (50, 50, 50)), band=3) == "exp+gen"


def test_r2_within_the_band_all_then_exp_gen():
    # exp+gen's mean is 3 over all's: the band's edge counts as within it
    assert m3.decide_crnn(arms((47, 47, 47), (50, 50, 50), (20, 20, 20)), band=3) == "all"
    assert m3.decide_crnn(arms((46, 47, 47), (50, 50, 50), (20, 20, 20)), band=3) == "exp+gen"
    assert m3.decide_crnn(arms((20, 20, 20), (48, 48, 48), (50, 50, 50)), band=3) == "exp+gen"


def test_r2_an_arm_that_forgets_expdate_is_out():
    # all reads the most store-val crops but loses 2 points of exact text on real-val against exp
    got = arms((60, 60, 60), (50, 50, 50), (40, 40, 40), exact=(0.88, 0.90, 0.90))
    assert m3.decide_crnn(got, band=3) == "exp+gen"


def readers(crnn, ppocr, exact=(0.9, 0.9)) -> dict:
    return {"crnn": [run(r, exact[0]) for r in crnn], "ppocrv6": [run(r, exact[1]) for r in ppocr]}


REF = {"real_val_exact": 0.9}


def test_r3_takes_the_highest_mean_on_store_val():
    assert m3.decide_reader(readers((50, 50, 50), (55, 55, 55)), 3, {"crnn": 2.0, "ppocrv6": 3.0}, REF) == "ppocrv6"
    assert m3.decide_reader(readers((58, 58, 58), (50, 50, 50)), 3, {"crnn": 3.0, "ppocrv6": 2.0}, REF) == "crnn"


def test_r3_a_tie_or_the_band_goes_to_the_faster_reader():
    assert m3.decide_reader(readers((50, 50, 50), (50, 50, 50)), 3, {"crnn": 2.0, "ppocrv6": 3.0}, REF) == "crnn"
    assert m3.decide_reader(readers((50, 50, 50), (50, 50, 50)), 3, {"crnn": 3.0, "ppocrv6": 2.0}, REF) == "ppocrv6"
    assert m3.decide_reader(readers((50, 50, 50), (53, 53, 53)), 3, {"crnn": 2.0, "ppocrv6": 3.0}, REF) == "crnn"
    assert m3.decide_reader(readers((50, 50, 50), (54, 54, 54)), 3, {"crnn": 2.0, "ppocrv6": 3.0}, REF) == "ppocrv6"


def test_r3_never_takes_a_vlm_row():
    candidates = {**readers((50, 50, 50), (51, 51, 51)), "vlm-crop": [run(60, 0.95)] * 3,
                  "vlm-photo": [run(62, 0.95)] * 3}
    ms = {"crnn": 2.0, "ppocrv6": 3.0, "vlm-crop": 0.1, "vlm-photo": 0.1}
    assert m3.decide_reader(candidates, 3, ms, REF) == "crnn"
    assert m3.decide_reader({"vlm-crop": [run(60, 0.95)] * 3}, 3, ms, REF) is None


def test_r3_a_reader_that_fails_the_guard_is_out_and_none_if_both_do():
    ms = {"crnn": 2.0, "ppocrv6": 3.0}
    assert m3.decide_reader(readers((50, 50, 50), (60, 60, 60), exact=(0.9, 0.85)), 3, ms, REF) == "crnn"
    assert m3.decide_reader(readers((50, 50, 50), (60, 60, 60), exact=(0.8, 0.85)), 3, ms, REF) is None


def reads(n_right: int, wrong: list[float], right_score: float = 0.99, none: int = 0) -> list[dict]:
    """A set's reads: right ones at right_score, wrong ones at the given scores, nones, and
    two crops whose truth gives no date (never counted)."""
    return ([{"score": right_score, "outcome": "right"}] * n_right + [{"score": s, "outcome": "wrong"} for s in wrong]
            + [{"score": 0.5, "outcome": "none"}] * none + [{"score": 0.1, "outcome": None}] * 2)


def test_r4_is_the_lowest_confidence_meeting_the_cap_on_each_set():
    # real-val: 100 dates, so at most 2 wrong; store-val: 50, so at most max(1, 1.0) = 1
    got = m3.threshold({"real-val": reads(97, [0.2, 0.3, 0.4]), "store-val": reads(48, [0.25, 0.6])})
    assert got == 0.3           # keeps real-val's 0.3 and 0.4 (2) and store-val's 0.6 (1)
    assert m3.threshold({"real-val": reads(98, [0.2, 0.3]), "store-val": reads(49, [0.6])}) == 0.0


def test_r4_holds_per_set_not_pooled():
    # pooled, 0.0 would pass (3 wrong in 150 dates under 2%), but store-val alone holds 2 wrong of 50
    sets = {"real-val": reads(99, [0.9]), "store-val": reads(48, [0.4, 0.5])}
    assert m3.threshold(sets) == 0.5
    assert m3.threshold({"pooled": reads(99, [0.9]) + reads(48, [0.4, 0.5])}) == 0.0


def test_r4_keeps_nothing_when_even_the_most_confident_reads_are_too_wrong():
    got = m3.threshold({"store-val": reads(10, [1.0, 1.0], right_score=1.0)})
    assert got > 1.0
    assert m3.threshold({"store-val": reads(10, [1.0], right_score=1.0)}) == 0.0     # 1 wrong is allowed


def photos(right: int, wrong: int, none: int, set_: str = "store-val") -> list[dict]:
    return ([{"set": set_, "outcome": "right"}] * right + [{"set": set_, "outcome": "wrong"}] * wrong
            + [{"set": set_, "outcome": "none"}] * none)


def test_r5_the_strip_stays_if_it_adds_more_right_than_wrong_and_at_most_one_wrong():
    before = photos(20, 1, 13)
    assert m3.adopt_strip(before, photos(23, 2, 9))            # +3 right, +1 wrong
    assert not m3.adopt_strip(before, photos(24, 3, 7))        # +2 wrong: too many
    assert not m3.adopt_strip(before, photos(21, 2, 11))       # as many right as wrong
    assert not m3.adopt_strip(before, photos(20, 1, 13))       # adds nothing
    assert m3.adopt_strip(before, photos(21, 1, 12))


def test_r6_the_most_right_store_reads_within_both_caps():
    # B's wrong reads on store-val: 2; real-val: 100 photos, at most 2 wrong
    rows = {0.01: photos(30, 3, 1) + photos(95, 2, 3, "real-val"),         # store-val over B's
            0.05: photos(29, 2, 3) + photos(94, 3, 3, "real-val"),         # real-val over its cap
            0.1: photos(28, 2, 4) + photos(90, 2, 8, "real-val"),          # 28 right on store-val
            0.2: photos(28, 1, 5) + photos(88, 1, 11, "real-val"),         # 28 too: the higher threshold
            0.3: photos(27, 0, 7) + photos(99, 0, 1, "real-val")}          # the most right over both, 27 on store
    assert m3.detector_threshold(rows, b_wrong=2) == 0.2
    assert m3.detector_threshold({0.1: photos(1, 9, 0)}, b_wrong=2) is None


def test_r6_a_tie_in_right_reads_goes_to_fewer_wrong_reads_then_the_higher_threshold():
    # the owner's tie rule (2026-12-14): store-val's wrong reads, then
    # real-val's, then the higher threshold; real-val's right reads never
    store = {0.4: photos(24, 0, 6) + photos(154, 2, 2, "real-val"),
             0.5: photos(24, 1, 5) + photos(153, 3, 2, "real-val"),
             0.6: photos(24, 0, 6) + photos(153, 3, 2, "real-val"),
             0.7: photos(24, 1, 5) + photos(153, 3, 2, "real-val"),
             0.8: photos(22, 2, 6) + photos(153, 3, 2, "real-val")}
    assert m3.detector_threshold(store, b_wrong=2) == 0.4     # S12's sweep, M2b: real-val breaks 0.4 and 0.6
    del store[0.4]
    assert m3.detector_threshold(store, b_wrong=2) == 0.6     # fewer store-val wrong beats the higher threshold
    tied = {0.3: photos(24, 0, 6) + photos(150, 2, 6, "real-val"),
            0.5: photos(24, 0, 6) + photos(140, 2, 16, "real-val")}
    assert m3.detector_threshold(tied, b_wrong=2) == 0.5      # all equal: the higher threshold


def test_r6_real_vals_right_reads_never_choose():
    # the owner's reading (2026-12-11): real-val only caps wrong reads
    rows = {0.1: photos(29, 1, 4) + photos(80, 1, 19, "real-val"),
            0.2: photos(28, 1, 5) + photos(99, 1, 0, "real-val")}
    assert m3.detector_threshold(rows, b_wrong=2) == 0.1


# --- The GPU smokes (S9): what passing means, fixed before they run ----------------------------

def ctc_record(**kw) -> dict:
    record = {"result": {"history": [{"loss": 6.0}, {"loss": 4.0}, {"loss": 3.1}]},
              "export": {"passed": True, "parity": 1.0}, "config": {"amp": True}}
    return {**record, **kw}


def test_a_ctc_smoke_passes_when_it_trained_exported_and_its_loss_fell():
    assert m3.ctc_smoke(ctc_record()) is None
    assert "loss" in m3.ctc_smoke(ctc_record(result={"history": [{"loss": 3.0}, {"loss": 3.2}]}))
    assert "export" in m3.ctc_smoke(ctc_record(export={"passed": False, "parity": 0.9}))
    assert "non-finite" in m3.ctc_smoke({"failed": {"non_finite": {"step": 34}}, "config": {"amp": True}})
    assert "didn't finish" in m3.ctc_smoke({"config": {"amp": True}})
    assert "didn't finish" in m3.ctc_smoke(ctc_record(status="failed"))


def test_a_ctc_run_reads_once_an_evaluation_read_a_crop_exactly():
    """Seed 0's check before the CRNN's other runs (added after S9's CPU
    rehearsal, whose smoke finished and passed while reading nothing): one
    crop of the checkpoint suites read exactly, at any evaluation, is enough."""
    reads = {"history": [{"loss": 6.0}, {"loss": 1.2}], "best": {"step": 3900, "pooled": 0.004}}
    assert m3.ctc_reads(ctc_record(result=reads)) is None
    blanks = {"history": [{"loss": 5.2}, {"loss": 3.2}], "best": {"step": 19, "pooled": 0.0}}
    assert m3.ctc_reads(ctc_record(result=blanks)) == (
        "no evaluation read a crop exactly (best pooled exact 0.000, step 19)")
    assert m3.ctc_reads(ctc_record()) == "its record holds no evaluation"      # no `best`
    assert m3.ctc_reads({}) == "its record holds no evaluation"
    assert m3.ctc_smoke(ctc_record(result=blanks)) is None    # the smoke passes all the same


def test_a_vlm_smoke_passes_when_it_ended_and_its_probe_loss_fell():
    ok = {"ended": "2026-12-02T10:00:00", "probe": {"before": 0.66, "after": 0.15}}
    assert m3.vlm_smoke(ok) is None
    assert "probe" in m3.vlm_smoke({**ok, "probe": {"before": 0.66, "after": 0.70}})
    assert "didn't finish" in m3.vlm_smoke({"probe": {}})
    assert "non-finite" in m3.vlm_smoke({**ok, "failed": {"non_finite": True, "step": 3}})


# --- The decisions file: the chain adds the band, R2 and R3 to what S2 and S6 wrote ----------

@pytest.fixture
def m3_runs(monkeypatch, tmp_path):
    """results/runs/ under tmp_path, with S2's and S6's decisions already in m3-decisions.json."""
    import json
    from bestbefore import runs
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(m3, "DECISIONS_PATH", tmp_path / "runs" / "m3-decisions.json")
    monkeypatch.setattr(m3, "LAPTOP_MS_PATH", tmp_path / "runs" / "m3-laptop-ms.json")
    (tmp_path / "runs").mkdir()
    m3.DECISIONS_PATH.write_text(json.dumps({"crop_recipe": {"pad": 0.0, "run": "x"},
                                             "ppocr_route": {"route": "pytorch"}}))
    return tmp_path / "runs"


def scored_run(name: str, right: int, exact: int, reader: str = "crnn") -> None:
    """A finished, exported CTC run with its crop suites scored: store-val's right reads,
    real-val's exact texts of 187."""
    from bestbefore import runs
    run_dir = runs.start_run(f"m3-{name}", {"reader": reader, "amp": True, "pad": 0.0})
    runs.update_run(run_dir, result={"history": []}, export={"passed": True, "onnx": "/x/reader.onnx"})
    tally = {"store-val": {"all": {"n": 63, "right": right, "exact": 0}},
             "real-val": {"all": {"n": 187, "right": 0, "exact": exact}}}
    runs.write_json(run_dir / m3.SUITES_FILE, {"suites": {s: {"tally": t} for s, t in tally.items()}})


def test_decisions_come_as_their_inputs_complete_and_keep_s2s_and_s6s(m3_runs):
    import json
    assert set(m3.decisions()) == {"crop_recipe", "ppocr_route"}
    for s, right in zip(m3.SEEDS, (50, 52, 51)):
        scored_run(f"crnn-all-s{s}", right, 170)
    got = m3.decisions()
    assert got["band"]["band"] == 3 and got["band"]["store_val_right"] == [50, 52, 51]
    assert "R2" not in got and got["crop_recipe"] == {"pad": 0.0, "run": "x"}
    m3.DECISIONS_PATH.write_text(json.dumps(got))               # as the chain saves them
    for arm, rights in (("exp+gen", (40, 41, 42)), ("exp", (30, 30, 30))):
        for s, right in zip(m3.SEEDS, rights):
            scored_run(f"crnn-{arm}-s{s}", right, 170)
    got = m3.decisions()
    assert got["R2"]["arm"] == "all" and got["R2"]["band"] == 3
    for s in m3.SEEDS:
        scored_run(f"ppocrv6-ft-s{s}", 60, 175, reader="ppocrv6")
    got = m3.decisions()
    assert "R3" not in got                                       # waits for the laptop's milliseconds (S10)
    m3.LAPTOP_MS_PATH.write_text(json.dumps({"crnn": 2.1, "ppocrv6": 2.6}))
    assert m3.decisions()["R3"]["reader"] == "ppocrv6"


def test_the_band_is_fixed_once_written(m3_runs):
    import json
    for s, right in zip(m3.SEEDS, (50, 58, 51)):
        scored_run(f"crnn-all-s{s}", right, 170)
    first = m3.decisions()
    m3.DECISIONS_PATH.write_text(json.dumps(first))
    from bestbefore import runs
    seed_1 = m3.finished_run("crnn-all-s1")                     # scored again, another count: the band stays
    record = runs.read_json(seed_1 / m3.SUITES_FILE)
    record["suites"]["store-val"]["tally"]["all"]["right"] = 50
    runs.write_json(seed_1 / m3.SUITES_FILE, record)
    assert m3.scored("crnn-all-s1")["store_val_right"] == 50
    assert m3.decisions()["band"] == first["band"] and first["band"]["band"] == 8


# --- S12: R4 from the records, R5 and R6 per detector -----------------------------------------------

def summary(right: int, wrong: int, none: int, derived=(0, 0, 0), no_expiry: int = 0, claimed: int = 0) -> dict:
    """A pipeline.summarise result's counts."""
    def tally(r, w, n):
        return {"n": r + w + n, "right": r, "wrong": w, "none": n}
    return {"printed": {"all": tally(right, wrong, none), "by_tag": {}}, "derived": tally(*derived),
            "no_expiry": {"n": no_expiry, "claimed": claimed}, "lost": {}}


def test_photo_outcomes_count_a_claim_as_wrong_and_keep_every_photo():
    rows = m3.photo_outcomes(summary(5, 1, 2, derived=(1, 0, 1), no_expiry=3, claimed=1), "store-val")
    assert len(rows) == 8 + 2 + 3 and all(r["set"] == "store-val" for r in rows)
    got = {o: sum(r["outcome"] == o for r in rows) for o in ("right", "wrong", "none", None)}
    assert got == {"right": 6, "wrong": 2, "none": 3, None: 2}


def pipeline_record(sweep: dict) -> dict:
    """{threshold: (no_strip summary, strip summary)} as a pipeline record's results."""
    return {"results": {"no_strip": {str(t): a for t, (a, _) in sweep.items()},
                        "strip": {str(t): b for t, (_, b) in sweep.items()}}}


def test_r6_without_the_strip_then_r5_at_it_then_r6_again_with_the_strip():
    # real-val: 100 photos, at most 2 wrong; B's store-val wrong reads: 2
    real = {t: (summary(95, 1, 4), summary(95, 1, 4)) for t in (0.1, 0.2, 0.3)}
    store = {0.1: (summary(25, 3, 2), summary(27, 3, 0)),        # over B's cap either way
             0.2: (summary(24, 1, 5), summary(26, 2, 2)),        # the base: the strip adds 2 right, 1 wrong
             0.3: (summary(22, 0, 8), summary(23, 0, 7))}
    got = m3.operating_points({"real-val": pipeline_record(real), "store-val": pipeline_record(store)}, b_wrong=2)
    assert got["R6"]["base"] == 0.2 and got["R5"]["at"] == 0.2
    assert got["R5"]["strip"] is True and got["R5"]["added"] == {"right": 2, "wrong": 1}
    assert got["R6"]["threshold"] == 0.2 and got["R6"]["strip"] is True and got["R6"]["swept"] == [0.1, 0.2, 0.3]


def test_r5_drops_a_strip_that_adds_two_wrong_and_r6_stays_on_the_base():
    real = {t: (summary(95, 1, 4), summary(95, 1, 4)) for t in (0.1, 0.2)}
    store = {0.1: (summary(25, 1, 4), summary(28, 3, 0)),
             0.2: (summary(24, 1, 5), summary(26, 1, 3))}
    got = m3.operating_points({"real-val": pipeline_record(real), "store-val": pipeline_record(store)}, b_wrong=2)
    assert got["R5"]["strip"] is False and got["R5"]["added"] == {"right": 3, "wrong": 2}
    assert got["R6"]["threshold"] == got["R6"]["base"] == 0.1


def test_no_threshold_within_both_caps_decides_nothing():
    real = {0.1: (summary(90, 9, 1), summary(90, 9, 1))}
    store = {0.1: (summary(25, 1, 4), summary(25, 1, 4))}
    got = m3.operating_points({"real-val": pipeline_record(real), "store-val": pipeline_record(store)}, b_wrong=2)
    assert got["R6"]["threshold"] is None and got["R5"]["strip"] is None


def ctc_suites(name: str, reader: str, wrong_scores: list[float]) -> None:
    """A finished CTC run whose real-val and store-val crop reads carry confidences."""
    from bestbefore import runs
    run_dir = runs.start_run(f"m3-{name}", {"reader": reader, "pad": 0.0})
    runs.update_run(run_dir, result={"history": []}, export={"passed": True, "onnx": "/x/reader.onnx"})
    conf = {"real-val": [[0.99, "right", True]] * 98 + [[s, "wrong", False] for s in wrong_scores],
            "store-val": [[0.99, "right", True]] * 50 + [[0.6, "none", False], [0.2, None, False]]}
    runs.write_json(run_dir / m3.SUITES_FILE, {"suites": {s: {"tally": {}, "confidences": c} for s, c in conf.items()}})


def test_r4_for_every_configuration_from_its_records(m3_runs):
    from bestbefore import runs
    ctc_suites("ppocrv6-ft-s0", "ppocrv6", [0.3, 0.5, 0.7])     # 101 dates on real-val: 2 wrong allowed
    for s in m3.R4_SETS:                                         # the VLM's crop arm: one record a suite
        d = runs.start_run(f"m3-vlm-crops-crop-ft-{s}", {})
        runs.update_run(d, ended="x", confidences=[[0.9, "right", True], [0.6, "wrong", False], [0.8, "wrong", False]])
    old = runs.start_run("m3-vlm-val-untrained-grammar", {})     # S7b's: no confidences in its record
    runs.update_run(old, results={s: {"expiry": {}} for s in m3.R4_SETS})
    later = runs.start_run("m3-vlm-val-untrained-grammar-confidences", {"from": old.name})
    runs.update_run(later, results={s: {"confidences": [[0.9, "right"], [0.7, "claimed"], [None, "null"]]}
                                    for s in m3.R4_SETS})
    got = m3.r4()
    assert set(got) == {"ppocrv6-ft-s0", "vlm-crop-ft", "vlm-photo-untrained"}
    assert got["ppocrv6-ft-s0"]["threshold"] == 0.5 and got["ppocrv6-ft-s0"]["dates"] == {"real-val": 101, "store-val": 51}
    assert got["vlm-crop-ft"]["threshold"] == 0.8               # 3 dates a set: 1 wrong allowed
    assert got["vlm-photo-untrained"]["threshold"] == 0.0 and got["vlm-photo-untrained"]["runs"] == [later.name]
    assert got["vlm-photo-untrained"]["dates"] == {"real-val": 2, "store-val": 2}     # a claim counts, a null doesn't


def test_r5_and_r6_per_detector_for_r3s_seed_0_at_its_r4(m3_runs, monkeypatch):
    import json
    from bestbefore import runs
    monkeypatch.setattr(m3, "B_STORE_VAL_PATH", m3_runs / "m3-b-store-val.json")
    decided = json.loads(m3.DECISIONS_PATH.read_text())
    m3.DECISIONS_PATH.write_text(json.dumps({**decided, "R2": {"arm": "all"}, "R3": {"reader": "ppocrv6"}}))
    ctc_suites("ppocrv6-ft-s0", "ppocrv6", [0.3, 0.5, 0.7])
    t = m3.r4()["ppocrv6-ft-s0"]["threshold"]
    sweep = {"real-val": {0.1: (summary(95, 1, 4), summary(95, 1, 4))},
             "store-val": {0.1: (summary(24, 1, 5), summary(26, 1, 3))}}

    made = iter(range(100))

    def record(detector: str, set_name: str, **config):
        """A pipeline record, each in its own second (start_run names folders by the second)."""
        d = m3_runs / f"20261214-1200{next(made):02d}-m3-{m3.pipeline_name(detector, 'ppocrv6-ft-s0', set_name)}"
        d.mkdir()
        runs.write_json(d / "run.json", {"config": {"min_score": t, "strip": True, "limit": None, **config},
                                         **pipeline_record(sweep[set_name])})
    for s in m3.R4_SETS:
        record(m3.M2B_DETECTOR, s)
    assert "R6" not in m3.decisions()                            # B's count isn't in yet
    m3.B_STORE_VAL_PATH.write_text(json.dumps({"wrong": 2}))
    got = m3.decisions()
    assert set(got["R6"]) == {m3.M2B_DETECTOR}                   # the stand-in hasn't run
    assert got["R6"][m3.M2B_DETECTOR]["threshold"] == 0.1 and got["R5"][m3.M2B_DETECTOR]["strip"] is True
    assert got["R6"][m3.M2B_DETECTOR]["reader"] == "ppocrv6-ft-s0" and got["R6"][m3.M2B_DETECTOR]["b_wrong"] == 2
    # a smoke's records, or one read at another threshold, never decide
    for s in m3.R4_SETS:
        record(m3.STAND_IN, s, limit=5)
        record(m3.STAND_IN, s, min_score=0.0)
    assert m3.STAND_IN not in m3.decisions()["R6"]
