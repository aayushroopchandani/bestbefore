"""S2's crop experiment scored (reader/crop_scores.py), on made-up reads."""
from bestbefore import m3
from bestbefore.reader import crop_scores


def read(key, reader, mode, pad, k, text, score=0.9, ms=10.0):
    return {"key": key, "reader": reader, "mode": mode, "pad": pad, "k": k, "text": text,
            "score": score, "ms": ms}


def reads_for(crop, text_of):
    """Every read the read step makes of `crop`; text_of(reader, mode, pad, k) -> (text, score)."""
    ks = (0, 1, 3) if crop["shape"] == "tall" else (0, 2)
    out = []
    for reader in m3.CROP_READERS:
        for pad in m3.PADS:
            for mode, turns in (("full", (0,)), ("alone", ks)):
                for k in turns:
                    text, score = text_of(reader, mode, pad, k)
                    out.append(read(crop["key"], reader, mode, pad, k, text, score))
    return out


STORE = {"key": "s0001", "set": "store", "part": "val", "tag": "sideways", "shape": "tall",
         "label": "expiry", "photo": "v1-0001", "truth": "2027-03", "truth_text": None}
REAL = {"key": "r0001", "set": "real-val", "part": "val", "tag": None, "shape": "wide",
        "label": "date", "photo": "img_1.jpg", "truth": None, "truth_text": "2021.08.15"}


def test_fold():
    assert crop_scores.fold("  exp  03/27 ") == "EXP 03/27"


def test_truths():
    assert str(crop_scores.truth_of(STORE)[0]) == "2027-03"
    assert str(crop_scores.truth_of(REAL)[0]) == "2021-08-15"
    assert crop_scores.truth_of({**REAL, "truth_text": "02.18"})[1] is True
    assert crop_scores.truth_of({**REAL, "truth_text": "LOT 5"})[0] is None


def test_choose_turn():
    a, b = {"text": "LZOZ EVW", "score": 0.95}, {"text": "MAR 2027", "score": 0.6}
    assert crop_scores.choose_turn([a, b]) is b                       # the read with a date wins
    c = {"text": "MAR 2021", "score": 0.7}
    assert crop_scores.choose_turn([b, c]) is c                       # both: the more confident
    d = {"text": "####", "score": 0.7}
    assert crop_scores.choose_turn([d, a]) is a                       # neither: the more confident
    assert crop_scores.choose_turn([d, dict(d)]) is d                 # a tie: the first
    assert crop_scores.choose_turn([{"text": "", "score": None}, d]) is d


def test_score_rows_and_tally():
    def store_text(reader, mode, pad, k):
        if mode == "full":
            return ("", None) if pad == 0.0 else ("MAR 2021", 0.8)
        return {0: ("|||", 0.3), 1: ("MAR 2027", 0.9), 3: ("LZOZ", 0.5)}[k]

    def real_text(reader, mode, pad, k):
        return ("2021.08.15", 0.99) if k == 0 else ("SI'80'IZOZ", 0.4)

    reads = reads_for(STORE, store_text) + reads_for(REAL, real_text)
    rows = crop_scores.score_rows([STORE, REAL], reads)
    assert len(rows) == 2 * len(m3.CROP_READERS) * len(m3.CROP_MODES) * len(m3.PADS)
    by = {(r["key"], r["config"]): r for r in rows}
    assert by[("s0001", "rapidocr/full/0")]["outcome"] == "none"
    assert by[("s0001", "rapidocr/full/0.4")]["outcome"] == "wrong"
    assert by[("s0001", "rapidocr/alone/0.4")]["outcome"] == "none"
    turned = by[("s0001", "ppocrv6/turned/0.15")]
    assert (turned["outcome"], turned["k"], turned["ms"]) == ("right", 1, 20.0)
    real = by[("r0001", "ppocrv6/turned/0")]
    assert (real["outcome"], real["exact"], real["k"]) == ("right", True, 0)

    counts = crop_scores.tally(rows)
    assert counts["ppocrv6/turned/0"]["tag:sideways"] == {
        "n": 1, "right": 1, "wrong": 0, "none": 0, "no_truth": 0, "exact": 0, "multi": 0}
    assert counts["rapidocr/alone/0"]["real-val"]["exact"] == 1
    assert set(counts["rapidocr/alone/0"]) == {"real-val", "store", "store-val", "tag:sideways",
                                               "shape:tall", "label:expiry"}
    assert crop_scores.group_order(counts["rapidocr/alone/0"])[:3] == ["real-val", "store", "store-val"]
    ms = crop_scores.mean_ms(rows)
    assert (ms["rapidocr/alone/0"], ms["rapidocr/turned/0"]) == (10.0, 20.0)   # turned: both reads
    assert m3.crop_recipe(rows)["turn"] is True


# --- The VLM's reads of S2's crops and the crop suites (S7b) ----------------------------------------

def test_a_reader_added_later_is_scored_in_its_own_configurations():
    reads = [read("s0001", "qwen3vl", "alone", 0.0, k, t, s) for k, t, s in
             ((0, "LZOZ/E0", 0.6), (1, "03/2027", 0.9), (3, "LZOZ/E0", 0.5))]
    rows = crop_scores.score_rows([STORE], reads, readers=("qwen3vl",), modes=("alone", "turned"), pads=(0.0,))
    assert [(r["config"], r["outcome"], r["k"]) for r in rows] == [
        ("qwen3vl/alone/0", "none", 0), ("qwen3vl/turned/0", "right", 1)]


class FakeCrop:
    def __init__(self, key, text, parts=None, **tags):
        self.key, self.text, self.parts, self.cls, self.role, self.tags = key, text, parts, "date", None, tags


def test_a_suite_row_scores_text_date_and_turn():
    crop = FakeCrop("synth-val-v2/1", "EXP 03/2027", (2027, 3, None), stratum="worn", upright=2)
    row = crop_scores.suite_row("synth-val-v2", crop, {"text": "exp 03/2021", "score": 0.4, "k": 2, "seconds": 1.5},
                                "wide")
    assert (row["exact"], row["outcome"], row["date"], row["truth"]) == (False, "wrong", "2021-03", "2027-03")
    assert row["cer"] == 1 / len("EXP 03/2027") and row["k"] == row["upright"] == 2
    right = crop_scores.suite_row("synth-val-v2", crop, {"text": "Exp  03/2027", "score": 0.9, "k": 0,
                                                          "seconds": 1.0}, "wide")
    assert right["exact"] and right["outcome"] == "right" and right["cer"] == 0.0
    other = crop_scores.suite_row("store-val", FakeCrop("store-val/3", "12.05.2025", None, tag="clean"),
                                  {"text": "12.05.2025", "score": 0.9, "k": 0, "seconds": 1.0}, "wide")
    assert other["outcome"] is None and other["exact"]          # an `other` date: text only


def test_a_suite_tally_counts_by_stratum_tag_and_shape():
    rows = [{"shape": "wide", "stratum": "worn", "tag": None, "exact": True, "cer": 0.0, "outcome": "right",
             "k": 0, "upright": 0, "seconds": 2.0},
            {"shape": "tall", "stratum": "worn", "tag": None, "exact": False, "cer": 0.5, "outcome": "wrong",
             "k": 3, "upright": 1, "seconds": 4.0},
            {"shape": "wide", "stratum": "clean", "tag": None, "exact": False, "cer": 1.0, "outcome": None,
             "k": 2, "upright": 2, "seconds": 3.0}]
    t = crop_scores.suite_tally(rows)
    assert list(t)[0] == "all" and set(t) == {"all", "shape:wide", "shape:tall", "stratum:worn", "stratum:clean"}
    assert {k: t["all"][k] for k in ("n", "exact", "right", "wrong", "none", "no_truth", "upright")} == \
        {"n": 3, "exact": 1, "right": 1, "wrong": 1, "none": 0, "no_truth": 1, "upright": 2}
    assert t["all"]["cer"] == 0.5 and t["all"]["seconds"] == 3.0
    assert t["stratum:worn"]["wrong"] == 1 and t["shape:tall"]["n"] == 1
    halves = crop_scores.merge_tallies([crop_scores.suite_tally(rows[:1]), crop_scores.suite_tally(rows[1:])])
    assert halves == t
