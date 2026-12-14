"""M3's pipeline, photo to expiry with its trace (reader/pipeline.py;
docs/m3-date-reader.md, "How M3 reads a photo", "End to end (photos)"), on
made-up photos, detector boxes and readers.

The fake reader reads a view only the right way up: every date box on the
made-up photos is painted dark on its upright left half, light on its
right, then turned as the photo shows it. A view read dark-left gives the
box's text, from a map keyed by the box's own grey level; any other view
gives a read with no date.
"""
import numpy as np
import pytest
from PIL import Image

from bestbefore.detection_eval import Prediction
from bestbefore.reader import crops, data, pipeline, roles
from bestbefore.store import parse_date

SIZE = (600, 400)


def paint(boxes_grey, q=0, size=SIZE):
    """A photo of `size` (upright) with each (box, grey) painted dark-left
    in grey, light-right, then the whole photo turned q quarters
    anticlockwise; returns the photo and the boxes as it shows them."""
    w, h = size
    a = np.full((h, w, 3), 230, np.uint8)
    for (x1, y1, x2, y2), grey in boxes_grey:
        x1, y1, x2, y2 = (int(v) for v in (x1, y1, x2, y2))
        mid = (x1 + x2) // 2
        a[y1:y2, x1:mid] = grey
        a[y1:y2, mid:x2] = 250
    a = np.ascontiguousarray(np.rot90(a, q))
    return Image.fromarray(a), [crops.turn_box(b, size, q) for b, _ in boxes_grey]


def fake_reader(texts: dict[int, str]):
    """Reads a view: dark on the left half (the right way up), the text of
    the box whose grey it is; else a read without a date."""
    calls = []

    def read(views):
        out = []
        for v in views:
            calls.append(v.shape)
            half = v.shape[1] // 2
            left, right = v[:, :half].mean(), v[:, half:].mean()
            grey = int(round(np.median(v[:, :half, 0])))
            text = texts.get(grey, "") if left < right else "LZOZ ON"
            out.append({"text": text, "score": 0.9 if left < right else 0.5})
        return out
    read.calls = calls
    return read


def pred(label, xyxy, conf, size=SIZE):
    w, h = size
    return Prediction(label, (xyxy[0] / w, xyxy[1] / h, xyxy[2] / w, xyxy[3] / h), conf)


# Two lines: MFG: date / EXP: date, 20 px high.
MFG_WORD, MFG_DATE = (100, 100, 160, 120), (170, 100, 300, 120)
EXP_WORD, EXP_DATE = (100, 130, 160, 150), (170, 130, 300, 150)
TEXTS = {40: "21/11/2024", 80: "20/11/2026"}


def two_lines(q=0, exp_conf=0.9):
    image, (mfg, exp, mw, ew) = paint([(MFG_DATE, 40), (EXP_DATE, 80), (MFG_WORD, 255), (EXP_WORD, 255)], q)
    size = image.size
    preds = [pred("date", mfg, 0.9, size), pred("date", exp, exp_conf, size),
             pred("prod", mw, 0.8, size), pred("due", ew, 0.8, size)]
    return image, preds


# --- Cutting and reading --------------------------------------------------------------------

def test_a_box_is_cut_as_the_crop_suites_cut_it():
    image, _ = paint([((170, 130, 300, 150), 80)])
    box = (170.3, 130.2, 299.6, 150.4)
    crop, inside = crops.cut(image, box)
    [view] = pipeline.views(image, [box], 0.0)
    assert np.array_equal(view, data.plain_view(np.asarray(crop), inside, 0.0))


@pytest.mark.parametrize("q", [0, 1, 2, 3])
def test_decision_14_keeps_the_read_taken_the_right_way_up(q):
    image, [box] = paint([(EXP_DATE, 80)], q)
    reader = fake_reader(TEXTS)
    [read] = pipeline.read_oriented(pipeline.views(image, [box], 0.0), reader)
    assert read["text"] == "20/11/2026" and read["k"] == (4 - q) % 4
    assert read["other"]["k"] == (read["k"] + 2) % 4 and len(reader.calls) == 2


def test_read_boxes_reads_every_date_box_at_or_above_the_floor_once():
    image, preds = two_lines(exp_conf=0.02)
    found = pipeline.found_boxes(preds, image.size)
    reader = fake_reader(TEXTS)
    reads = pipeline.read_boxes(image, found, reader, 0.0, floor=0.05)
    assert [r.text for r in reads] == ["21/11/2024"] and len(reader.calls) == 2
    reads = pipeline.read_boxes(image, found, fake_reader(TEXTS), 0.0, floor=0.01)
    assert [r.text for r in reads] == ["21/11/2024", "20/11/2026"]
    assert reads[0].box.xyxy == pytest.approx(MFG_DATE, abs=1e-6) and reads[0].turn == 0


# --- The expiry, at a threshold -----------------------------------------------------------------

def reads_of(image, preds, texts=TEXTS):
    found = pipeline.found_boxes(preds, image.size)
    return pipeline.read_boxes(image, found, fake_reader(texts), 0.0, floor=0.001), found


@pytest.mark.parametrize("q", [0, 1, 3])
def test_the_latest_date_beside_its_word_whichever_way_the_photo_lies(q):
    image, preds = two_lines(q)
    reads, found = reads_of(image, preds)
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.5)
    assert (str(result.expiry), result.why) == ("2026-11-20", "latest")
    assert result.roles == ("mfg", "expiry")


def test_a_threshold_drops_boxes_and_keywords_below_it():
    image, preds = two_lines(exp_conf=0.3)
    reads, found = reads_of(image, preds)
    assert str(pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.25).expiry) == "2026-11-20"
    # without the expiry box, the latest date is the mfg date, beside its prod word: none
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.5)
    assert (result.expiry, result.why) == (None, "mfg")
    # and with the keywords dropped too, a lone date before the photo's month: none
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.85)
    assert (result.expiry, result.why) == (None, "past") and result.roles == (None,)


def test_a_reads_confidence_under_min_score_drops_it():
    image, preds = two_lines()
    reads, found = reads_of(image, preds)
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.5, min_score=0.95)
    assert (result.expiry, result.why, len(result.found), len(result.kept)) == (None, "no date", 2, 0)


def test_the_strip_works_out_an_expiry_that_isnt_printed():
    """An mfg-only photo: MFG: date, and 'Best Before' alone below, its
    phrase after it. The strip is cut after the free due word and read in
    the vetoed date's frame."""
    q = 1
    best = (100, 170, 200, 190)
    image, (mfg, mw, bw) = paint([(MFG_DATE, 40), (MFG_WORD, 255), (best, 255)], q)
    size = image.size
    preds = [pred("date", mfg, 0.9, size), pred("prod", mw, 0.8, size), pred("due", bw, 0.8, size)]
    reads, found = reads_of(image, preds)
    asked = []

    def read_strip(strip, turn):
        asked.append((strip, turn))
        return "24 months from Mfg."
    result = pipeline.expiry_of(reads, found, size, "2026-08", threshold=0.5, read_strip=read_strip)
    assert (str(result.expiry), result.why, result.strip_texts) == ("2026-11-21", "derived", ("24 months from Mfg.",))
    [(strip, turn)] = asked
    assert turn == (4 - q) % 4 and strip == pytest.approx(roles.life_strip(bw, size, turn))
    off = pipeline.expiry_of(reads, found, size, "2026-08", threshold=0.5)
    assert (off.expiry, off.why) == (None, "mfg")
    nothing = pipeline.expiry_of(reads, found, size, "2026-08", threshold=0.5, read_strip=lambda s, t: "MRP 240.00")
    assert (nothing.expiry, nothing.why, nothing.strip_texts) == (None, "mfg", ("MRP 240.00",))


def test_the_strips_shelf_life_counts_from_the_manufacture_date_not_a_later_import_date():
    """MFD: date / IMPORT DATE: date / Best Before 24 months from date of
    manufacture: the import date is the latest, vetoed; the expiry counts
    from the MFD date."""
    imp_word, imp_date, best = (100, 160, 160, 180), (170, 160, 300, 180), (100, 190, 200, 210)
    image, boxes = paint([(MFG_DATE, 40), (imp_date, 60), (MFG_WORD, 255), (imp_word, 255), (best, 255)])
    preds = [pred("date", boxes[0], 0.9), pred("date", boxes[1], 0.9), pred("prod", boxes[2], 0.8),
             pred("prod", boxes[3], 0.8), pred("due", boxes[4], 0.8)]
    reads, found = reads_of(image, preds, {40: "20250110", 60: "20250219"})
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=0.5,
                                read_strip=lambda s, k: "24 MONTHS FROM DATE OF MANUFACTURE")
    assert (str(result.expiry), result.why, str(result.choice.date.date)) == ("2027-01-10", "derived", "2025-02-19")


def test_a_strip_is_cut_turned_and_read_once():
    best = (100, 170, 200, 190)
    image, _ = paint([(best, 255)])
    reader = fake_reader({})
    read_strip = pipeline.strip_reader(image, reader)
    strip = roles.life_strip(best, image.size)
    assert read_strip(strip, 0) == read_strip(strip, 0) and len(reader.calls) == 1
    w = round((strip[2] - strip[0]) * min(1.0, crops.MAX_SHORT / (strip[3] - strip[1])))
    assert reader.calls[0][1] in (w - 1, w, w + 1)        # cut along its line, upright


# --- Where a photo was lost ----------------------------------------------------------------------

def truth(value, how="printed", boxes=(EXP_DATE,), tag="clean"):
    return pipeline.Truth(parse_date(value) if value else None, how, tuple(boxes), tag)


def lost(image, preds, t, texts=TEXTS, threshold=0.5, read_strip=None):
    reads, found = reads_of(image, preds, texts)
    result = pipeline.expiry_of(reads, found, image.size, "2026-08", threshold=threshold, read_strip=read_strip)
    return pipeline.trace(result, t)


def test_the_trace_right():
    image, preds = two_lines()
    row = lost(image, preds, truth("2026-11-20"))
    assert (row["lost"], row["score"], row["claimed"]) == ("right", "right", True)


def test_the_trace_detector_when_no_box_finds_the_expiry_above_the_threshold():
    image, preds = two_lines(exp_conf=0.3)
    row = lost(image, preds, truth("2026-11-20"))
    assert (row["lost"], row["score"]) == ("detector", "none")


def test_the_trace_reader_when_the_found_box_is_misread():
    image, preds = two_lines()
    row = lost(image, preds, truth("2026-11-20"), texts={40: "21/11/2024", 80: "20/11/2028"})
    assert (row["lost"], row["score"]) == ("reader", "wrong")
    row = lost(image, preds, truth("2026-11-20"), texts={40: "21/11/2024", 80: "2O/ll/2O2G"})
    assert (row["lost"], row["score"]) == ("reader", "none")


def test_the_trace_role_when_the_expiry_is_read_right_and_vetoed():
    image, preds = two_lines()
    prod_above_exp = pred("prod", (170, 122, 300, 128), 0.8, image.size)    # just above the expiry date
    preds = [p for p in preds if p.label != "due"] + [prod_above_exp]
    row = lost(image, preds, truth("2026-11-20"))
    assert (row["lost"], row["score"], row["why"]) == ("role", "none", "mfg")


def test_the_trace_of_a_derived_photo():
    best = (100, 170, 200, 190)
    image, (mfg, mw, bw) = paint([(MFG_DATE, 40), (MFG_WORD, 255), (best, 255)])
    preds = [pred("date", mfg, 0.9), pred("prod", mw, 0.8), pred("due", bw, 0.8)]
    t = truth("2026-11-21", "derived", ())
    assert lost(image, preds, t)["lost"] == "derived"
    row = lost(image, preds, t, read_strip=lambda s, k: "24 months from Mfg.")
    assert (row["lost"], row["score"]) == ("right", "right")
    claimed = [p for p in preds if p.label != "prod"]           # no word, a date after the photo's month: claimed
    row = lost(image, claimed, t, texts={40: "21/09/2026"})
    assert (row["lost"], row["score"], row["why"]) == ("role", "wrong", "latest")


def test_the_trace_of_a_photo_with_no_expiry_in_frame():
    """other-face: none is right; any date claimed is a wrong read, scored apart."""
    image, preds = two_lines()
    t = truth(None, "none", ())
    row = lost(image, [p for p in preds if p.label != "date" or p.xyxy[1] < 0.3], t)
    assert (row["lost"], row["score"], row["claimed"]) == ("right", None, False)
    row = lost(image, preds, t)
    assert (row["lost"], row["score"], row["claimed"]) == ("role", None, True)


# --- scripts/score_pipeline.py ---------------------------------------------------------------------

@pytest.fixture
def score_pipeline(load_script):
    return load_script("score_pipeline")


def test_a_photo_is_read_once_and_answered_at_every_threshold(score_pipeline):
    image, preds = two_lines(exp_conf=0.3)
    w, h = image.size
    photo = score_pipeline.SetPhoto("store-val/v1-0001", "unused.jpg", "2026-08",
                                    pipeline.Truth(parse_date("2026-11-20"), "printed",
                                                   ((EXP_DATE[0] / w, EXP_DATE[1] / h, EXP_DATE[2] / w, EXP_DATE[3] / h),),
                                                   "clean"))
    reader = fake_reader(TEXTS)
    row = score_pipeline.score_photo(photo, image, preds, reader, 0.0, (0.25, 0.5), None, True)
    # two boxes, two turns each, once; at 0.5 the expiry box is gone, so its
    # EXP: word has no date after it and its strip is read too (decision 12)
    assert len(reader.calls) == 5 and row["strips_read"] == 1
    assert row["answers"]["0.25"]["lost"] == "right" and row["answers"]["0.5"]["lost"] == "detector"
    assert row["answers"]["0.5"]["why"] == "mfg" and len(row["reads"]) == 2
    s = score_pipeline.summaries([row], (0.25, 0.5))
    assert s["strip"]["0.25"]["printed"]["all"]["right"] == 1 and s["strip"]["0.5"]["lost"] == {"printed": {"detector": 1}}
    assert s["no_strip"] == s["strip"]                       # no shelf life on this photo: the strip read nothing
    assert set(score_pipeline.summaries([row], (0.25,), strip=False)) == {"no_strip"}


def test_each_answer_is_kept_before_and_after_the_strip(score_pipeline):
    """R5's two sides from one pass: the rules' answer, then the strip's."""
    image, (mfg, word, life) = paint([(MFG_DATE, 40), (EXP_WORD, 255), ((170, 130, 560, 150), 120)])
    size = image.size
    preds = [pred("date", mfg, 0.9, size), pred("due", word, 0.8, size)]
    w, h = size
    photo = score_pipeline.SetPhoto("store-val/v1-0002", "unused.jpg", "2025-06",
                                    pipeline.Truth(parse_date("2026-11-21"), "derived", (), "clean"))
    reader = fake_reader({40: "MFG 21/11/2024", 120: "BEST BEFORE 24 MONTHS FROM MFG"})
    row = score_pipeline.score_photo(photo, image, preds, reader, 0.0, (0.5,), None, True)
    a = row["answers"]["0.5"]
    assert a["why"] == "derived" and a["score"] == "right" and a["lost"] == "right"
    assert a["no_strip"]["expiry"] is None and a["no_strip"]["score"] == "none" and a["no_strip"]["lost"] == "derived"
    s = score_pipeline.summaries([{**row, "how": "derived"}], (0.5,))
    assert s["strip"]["0.5"]["derived"]["right"] == 1 and s["no_strip"]["0.5"]["derived"]["none"] == 1


def test_each_reader_takes_its_own_r4_or_one_given(score_pipeline, monkeypatch):
    from bestbefore import m3
    monkeypatch.setattr(m3, "r4", lambda root=None: {"a": {"threshold": 0.4}, "b": {"threshold": 0.7}})
    assert score_pipeline.min_scores(["a", "b"], True, None) == [0.4, 0.7]
    assert score_pipeline.min_scores(["a"], False, 0.5) == [0.5]
    assert score_pipeline.min_scores(["a", "b"], False, None) == [None, None]
    for args in ((["a", "c"], True, None), (["a"], True, 0.5), (["a", "b"], False, 0.5)):
        with pytest.raises(SystemExit):
            score_pipeline.min_scores(*args)


def test_m2bs_detector_also_sweeps_m2bs_own_threshold(score_pipeline, monkeypatch, tmp_path):
    import json
    from bestbefore import m2b
    path = tmp_path / "m2b-decisions.json"
    path.write_text(json.dumps({"R3": {"run": "n1280-ft-s0", "threshold": 0.1640664}}))
    monkeypatch.setattr(m2b, "decisions_path", lambda root=None: path)
    got = score_pipeline.default_thresholds("m2b-n1280-ft-s0")
    assert got == tuple(sorted((*score_pipeline.THRESHOLDS, 0.1640664)))
    assert score_pipeline.default_thresholds("m2-gen-rot-1280-s0") == score_pipeline.THRESHOLDS
    assert score_pipeline.default_thresholds("m2b-s1280-s0") == score_pipeline.THRESHOLDS


def test_a_reader_is_named_as_r4_names_it(score_pipeline, monkeypatch):
    from bestbefore import m3
    monkeypatch.setattr(m3, "finished_run", lambda name, root=None: None)
    with pytest.raises(SystemExit, match="no finished run m3-crnn-all-s9"):
        score_pipeline.make_reader("run:crnn-all-s9", 1, 1, [])
    with pytest.raises(SystemExit, match="NAME is one of"):
        score_pipeline.make_reader("vlm:photo-ft=a.gguf,b.gguf", 1, 1, [])


def test_store_photos_take_their_truth_from_the_frozen_labels(score_pipeline, tmp_path, monkeypatch):
    from test_reader_piles import _fake_store_export
    _fake_store_export(tmp_path, monkeypatch)
    [photo] = score_pipeline.store_photos("train")
    assert photo.key == "store-train/v1-0001" and photo.truth.how == "printed" and photo.truth.tag == "clean"
    assert str(photo.truth.expiry) == "2027-03-15" and photo.month is None
    [box] = photo.truth.boxes
    assert box == pytest.approx((50 / 400, 50 / 300, 200 / 400, 80 / 300), abs=1e-6)
    [val] = score_pipeline.set_photos("store-val")[0]
    assert val.key == "store-val/v1-0002"


def test_score_pipeline_never_takes_store_set_v2_or_an_unknown_detector(score_pipeline):
    with pytest.raises(SystemExit):
        score_pipeline.set_photos("store-v2")
    with pytest.raises(SystemExit):
        score_pipeline.detector_weights("yolo11n")
    with pytest.raises(SystemExit):
        score_pipeline.detector_weights("m2-not-a-run")


def test_summarise_scores_printed_by_tag_and_keeps_derived_and_no_expiry_apart():
    rows = [{"how": "printed", "tag": "clean", "score": "right", "claimed": True, "lost": "right"},
            {"how": "printed", "tag": "sideways", "score": "none", "claimed": False, "lost": "detector"},
            {"how": "printed", "tag": "sideways", "score": "wrong", "claimed": True, "lost": "reader"},
            {"how": "derived", "tag": "clean", "score": "none", "claimed": False, "lost": "derived"},
            {"how": "none", "tag": "other-face", "score": None, "claimed": True, "lost": "role"},
            {"how": "none", "tag": "other-face", "score": None, "claimed": False, "lost": "right"}]
    s = pipeline.summarise(rows)
    assert s["printed"]["all"] == {"n": 3, "right": 1, "wrong": 1, "none": 1}
    assert s["printed"]["by_tag"]["sideways"] == {"n": 2, "right": 0, "wrong": 1, "none": 1}
    assert s["derived"] == {"n": 1, "right": 0, "wrong": 0, "none": 1}
    assert s["no_expiry"] == {"n": 2, "claimed": 1}
    assert s["lost"] == {"printed": {"right": 1, "detector": 1, "reader": 1},
                         "derived": {"derived": 1}, "none": {"role": 1, "right": 1}}
