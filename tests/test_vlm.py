"""The VLM's answers, images and examples (reader/vlm.py, scripts/make_vlm_set.py)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bestbefore.reader import vlm
from bestbefore.samples import Expiry


# --- Answers as JSON ------------------------------------------------------------------------

def test_an_answer_writes_the_prompts_json():
    assert vlm.Answer(Expiry(2027, 3, 1), Expiry(2025, 3)).json() == '{"expiry": "2027-03-01", "mfg": "2025-03"}'
    assert vlm.Answer(None, None).json() == '{"expiry": null, "mfg": null}'


@pytest.mark.parametrize("text, expiry, mfg", [
    ('{"expiry": "2027-03-01", "mfg": "2025-03"}', Expiry(2027, 3, 1), Expiry(2025, 3)),
    ('```json\n{"expiry": "2027-03", "mfg": null}\n```', Expiry(2027, 3), None),
    ("The dates: {'expiry': '2027/03/01', 'mfg': None}. Done.", Expiry(2027, 3, 1), None),
    ('{"Expiry": "2027.3.1", "MFG": "2025-03-02",}', Expiry(2027, 3, 1), Expiry(2025, 3, 2)),
    ('{"expiry": "2027-03"}', Expiry(2027, 3), None),
])
def test_answers_are_parsed_leniently(text, expiry, mfg):
    parsed = vlm.parse_answer(text)
    assert parsed.answer == vlm.Answer(expiry, mfg)
    assert parsed.problems == ()


@pytest.mark.parametrize("value", ["2027-13", "2027-02-30", "03/2027", "soon", "2027", 2027])
def test_a_bad_date_is_none_and_said_so(value):
    parsed = vlm.parse_answer(json.dumps({"expiry": value, "mfg": "2025-01"}))
    assert parsed.answer == vlm.Answer(None, Expiry(2025, 1))
    assert parsed.problems == ("bad expiry",)


def test_null_in_any_spelling_is_no_problem():
    for null in (None, "null", "", "None", "N/A"):
        assert vlm.parse_answer(json.dumps({"expiry": null, "mfg": null})).problems == ()


def test_no_json_or_broken_json_answers_none():
    assert vlm.parse_answer("I can't see a date.") == vlm.Parsed(vlm.Answer(None, None), ("no json",))
    assert vlm.parse_answer('{"expiry": 2027-03}').problems == ("bad json",)
    assert vlm.parse_answer("{") .problems == ("no json",)


def test_every_answer_round_trips_through_its_json():
    for a in (vlm.Answer(Expiry(2028, 2, 29), None), vlm.Answer(None, Expiry(2024, 12)), vlm.Answer(None, None)):
        assert vlm.parse_answer(a.json()) == vlm.Parsed(a)


def test_the_confidence_is_the_least_sure_token_of_the_expirys_value():
    # Qwen writes each digit as its own token
    tokens = [('{"', 0.99), ("expiry", 0.99), ('":', 0.99), (' "', 0.98), ("2", 0.97), ("0", 0.96), ("2", 0.95),
              ("7", 0.40), ("-", 0.99), ("0", 0.90), ("3", 0.85), ('",', 0.99), (' "', 0.99), ("m", 0.2),
              ("fg", 0.3), ('":', 0.99), (" null", 0.1), ("}", 0.99)]
    assert vlm.value_confidence(tokens) == 0.40
    assert vlm.value_confidence(tokens, "mfg") is None
    assert vlm.value_confidence([('{"expiry": null}', 0.5)]) is None


# --- Image size -----------------------------------------------------------------------------

def test_the_model_size_is_qwens_smart_resize():
    smart = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl").smart_resize
    rng = np.random.default_rng(0)
    sizes = [(1600, 1200), (1200, 1600), (1008, 756), (1600, 1184), (40, 900), (300, 200), (4000, 3000)]
    sizes += [tuple(int(v) for v in rng.integers(40, 2400, 2)) for _ in range(300)]
    for w, h in sizes:
        th, tw = smart(h, w, factor=32, min_pixels=vlm.MIN_PIXELS, max_pixels=vlm.MAX_PIXELS)
        assert vlm.model_size(w, h) == (tw, th), (w, h)


def test_an_image_at_model_size_is_left_as_it_is():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (768, 1024, 3), dtype=np.uint8))
    same = vlm.to_model_size(im)
    assert same.size == im.size and same.tobytes() == im.tobytes()
    big = vlm.to_model_size(Image.new("RGB", (1600, 1200)))
    assert big.size == (1600, 1184) and big.width * big.height <= vlm.MAX_PIXELS
    assert vlm.visual_tokens(*big.size) == 50 * 37


def test_the_processor_reads_a_model_size_image_as_it_would_resize_it():
    """Told not to resize, Qwen's processor reads our image exactly as it
    would after its own resize: the set's images reach the model unchanged."""
    transformers = pytest.importorskip("transformers")
    from bestbefore.config import checkpoint_dir
    folder = checkpoint_dir() / "pretrained" / "Qwen3-VL-2B-Instruct"
    if not (folder / "preprocessor_config.json").exists():
        pytest.skip("Qwen3-VL's processor files aren't here")
    proc = transformers.AutoImageProcessor.from_pretrained(folder)
    rng = np.random.default_rng(1)
    im = vlm.to_model_size(Image.fromarray(rng.integers(0, 255, (700, 1000, 3), dtype=np.uint8)))
    own = proc(images=[im], return_tensors="np", size={"shortest_edge": vlm.MIN_PIXELS,
                                                       "longest_edge": vlm.MAX_PIXELS})
    unresized = proc(images=[im], return_tensors="np", do_resize=False)
    assert (own["image_grid_thw"] == unresized["image_grid_thw"]).all()
    assert np.array_equal(own["pixel_values"], unresized["pixel_values"])


# --- Answers from labels, rules and sidecars ---------------------------------------------------

def _store_entry(boxes, life=()):
    return {"part": "train", "month": "2026-08",
            "boxes": [{"index": k, "label": label, "value": value, "text": "", "turn": 0}
                      for k, (label, value) in enumerate(boxes)],
            "life": [{"xyxy": [0.1, 0.1, 0.5, 0.2], "text": t, "turn": 0} for t in life]}


def test_a_store_answer_takes_the_frozen_values():
    entry = _store_entry([("expiry", "2027-03-01"), ("mfg", "2025-03-02"), ("other_date", None)])
    assert vlm.store_answer(entry) == (vlm.Answer(Expiry(2027, 3, 1), Expiry(2025, 3, 2)), "printed")


def test_a_derived_store_expiry_is_the_mfg_plus_its_shelf_life():
    entry = _store_entry([("mfg", "2025-01-10")], life=["Best Before 24 months from Mfg."])
    assert vlm.store_answer(entry) == (vlm.Answer(Expiry(2027, 1, 10), Expiry(2025, 1, 10)), "derived")
    entry = _store_entry([("mfg", "2024-12")], life=["BEST BEFORE 18 MONTHS FROM MANUFACTURE"])
    assert vlm.store_answer(entry)[0].expiry == Expiry(2026, 6)


def test_a_store_photo_without_an_expiry_answers_null():
    assert vlm.store_answer(_store_entry([("mfg", "2025-01")])) == (vlm.Answer(None, Expiry(2025, 1)), "none")
    # a shelf life with no mfg date in frame (the other-face jar) gives nothing to work out
    assert vlm.store_answer(_store_entry([], life=["Best Before 1 Year from Mfg. Dt."])) == (vlm.Answer(None, None), "none")


def test_two_expiry_values_on_one_photo_are_refused():
    with pytest.raises(ValueError):
        vlm.store_answer(_store_entry([("expiry", "2027-03"), ("expiry", "2027-04")]))


def _token(text, cls=None, role=None, parts=None):
    return {"text": text, "cls": cls, "role": role, "parts": parts, "box": [0, 0, 1, 1]}


def test_a_generated_blocks_answer_comes_from_its_sidecar():
    block = {"kind": "pair", "tokens": [_token("MFG", "prod"), _token("06.2025", "date", "mfg", [2025, 6, None]),
                                        _token("EXP.", "due"), _token("06.2028", "date", "expiry", [2028, 6, None])]}
    assert vlm.gen_answer(block) == vlm.Answer(Expiry(2028, 6), Expiry(2025, 6))
    block = {"kind": "single", "tokens": [_token("IMPORT", "prod"), _token("2026-01-02", "date", "import", [2026, 1, 2])]}
    assert vlm.gen_answer(block) == vlm.Answer(None, None)       # an import date is neither


def test_a_relative_blocks_expiry_is_worked_out():
    block = {"kind": "relative", "tokens": [_token("Best Before", "due"), _token("12 months from Mfg."),
                                            _token("MFG:", "prod"), _token("2030-03-28", "date", "mfg", [2030, 3, 28])]}
    assert vlm.gen_answer(block) == vlm.Answer(Expiry(2031, 3, 28), Expiry(2030, 3, 28))
    block["tokens"] = block["tokens"][2:]
    with pytest.raises(ValueError):
        vlm.gen_answer(block)


def _ann(*boxes):
    """ExpDate annotation entries: (cls, x1, y1, x2, y2[, transcription])."""
    out = []
    for cls, *rest in boxes:
        a = {"cls": cls, "bbox": list(rest[:4])}
        if len(rest) > 4:
            a["transcription"] = rest[4]
        out.append(a)
    return {"width": 1000, "height": 800, "ann": out}


def test_the_keyword_rule_takes_the_date_beside_a_due_mark():
    entry = _ann(("prod", 100, 100, 160, 120), ("date", 170, 100, 300, 120, "2024.01.05"),
                 ("due", 100, 140, 160, 160), ("date", 170, 140, 300, 160, "2026.01.04"))
    roles = vlm.expdate_roles(entry)
    assert (roles.answer, roles.why) == (vlm.Answer(Expiry(2026, 1, 4), Expiry(2024, 1, 5)), "due")


def test_a_due_mark_after_its_date_counts_too():
    # "2026.01.04 까지": the mark to the right of its date
    roles = vlm.expdate_roles(_ann(("date", 100, 100, 230, 120, "2026.01.04"), ("due", 236, 100, 280, 120)))
    assert (roles.answer, roles.why) == (vlm.Answer(Expiry(2026, 1, 4), None), "due")


def test_without_a_due_mark_the_only_date_or_else_the_latest():
    roles = vlm.expdate_roles(_ann(("date", 100, 100, 230, 120, "2026.01.04")))
    assert (roles.answer, roles.why) == (vlm.Answer(Expiry(2026, 1, 4), None), "only")
    roles = vlm.expdate_roles(_ann(("date", 100, 100, 230, 120, "2026.01.04"), ("date", 100, 400, 230, 420, "2027.05.06")))
    assert (roles.answer, roles.why) == (vlm.Answer(Expiry(2027, 5, 6), None), "latest")


def test_a_date_beside_a_prod_mark_is_never_the_expiry():
    roles = vlm.expdate_roles(_ann(("prod", 100, 60, 160, 80), ("date", 100, 100, 230, 120, "2026.01.04")))
    assert (roles.answer, roles.why) == (vlm.Answer(None, Expiry(2026, 1, 4)), "no expiry")


def test_photos_the_rule_cant_settle_are_dropped():
    two_dues = _ann(("due", 40, 100, 90, 120), ("date", 100, 100, 230, 120, "2026.01.04"),
                    ("date", 100, 130, 230, 150, "2027.01.04"), ("due", 236, 130, 280, 150))
    assert vlm.expdate_roles(two_dues).why == "dropped: two dates take one role"
    late_mfg = _ann(("prod", 40, 100, 90, 120), ("date", 100, 100, 230, 120, "2028.01.04"),
                    ("due", 40, 300, 90, 320), ("date", 100, 300, 230, 320, "2027.01.04"))
    assert vlm.expdate_roles(late_mfg).why == "dropped: the mfg comes after the expiry"
    bare = _ann(("date", 100, 100, 230, 120, "01.31"))       # 31 January, no year: the parser says 2031-01
    assert vlm.expdate_roles(bare).why == "dropped: a date of two numbers alone"
    unread = _ann(("date", 100, 100, 230, 120, "2027 SOON"))
    assert vlm.expdate_roles(unread).why == "dropped: a date doesn't parse"


def test_a_mark_far_off_its_line_or_column_is_not_beside_it():
    date = (100, 100, 200, 120)
    assert vlm.mark_gap(date, (40, 100, 90, 120)) == pytest.approx(0.5)
    assert vlm.mark_gap(date, (100, 60, 160, 80)) == pytest.approx(1.0)        # above
    assert vlm.mark_gap(date, (100, 200, 160, 220)) is None                     # 4 heights below
    assert vlm.mark_gap(date, (100 - 20 * 14, 100, 100 - 20 * 13, 120)) is None  # 13 heights to the left
    assert vlm.mark_gap(date, (300, 300, 360, 320)) is None


# --- Panels and regions ------------------------------------------------------------------------

def test_a_panel_holds_its_block_and_none_of_the_backgrounds_dates():
    rng = np.random.default_rng(0)
    for _ in range(400):
        w, h = (int(v) for v in rng.integers(400, 1600, 2))
        bx, by = rng.uniform(0, w - 200), rng.uniform(0, h - 100)
        place = (bx, by, bx + rng.uniform(30, 200), by + rng.uniform(15, 100))
        foreign = []
        for _ in range(int(rng.integers(0, 6))):
            fx, fy = rng.uniform(0, w - 120), rng.uniform(0, h - 30)
            f = (fx, fy, fx + rng.uniform(20, 120), fy + rng.uniform(8, 30))
            if not vlm.overlaps(f, place):
                foreign.append(f)
        rect = vlm.panel(place, (w, h), foreign, rng)
        assert rect is not None             # nothing overlaps the block, so a panel can always be had
        assert vlm.inside(place, rect)
        assert 0 <= rect[0] and 0 <= rect[1] and rect[2] <= w and rect[3] <= h
        assert not any(vlm.overlaps(rect, f) for f in foreign)


def test_no_panel_when_a_background_date_overlaps_the_block():
    rng = np.random.default_rng(0)
    assert vlm.panel((100, 100, 200, 140), (800, 600), [(150, 120, 260, 150)], rng) is None


def test_cut_back_gives_up_when_a_foreign_box_sits_between_kept_ones():
    assert vlm.cut_back((0, 0, 100, 100), [(10, 10, 20, 20), (70, 70, 80, 80)], [(40, 40, 50, 50)]) is None


def test_an_empty_region_keeps_clear_of_every_date():
    rng = np.random.default_rng(3)
    dates = [(100, 100, 300, 130), (500, 600, 700, 640)]
    for _ in range(100):
        rect = vlm.empty_region((1000, 800), dates, rng)
        if rect is None:
            continue
        assert not any(vlm.overlaps(rect, vlm._grown(d, 0.25 * (d[3] - d[1]))) for d in dates)


def test_an_mfg_region_holds_the_mfg_date_and_its_mark_only():
    rng = np.random.default_rng(4)
    mfg, mark, expiry = (200, 300, 330, 320), (140, 300, 190, 320), (200, 340, 330, 360)
    for _ in range(100):
        rect = vlm.mfg_region((1000, 800), mfg, mark, [expiry], rng)
        assert rect is not None and vlm.inside(mfg, rect) and vlm.inside(mark, rect)
        assert not vlm.overlaps(rect, expiry)


# --- Examples -----------------------------------------------------------------------------------

def test_an_example_round_trips(tmp_path):
    jpeg = vlm.encode(Image.new("RGB", (320, 256), (200, 10, 10)))
    with vlm.Writer(tmp_path / "set", batch=2) as w:
        for i in range(5):
            w.add(jpeg, vlm.Answer(Expiry(2027, i + 1), None), "gen", f"gen_v2/{i:06d}.jpg#b0", {"block": "pair"})
    from bestbefore.reader import shards
    env = shards.open_pile(tmp_path / "set")
    got = list(vlm.examples(env))
    assert shards.count(env) == 5 and [e.key for e in got] == [vlm.key_of(i) for i in range(5)]
    assert got[3].answer == vlm.Answer(Expiry(2027, 4), None) and got[3].image().size == (320, 256)
    assert vlm.get(env, 3) == got[3]
    assert all(vlm.example_problems(e) == [] for e in got)


def test_an_image_off_the_model_size_is_refused():
    with pytest.raises(ValueError):
        vlm.encode(Image.new("RGB", (300, 200)))
    ex = vlm.Example("vlm/000000000", vlm.shards.encode_jpeg(Image.new("RGB", (300, 200))), vlm.Answer(None, None),
                     "gen", "x")
    assert vlm.example_problems(ex) == ["vlm/000000000: (300, 200) isn't a model size"]


def test_an_epoch_lists_the_store_three_times():
    order = vlm.epoch(["store", "gen", "expdate-real", "store"], np.random.default_rng(0))
    assert sorted(order) == [0, 0, 0, 1, 2, 3, 3, 3]


# --- The store's answers against the frozen labels (the laptop's private data) -------------------

def test_store_answers_match_the_frozen_labels():
    """Every exported photo's answer is its frozen expiry (printed or
    derived) and mfg; null exactly on the other-face photos."""
    from bestbefore import store
    from bestbefore.reader import piles
    names_path = store.DATA_DIR / "train_names.json"
    if not names_path.exists() or piles.store_missing():
        pytest.skip("the store's labels and export are the laptop's")
    names = json.loads(names_path.read_text())["photos"]
    labels = {n: lab for v in (store.V1, store.V3) for n, lab in store.labels(v).items()}
    text = json.loads(piles.store_text_path().read_text())
    for number, entry in text["photos"].items():
        lab = labels[names[number]["photo"]]
        answer, how = vlm.store_answer(entry)
        if lab["tag"] == "other-face":
            assert answer.expiry is None and how == "none", number
        else:
            assert str(answer.expiry) == lab["expiry"], number
            assert how == ("derived" if lab["derived"] else "printed"), number
        assert answer.mfg is None or str(answer.mfg) == lab["mfg"], number


# --- The training loop's pieces, on a tiny random Qwen3-VL ----------------------------------------

def _qwen_files():
    from bestbefore.config import checkpoint_dir
    folder = checkpoint_dir() / "pretrained" / "Qwen3-VL-2B-Instruct"
    if not (folder / "tokenizer.json").exists():
        pytest.skip("Qwen3-VL's processor files aren't here")
    return folder


@pytest.fixture(scope="module")
def processor():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoProcessor.from_pretrained(_qwen_files())


@pytest.fixture
def tiny_model():
    """Qwen3-VL-2B's config shrunk to 2 layers a tower (its vocabulary and
    image geometry kept), random weights: the real code paths in a second."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.AutoConfig.from_pretrained(_qwen_files())
    tc, vc = cfg.text_config, cfg.vision_config
    tc.hidden_size, tc.num_hidden_layers, tc.num_attention_heads = 64, 2, 4
    tc.num_key_value_heads, tc.head_dim, tc.intermediate_size = 2, 16, 128
    tc.rope_parameters = {**tc.rope_parameters, "mrope_section": [4, 2, 2]}
    vc.depth, vc.hidden_size, vc.num_heads, vc.intermediate_size = 2, 64, 4, 128
    vc.out_hidden_size, vc.deepstack_visual_indexes = 64, [0]
    torch.manual_seed(0)
    return transformers.Qwen3VLForConditionalGeneration(cfg)


def _image(seed=0, size=(320, 256)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def test_the_loss_falls_on_the_answers_tokens_only(processor):
    answer = vlm.Answer(Expiry(2027, 3), None)
    with_answer = vlm.model_inputs(processor, _image(), answer)
    prompt = vlm.model_inputs(processor, _image())
    n = prompt["input_ids"].shape[1]
    assert with_answer["input_ids"][0, :n].tolist() == prompt["input_ids"][0].tolist()
    labels = with_answer["labels"][0]
    assert (labels[:n] == vlm.IGNORE).all() and (labels[n:] != vlm.IGNORE).all()
    assert processor.tokenizer.decode(labels[n:]) == '{"expiry": "2027-03", "mfg": null}<|im_end|>'
    assert with_answer["mm_token_type_ids"][0, n:].sum() == 0
    # the image's visual tokens: one per 32 x 32 px
    assert (prompt["input_ids"][0] == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum() == 10 * 8


def test_a_batch_is_padded_on_the_right(processor):
    a = vlm.model_inputs(processor, _image(0, (320, 256)), vlm.Answer(None, None))
    b = vlm.model_inputs(processor, _image(1, (640, 256)), vlm.Answer(Expiry(2027, 3, 1), Expiry(2025, 3, 1)))
    batch = vlm.collate([a, b], pad_id=processor.tokenizer.pad_token_id)
    na, nb = a["input_ids"].shape[1], b["input_ids"].shape[1]
    assert batch["input_ids"].shape == (2, max(na, nb)) and nb > na
    assert batch["attention_mask"][0, na:].sum() == 0 and (batch["labels"][0, na:] == vlm.IGNORE).all()
    assert batch["input_ids"][0, :na].tolist() == a["input_ids"][0].tolist()
    assert batch["pixel_values"].shape[0] == a["pixel_values"].shape[0] + b["pixel_values"].shape[0]
    assert batch["image_grid_thw"].tolist() == [[1, 16, 20], [1, 16, 40]]


def test_an_image_off_its_model_size_is_refused(processor):
    with pytest.raises(ValueError):
        vlm.model_inputs(processor, _image(0, (300, 250)))


def test_lora_trains_the_language_model_only(tiny_model, load_script):
    pytest.importorskip("peft")
    train_vlm = load_script("train_vlm")
    model = train_vlm.with_lora(tiny_model, seed=0)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n and ".language_model.layers." in n for n in trainable)
    wrapped = {n.split(".lora_")[0] for n in trainable}
    assert len(wrapped) == 2 * 7          # 2 layers, q k v o gate up down
    assert not any("visual" in n for n in trainable)


def test_a_few_steps_lower_the_loss_on_their_examples(tiny_model, processor, load_script):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    train_vlm = load_script("train_vlm")
    model = train_vlm.with_lora(tiny_model, seed=0)
    items = [vlm.model_inputs(processor, _image(i), vlm.Answer(Expiry(2027, i + 1), None)) for i in range(2)]
    batch = vlm.collate(items, processor.tokenizer.pad_token_id)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    model.train()
    losses = []
    for _ in range(4):
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_the_learning_rate_warms_up_then_falls_to_zero(load_script):
    lr_at = load_script("train_vlm").lr_at
    steps = 100
    lrs = [lr_at(s, steps, 1e-4, 0.03) for s in range(steps)]
    assert lrs[0] == pytest.approx(1e-4 / 3) and lrs[2] == pytest.approx(1e-4)
    assert all(a >= b for a, b in zip(lrs[2:], lrs[3:])) and lrs[-1] < 1e-6


def test_a_greedy_answer_comes_with_each_tokens_probability(tiny_model, processor):
    said = vlm.answer_with(tiny_model, processor, _image(), max_new_tokens=6)
    assert 1 <= len(said["tokens"]) <= 6 and all(0 < p <= 1 for _, p in said["tokens"])
    assert said["text"] == "".join(t for t, _ in said["tokens"])
    assert said["answer"] == {"expiry": None, "mfg": None} and said["problems"]     # random weights write no JSON


def test_answers_are_scored_field_by_field():
    truth = vlm.Answer(Expiry(2027, 3, 1), None)
    assert vlm.score_answer(truth, {"expiry": "2027-03-01", "mfg": None}) == {"expiry": "right", "mfg": "null"}
    assert vlm.score_answer(truth, {"expiry": "2027-03-02", "mfg": "2025-01"}) == {"expiry": "wrong", "mfg": "claimed"}
    assert vlm.score_answer(truth, {"expiry": None}) == {"expiry": "none", "mfg": "null"}
    assert vlm.score_answer(None, {"expiry": "2027-03"}) == {}


def test_kinds_are_read_from_the_records_heads(tmp_path):
    from bestbefore.reader import shards
    jpeg = vlm.encode(Image.new("RGB", (64, 64)).resize((256, 256)))
    want = ["store", "gen", "negative-mfg", "gen", "expdate-real"] * 7
    with vlm.Writer(tmp_path / "s") as w:
        for kind in want:
            w.add(jpeg, vlm.Answer(None, None), kind, "x")
    assert vlm.kinds(tmp_path / "s") == want
    assert vlm.kinds(tmp_path / "s", workers=3) == want
    shards.open_pile(tmp_path / "s").close()       # nothing left open in this process


# --- The GGUF path's pieces ----------------------------------------------------------------------

def test_llama_cpp_gets_the_same_chat_with_its_media_marker(processor):
    hf = vlm.prompt_text(processor)
    assert hf.replace("<|vision_start|><|image_pad|><|vision_end|>", vlm.MEDIA) == vlm.LLAMA_PROMPT


def test_llama_server_listens_on_localhost_with_the_models_token_limits(tmp_path):
    server = vlm.LlamaServer(tmp_path / "m.gguf", tmp_path / "p.gguf", threads=24, log=tmp_path / "log")
    cmd = server.cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("-t") + 1] == cmd[cmd.index("-tb") + 1] == "24"
    assert cmd[cmd.index("--image-min-tokens") + 1] == "64"
    assert cmd[cmd.index("--image-max-tokens") + 1] == "1875"


def test_a_llama_reply_reads_as_an_hf_answer():
    probs = [{"token": t, "logprob": float(np.log(p))} for t, p in
             [('{"', 0.9), ("expiry", 0.99), ('":', 1.0), (' "', 0.98), ("2", 0.97), ("0", 0.96), ("2", 0.95),
              ("7", 0.5), ("-", 0.99), ("0", 0.9), ("3", 0.8), ('",', 0.99), (' "', 0.99), ("mfg", 0.9),
              ('":', 0.99), (" null", 0.7), ("}", 0.99), ("<|im_end|>", 0.99)]]
    out = {"content": '{"expiry": "2027-03", "mfg": null}', "completion_probabilities": probs,
           "timings": {"prompt_n": 812, "prompt_ms": 2000.0, "predicted_n": 18, "predicted_ms": 600.0}}
    reply = vlm.llama_reply(out, 2.7)
    assert reply["answer"] == {"expiry": "2027-03", "mfg": None} and reply["problems"] == []
    assert reply["confidence"] == pytest.approx(0.5)
    assert len(reply["tokens"]) == 17 and reply["prompt_tokens"] == 812
    post = vlm.llama_reply({"content": "{}", "completion_probabilities": [{"token": "{}", "prob": 0.4}]}, 1)
    assert post["tokens"] == [("{}", 0.4)]


def test_a_png_hands_llama_cpp_the_very_pixels(load_script):
    score_vlm = load_script("score_vlm")
    im = _image(3, (640, 480))
    with Image.open(__import__("io").BytesIO(score_vlm.png(im))) as back:
        assert back.convert("RGB").tobytes() == im.tobytes()


def test_readers_are_compared_photo_by_photo(load_script):
    score_vlm = load_script("score_vlm")
    a = [{"text": '{"expiry": "2027-03", "mfg": null}', "answer": {"expiry": "2027-03", "mfg": None},
          "confidence": 0.9, "tokens": [("x", 0.9), ("y", 0.8)]},
         {"text": "no", "answer": {"expiry": None, "mfg": None}, "confidence": None, "tokens": []}]
    b = [{**a[0], "confidence": 0.85, "tokens": [("x", 0.88), ("y", 0.8)]},
         {"text": '{"expiry": null}', "answer": {"expiry": None, "mfg": None}, "confidence": None, "tokens": []}]
    got = score_vlm.agreement(a, b)
    assert (got["same_text"], got["same_answer"], got["same_expiry"]) == (1, 2, 2)
    assert got["expiry_confidence_max_diff"] == pytest.approx(0.05) and got["differ"] == [1]
    assert got["token_prob_max_diff"] == pytest.approx(0.02)


def test_the_probe_closes_the_set_before_the_loader_forks(tmp_path, processor, load_script):
    """The smoke's probe reads the set in the main process before the
    loader's workers fork. A forked worker inherits LMDB's record of what
    its parent has open and is refused the same folder ("already open in
    this process"), as one process opening it twice is: so the probe closes it."""
    import lmdb
    train_vlm = load_script("train_vlm")
    with vlm.Writer(tmp_path / "set") as w:
        for i in range(2):
            w.add(vlm.encode(_image(i)), vlm.Answer(Expiry(2027, i + 1), None), "gen", f"g{i}")
    probe = train_vlm.Examples(tmp_path / "set", [0], processor)
    probe[0]
    with pytest.raises(lmdb.Error, match="already open"):
        train_vlm.Examples(tmp_path / "set", [1], processor)[0]
    probe.close()
    assert train_vlm.Examples(tmp_path / "set", [1], processor)[0]["input_ids"].shape[0] == 1


# --- The crop arm (S7b, decision 23) ----------------------------------------------------------------

def test_a_crops_target_is_its_text_and_the_loss_falls_on_it_only(processor):
    image = vlm.crop_image(np.asarray(_image(0, (90, 20))))
    with_text = vlm.model_inputs(processor, image, "EXP 04/12/2026", prompt=vlm.CROP_PROMPT)
    prompt = vlm.model_inputs(processor, image, prompt=vlm.CROP_PROMPT)
    n = prompt["input_ids"].shape[1]
    assert with_text["input_ids"][0, :n].tolist() == prompt["input_ids"][0].tolist()
    labels = with_text["labels"][0]
    assert (labels[:n] == vlm.IGNORE).all() and (labels[n:] != vlm.IGNORE).all()
    assert processor.tokenizer.decode(labels[n:]) == "EXP 04/12/2026<|im_end|>"     # case kept, as printed
    assert vlm.CROP_PROMPT in processor.tokenizer.decode(prompt["input_ids"][0])
    with pytest.raises(ValueError):
        vlm.model_inputs(processor, image, "", prompt=vlm.CROP_PROMPT)


def test_a_small_crop_is_enlarged_to_the_processors_floor():
    for w, h in ((90, 20), (640, 40), (12, 64), (300, 64)):
        im = vlm.crop_image(np.zeros((h, w, 3), np.uint8))
        assert im.size == vlm.model_size(*im.size) and im.size[0] * im.size[1] >= vlm.MIN_PIXELS
        assert 64 <= vlm.visual_tokens(*im.size) <= 120
        assert (im.size[0] > im.size[1]) == (w > h)          # the aspect kept: wide stays wide


def test_the_crop_stream_draws_what_the_ctc_stream_draws(fake_piles, processor, load_script):
    """For one seed, the crop arm's stream draws the CTC readers' records in
    the order data.Stream draws them (which then sorts each pool by width),
    and cuts the same view: the same draw, the same augmentation."""
    from bestbefore.reader import data
    train_vlm = load_script("train_vlm")
    mix = data.Mix.for_arm(fake_piles, "all", visible_min=0.0)
    ctc = data.Stream(fake_piles, mix, 1, 0.0, 7)
    rng, envs = np.random.default_rng([7, 0]), {}
    want = [ctc.sample(rng, envs) for _ in range(12)]
    for env in envs.values():
        env.close()
    stream = train_vlm.Crops(fake_piles, mix, 0.0, 7, processor)
    it = iter(stream)
    got = [next(it) for _ in range(12)]
    it.close()
    assert [g["pile"] for g in got] == [p for _, _, p, _ in want]
    for g, (view, text, _, _) in zip(got, want):
        n = (g["labels"][0] == vlm.IGNORE).sum()
        assert processor.tokenizer.decode(g["labels"][0, n:]) == text + "<|im_end|>"
        assert g["image_grid_thw"][0].tolist()[1:] == [s // 16 for s in vlm.crop_image(view).size[::-1]]
    # the same seed draws the same again; another seed, others
    again = train_vlm.take(train_vlm.Crops(fake_piles, mix, 0.0, 7, processor), 12)
    assert [a["input_ids"].tolist() for a in again] == [g["input_ids"].tolist() for g in got]
    other = train_vlm.take(train_vlm.Crops(fake_piles, mix, 0.0, 8, processor), 12)
    assert [a["input_ids"].tolist() for a in other] != [g["input_ids"].tolist() for g in got]


def test_a_crop_batch_carries_each_crops_pile(fake_piles, processor, load_script):
    from bestbefore.reader import data
    train_vlm = load_script("train_vlm")
    mix = data.Mix.for_arm(fake_piles, "all", visible_min=0.0)
    batches = train_vlm.crop_loader(train_vlm.Crops(fake_piles, mix, 0.0, 0, processor), 4, 0,
                                    processor.tokenizer.pad_token_id)
    batch = next(iter(batches))
    assert batch["piles"].shape == (4,) and batch["input_ids"].shape[0] == 4
    assert set(batch) == {"input_ids", "attention_mask", "labels", "mm_token_type_ids", "pixel_values",
                          "image_grid_thw", "piles"}


def _read(text, score, k, seconds=1.0):
    return {"text": text, "score": score, "k": k, "seconds": seconds}


def test_two_reads_choose_as_choose_turn_does():
    from bestbefore.reader import crop_scores
    pairs = [[_read("2026 OF", 0.9, 0), _read("FO 2026/12", 0.4, 2)],      # the one that holds a date
             [_read("12/2026", 0.5, 1), _read("12/2027", 0.8, 3)],         # both: the more confident
             [_read("xx", 0.3, 0), _read("yy", 0.6, 2)],                   # neither: the more confident
             [_read("ab", 0.5, 0), _read("cd", 0.5, 2)]]                   # a tie: the first
    flat = [r for p in pairs for r in p]
    chosen = vlm.choose_reads(flat, len(pairs))
    for c, p in zip(chosen, pairs):
        want = crop_scores.choose_turn(p)
        assert (c["text"], c["k"]) == (want["text"], want["k"])
        assert c["seconds"] == 2.0 and c["other"]["k"] != c["k"]
    assert [c["k"] for c in chosen] == [2, 3, 2, 0]


def test_each_crop_is_read_at_decision_14s_two_turns():
    wide, tall = np.zeros((20, 90, 3), np.uint8), np.zeros((90, 20, 3), np.uint8)
    turned = vlm.turned_views([wide, tall])
    assert [(k, q) for k, q, _ in turned] == [(0, 0), (0, 2), (1, 1), (1, 3)]
    assert [v.shape[:2] for _, _, v in turned] == [(20, 90), (20, 90), (20, 90), (20, 90)]


def test_a_crops_confidence_is_its_least_sure_token():
    r = vlm.crop_read("12/2027", [("1", 0.9), ("2", 0.99), ("/", 0.7), ("2", 0.95)], 0.5)
    assert r["score"] == pytest.approx(0.7) and r["text"] == "12/2027"
    assert vlm.crop_read("", [], 0.1)["score"] == 0.0           # an empty read: as a CTC read's


def test_batched_transcriptions_read_as_one_at_a_time(tiny_model, processor):
    """Left-padded batches give each crop the read it gets alone: the
    checkpoints' reads (decision 17) don't depend on their neighbours."""
    images = [vlm.crop_image(np.asarray(_image(i, size))) for i, size in
              enumerate([(90, 20), (300, 40), (60, 60), (500, 30), (120, 24)])]
    tiny_model.eval()
    alone = [vlm.transcribe_with(tiny_model, processor, [im], max_new_tokens=5)[0] for im in images]
    together = vlm.transcribe_with(tiny_model, processor, images, batch=3, max_new_tokens=5)
    assert [a["text"] for a in alone] == [t["text"] for t in together]
    for a, t in zip(alone, together):
        assert [p for _, p in a["tokens"]] == pytest.approx([p for _, p in t["tokens"]], abs=1e-4)
    assert processor.tokenizer.padding_side == "right"          # left as it was


def test_llama_cpp_gets_the_same_crop_chat(processor):
    hf = vlm.prompt_text(processor, vlm.CROP_PROMPT)
    assert hf.replace("<|vision_start|><|image_pad|><|vision_end|>", vlm.MEDIA) == vlm.LLAMA_CROP_PROMPT


def test_a_llama_crop_reply_reads_as_an_hf_read():
    probs = [{"token": t, "logprob": float(np.log(p)), "id": 15} for t, p in
             [("1", 0.9), ("2", 0.99), ("/", 0.6), ("2", 0.97), ("0", 0.99), ("2", 0.95), ("7", 0.8)]]
    probs.append({"token": "", "logprob": float(np.log(0.3)), "id": 151645})     # b12017's turn's end
    out = {"content": "12/2027", "completion_probabilities": probs,
           "timings": {"prompt_n": 110, "prompt_ms": 300.0, "predicted_n": 8, "predicted_ms": 200.0}}
    read = vlm.crop_reply(out, 0.6)
    assert read["text"] == "12/2027" and len(read["tokens"]) == 7
    assert read["score"] == pytest.approx(0.6) and read["prompt_tokens"] == 110 and read["seconds"] == 0.6


def test_a_suite_splits_into_parts_that_cover_it_once(fake_piles, monkeypatch, load_script):
    score_vlm = load_script("score_vlm")
    monkeypatch.setattr(score_vlm, "crop_root", lambda: fake_piles)
    whole = [c.key for c in score_vlm.suite_crops(fake_piles, "real-val")]
    parts = [[c.key for c in score_vlm.suite_crops(fake_piles, "real-val", (k, 3))] for k in (1, 2, 3)]
    assert sum(parts, []) == whole and len(whole) == 8 and [len(p) for p in parts] == [3, 3, 2]
    assert score_vlm.layout("3x8") == (3, 8)


class _FakeServer:
    def __init__(self, name):
        self.name, self.reads = name, 0

    def transcribe(self, image):
        import time
        self.reads += 1
        time.sleep(0.01)
        return {"text": f"{len(image)}", "score": 0.5, "seconds": 0.01, "tokens": [], "prompt_tokens": 1}


def test_reads_spread_over_servers_come_back_in_order(load_script):
    score_vlm = load_script("score_vlm")
    servers = score_vlm.Servers.__new__(score_vlm.Servers)
    servers.servers, servers.count = [_FakeServer("a"), _FakeServer("b"), _FakeServer("c")], 3
    views = [np.zeros((10 + i, 40, 3), np.uint8) for i in range(6)] + [np.zeros((50, 12, 3), np.uint8)]
    reads = score_vlm.transcribe_views(servers, views)
    assert [(r["crop"], r["k"]) for r in reads] == [(k, q) for k, q, _ in vlm.turned_views(views)]
    assert all(s.reads > 0 for s in servers.servers) and sum(s.reads for s in servers.servers) == 14


# --- The photo arm's grammar (S7b, decision 25) ------------------------------------------------------
# A reader for the GBNF subset vlm.ANSWER_GRAMMAR uses (literals, character
# classes, rule names, groups, alternatives, ?), so the tests hold the
# grammar's own text: as a regular expression to match with, and as a
# random generator of the strings it allows.

_GBNF_TOKEN = __import__("re").compile(r'\s*("(?:\\.|[^"\\])*"|\[[^\]]*\]|[A-Za-z][A-Za-z0-9-]*|::=|[()|?])')


def _gbnf(text):
    rules = {}
    for line in text.strip().splitlines():
        name, body = line.split("::=", 1)
        tokens, pos = [], 0
        while pos < len(body.rstrip()):
            m = _GBNF_TOKEN.match(body, pos)
            assert m, f"can't read {body[pos:]!r}"
            tokens.append(m.group(1))
            pos = m.end()
        rules[name.strip()] = tokens
    return rules


def _alt(tokens, i):
    """tokens[i:] as ("alt", [seq, ...]) up to a ')' or the end."""
    seqs, seq = [], []
    while i < len(tokens) and tokens[i] != ")":
        t = tokens[i]
        if t == "|":
            seqs.append(seq)
            seq, i = [], i + 1
            continue
        if t == "(":
            item, i = _alt(tokens, i + 1)
            i += 1                                          # the ')'
        else:
            item, i = (("lit", __import__("json").loads(t)) if t.startswith('"') else
                       ("class", t) if t.startswith("[") else ("ref", t)), i + 1
        if i < len(tokens) and tokens[i] == "?":
            item, i = ("opt", item), i + 1
        seq.append(item)
    seqs.append(seq)
    return ("alt", seqs), i


def _ast(rules, name="root"):
    return _alt(rules[name], 0)[0]


def _regex(rules, node):
    import re
    kind = node[0]
    if kind == "alt":
        return "(?:" + "|".join("".join(_regex(rules, x) for x in seq) for seq in node[1]) + ")"
    if kind == "lit":
        return re.escape(node[1])
    if kind == "class":
        return node[1]
    if kind == "ref":
        return _regex(rules, _ast(rules, node[1]))
    return "(?:" + _regex(rules, node[1]) + ")?"


def _sample(rules, node, rng):
    kind = node[0]
    if kind == "alt":
        seq = node[1][rng.integers(len(node[1]))]
        return "".join(_sample(rules, x, rng) for x in seq)
    if kind == "lit":
        return node[1]
    if kind == "class":
        inside, chars = node[1][1:-1], []
        k = 0
        while k < len(inside):
            if k + 2 < len(inside) and inside[k + 1] == "-":
                chars += [chr(c) for c in range(ord(inside[k]), ord(inside[k + 2]) + 1)]
                k += 3
            else:
                chars.append(inside[k])
                k += 1
        return chars[rng.integers(len(chars))]
    if kind == "ref":
        return _sample(rules, _ast(rules, node[1]), rng)
    return _sample(rules, node[1], rng) if rng.random() < 0.5 else ""


@pytest.fixture(scope="module")
def grammar():
    import re
    rules = _gbnf(vlm.ANSWER_GRAMMAR)
    return rules, re.compile(_regex(rules, _ast(rules)))


def test_the_grammar_takes_the_training_targets_own_form(grammar):
    _, pattern = grammar
    rng = np.random.default_rng(0)
    values = [None, Expiry(2000, 1), Expiry(2099, 12, 31), Expiry(2027, 2, 28), Expiry(2024, 2, 29)]
    values += [Expiry(int(rng.integers(2000, 2100)), int(rng.integers(1, 13)),
                      None if rng.random() < 0.4 else int(rng.integers(1, 29))) for _ in range(300)]
    for expiry in values:
        for mfg in (None, values[int(rng.integers(len(values)))]):
            assert pattern.fullmatch(vlm.Answer(expiry, mfg).json())


@pytest.mark.parametrize("text", [
    '```json\n{"expiry": "2027-03-01", "mfg": null}\n```',     # a fenced answer: what S7's untrained model wrote
    '{"expiry": "03-03-2027", "mfg": null}',                   # a date as printed
    '{"expiry": "04/02/2029", "mfg": null}',
    '{"expiry": "2027-03/2028-03", "mfg": null}',              # a range
    '{"expiry": "2027-03", "mfg": "2025-03"} ',                # anything after the answer
    '{"expiry": null}',                                        # a field left out
    '{"mfg": null, "expiry": null}',                           # another order
    '{"expiry":"2027-03", "mfg": null}',                       # other spacing
    "{'expiry': '2027-03', 'mfg': None}",
    '{"expiry": "1999-03", "mfg": null}',                      # outside 2000-2099
    '{"expiry": "2027-13", "mfg": null}', '{"expiry": "2027-00", "mfg": null}',
    '{"expiry": "2027-03-32", "mfg": null}', '{"expiry": "2027-3-1", "mfg": null}',
    '{"expiry": "", "mfg": null}', '{"expiry": "none", "mfg": null}',
])
def test_the_grammar_takes_nothing_else(grammar, text):
    assert not grammar[1].fullmatch(text)


def test_a_constrained_answer_always_parses(grammar):
    """Every string the grammar allows is JSON with both fields; each is a
    date or null, written back exactly, except a day its month lacks
    ('2027-02-30'), which parses to none (decision 25)."""
    rules, pattern = grammar
    rng = np.random.default_rng(1)
    impossible = 0
    for _ in range(3000):
        text = _sample(rules, _ast(rules), rng)
        assert pattern.fullmatch(text)
        parsed = vlm.parse_answer(text)
        assert not {"no json", "bad json"} & set(parsed.problems)
        written = __import__("json").loads(text)
        for f in vlm.FIELDS:
            got = getattr(parsed.answer, f)
            if got is not None:
                assert str(got) == written[f]
            elif written[f] is not None:
                impossible += 1
                assert f"bad {f}" in parsed.problems and vlm.to_expiry(written[f]) is None
    assert impossible > 0            # the generator does reach days a month lacks


def test_a_grammar_goes_with_the_request_only_when_asked():
    sent = []

    class Server(vlm.LlamaServer):
        def complete(self, image, prompt, max_new_tokens, grammar=None):
            sent.append((prompt, grammar))
            return {"content": '{"expiry": null, "mfg": null}', "completion_probabilities": []}, 0.1

    server = Server.__new__(Server)
    server.ask(b"png")
    server.ask(b"png", grammar=vlm.ANSWER_GRAMMAR)
    server.transcribe(b"png")
    assert sent == [(vlm.LLAMA_PROMPT, None), (vlm.LLAMA_PROMPT, vlm.ANSWER_GRAMMAR), (vlm.LLAMA_CROP_PROMPT, None)]


def test_what_the_grammar_changed_is_listed_photo_by_photo(tmp_path, load_script, monkeypatch):
    from bestbefore import runs
    score_vlm = load_script("score_vlm")
    monkeypatch.setattr(vlm, "VAL_SETS", ("real-val",))
    truth = {"expiry": "2027-03-01", "mfg": None}
    free = [{"key": "a", "truth": truth, "tags": {}, "text": "```03-03-2027```", "confidence": None,
             "answer": {"expiry": None, "mfg": None}},
            {"key": "b", "truth": truth, "tags": {}, "text": "x", "confidence": 0.9,
             "answer": {"expiry": "2027-03-01", "mfg": None}}]
    held = [{**free[0], "text": '{"expiry": "2027-03-03", "mfg": null}', "confidence": 0.2,
             "answer": {"expiry": "2027-03-03", "mfg": None}}, free[1]]
    for name, rows in (("free", free), ("held", held)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "real-val.json").write_text(__import__("json").dumps(rows))
        (tmp_path / f"{name}-run").mkdir()
        runs.write_json(tmp_path / f"{name}-run" / "run.json", {"answers": str(tmp_path / name)})
    args = type("A", (), {"free": str(tmp_path / "free-run"), "grammar": str(tmp_path / "held-run")})
    score_vlm.grammar_diff_cmd(args)
    record = runs.read_json(tmp_path / "held-run" / "run.json")
    assert record["grammar_diff"]["real-val"]["expiry"] == {"none -> wrong": 1, "right -> right": 1}
    assert record["grammar_diff"]["real-val"]["answers_changed"] == 1
    listed = runs.read_json(tmp_path / "held" / "grammar-diff.json")
    assert [r["key"] for r in listed["real-val"]] == ["a"]


# --- The fine-tuned arms (S11) ---------------------------------------------------------------------

def _compared(identical=3, count=(3, 3), differ=None, ours_only=(), official_only=()):
    return {"keys": {"differ": {}, "ours_only": {}, "official_only": {}},
            "tensors": {"count": list(count), "identical": identical, "differ": differ or {},
                        "ours_only": list(ours_only), "official_only": list(official_only)}}


def test_a_projector_is_one_file_only_when_every_tensor_matches(load_script):
    same = load_script("score_vlm").same_tensors
    assert same(_compared())                                        # the metadata may differ: not looked at
    assert not same(_compared(identical=2, differ={"v.blk.0.attn_q.weight": {"max_abs": 1e-3}}))
    assert not same(_compared(count=(3, 4), official_only=["v.extra"]))
    assert not same(_compared(identical=2, count=(3, 2), ours_only=["v.extra"]))


def test_tensors_stops_when_a_pair_held_identical_differs(tmp_path, monkeypatch, load_script):
    from bestbefore import runs
    score_vlm = load_script("score_vlm")
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    found = {"model": _compared(identical=1, differ={"blk.0.attn_q.weight": {}}), "mmproj": _compared()}
    monkeypatch.setattr(score_vlm, "compare_files", lambda ours, other: found[ours.stem])
    pairs = ["model=model.gguf,b.gguf", "mmproj=mmproj.gguf,d.gguf"]
    args = type("A", (), {"pair": pairs, "name": "files", "identical": ["mmproj"]})
    score_vlm.tensors_cmd(args)                      # LoRA moves the model's tensors: only the projector is held
    args.identical, args.name = ["mmproj", "model"], "files-held"
    with pytest.raises(SystemExit, match="model"):
        score_vlm.tensors_cmd(args)
    record = runs.read_json(next((tmp_path / "runs").glob("*-files-held")) / "run.json")
    assert set(record["compared"]) == {"model", "mmproj"}        # recorded before it stops


def test_a_photo_arms_confidences_keep_no_key_and_no_text(load_script):
    score_vlm = load_script("score_vlm")
    photos = [vlm.ValPhoto("store-val/7", Path("7.jpg"), vlm.Answer(Expiry(2027, 3, 1), None)),
              vlm.ValPhoto("store-val/8", Path("8.jpg"), vlm.Answer(None, Expiry(2025, 3, 1))),
              vlm.ValPhoto("real-val/x.jpg", Path("x.jpg"), None)]
    rows = [{"confidence": 0.4, "answer": {"expiry": "2027-03-03", "mfg": None}, "text": "t", "key": "k"},
            {"confidence": 0.9, "answer": {"expiry": "2027-03", "mfg": "2025-03-01"}},
            {"confidence": None, "answer": {"expiry": None, "mfg": None}}]
    assert score_vlm.confidences(rows, photos) == [[0.4, "wrong"], [0.9, "claimed"], [None, None]]


# --- The chain's GPU smokes (S9) -----------------------------------------------------------------

def test_the_gpu_smokes_are_named_apart_from_s7s_cpu_smokes(load_script):
    name = load_script("train_vlm").run_name
    assert name("photos", smoke=True, seed=0, device="cpu") == "m3-vlm-smoke"            # S7's
    assert name("crops", smoke=True, seed=0, device="cpu") == "m3-vlm-crop-smoke"        # S7b's
    assert name("photos", smoke=True, seed=0, device="cuda") == "m3-vlm-smoke-gpu"
    assert name("crops", smoke=True, seed=0, device="cuda") == "m3-vlm-crop-smoke-gpu"
    assert name("photos", smoke=False, seed=0, device="cuda") == "m3-vlm-ft-s0"
    assert name("crops", smoke=False, seed=1, device="cuda") == "m3-vlm-crop-ft-s1"


def test_a_gpu_smoke_trains_on_the_fine_tunes_micro_batches(load_script):
    train_vlm = load_script("train_vlm")
    recipe = train_vlm.recipe_for
    assert (recipe("photos", True, "cpu")["micro"], recipe("photos", True, "cpu")["accum"]) == (1, 2)   # S7's
    assert recipe("photos", True, "cuda") == recipe("photos", False, "cuda") == train_vlm.RECIPE
    assert recipe("crops", True, "cuda")["micro"] == recipe("crops", False, "cuda")["micro"] == 16


def test_a_gpu_smoke_meets_the_fine_tunes_peak_memory_first(load_script):
    """Its first step takes the set's largest photos, the store's (the
    cap's 1,850 visual tokens), the rest keeping their order."""
    largest_first = load_script("train_vlm").largest_first
    kinds = ["gen", "store", "expdate-real", "store", "gen", "store"]
    assert largest_first([0, 2, 1, 4, 3, 5, 1], kinds, 2) == [1, 3, 0, 2, 4, 5, 1]
    assert largest_first([0, 2, 4], kinds, 2) == [0, 2, 4]               # no store photo: as it was


def test_a_smoke_writes_its_progress_beside_its_record(tiny_model, processor, load_script, monkeypatch, tmp_path):
    """train_vlm.py train --smoke end to end on the tiny model (one step):
    its name, progress.json for the chain's watchdog, its probe and its end."""
    import json
    pytest.importorskip("peft")
    from bestbefore import runs
    train_vlm = load_script("train_vlm")
    with vlm.Writer(tmp_path / "set", batch=4) as w:
        for i in range(4):
            w.add(vlm.encode(_image(i)), vlm.Answer(Expiry(2027, i + 1), None), "gen", f"g/{i}.jpg#b0", {})
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setattr(train_vlm, "load_model", lambda device, dtype: (tiny_model, processor))
    monkeypatch.setattr(train_vlm, "validate", lambda *a, **k: {})
    monkeypatch.setattr(train_vlm, "SMOKE", {"steps": 1, "micro": 1, "accum": 1, "probe": 1, "val": 0})
    monkeypatch.setattr("sys.argv", ["train_vlm.py", "train", "--smoke", "--device", "cpu", "--threads", "2",
                                     "--workers", "0", "--set", str(tmp_path / "set")])
    train_vlm.main()
    (run,) = (tmp_path / "runs").iterdir()
    assert run.name.endswith("-m3-vlm-smoke")
    assert runs.read_progress(run) == (True, 1)
    record = json.loads((run / "run.json").read_text())
    assert record["config"]["steps"] == 1 and record["config"]["smoke"] is True
    assert set(record["probe"]) == {"before", "after"} and "ended" in record
