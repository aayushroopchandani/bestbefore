"""M3's pipeline: a photo to its expiry, with the trace of where it was
lost (docs/m3-date-reader.md, "How M3 reads a photo", "End to end
(photos)"; M3 S8).

    photo, upright, at most 1,600 px on its long side (decision 3)
      -> detector boxes, every one with its confidence (found_boxes)
      -> each date box cut as the crop suites cut it, at R1's padding (views)
      -> read at its two turns, the read decision 14 keeps (read_oriented):
         vlm.turned_views, then crop_scores.choose_turn
      -> at a detector threshold: each kept read's dates and role, the
         expiry chosen, the strip read where a date was vetoed (expiry_of;
         reader/roles.py)
      -> right, wrong or none against the truth, and where it was lost (trace)

Any reader: a `Reader` reads each view it is given as it is, returning
{"text", "score"} per view, `score` the read's confidence (decision 15).
ctc_reader wraps a CTC reader through onnx_run (the CRNN, PP-OCRv6); the
VLM's crop arm reads through llama-server (scripts/score_pipeline.py), the
same crops, the same two reads, the same parser (decision 23).

The detector runs once per photo at its lowest confidence and every date
box at or above a floor is read once (read_boxes); a threshold then only
filters (expiry_of), so R6's sweep costs nothing. A strip is read only
where a threshold's rules ask for it, and once (strip_reader caches).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..detection_eval import iou
from ..samples import Expiry
from ..scoring import OUTCOMES, score
from . import crop_scores, crops, roles

XYXY = tuple[float, float, float, float]
Reader = Callable[[Sequence[np.ndarray]], list[dict]]
KEYWORDS = ("due", "prod", "code")
FOUND_IOU = 0.5         # the detector found the expiry: a date box at this IoU with its labelled box
# Where a photo was lost ("End to end (photos)"): the first stage that failed it.
LOST = ("detector", "reader", "role", "derived", "right")


@dataclass(frozen=True)
class Found:
    """A detector box in pixels of the photo as it lies."""
    label: str
    xyxy: XYXY
    conf: float


def found_boxes(predictions: Sequence, size: tuple[int, int]) -> list[Found]:
    """The detector's predictions (detection_eval.Prediction, 0..1) in pixels."""
    return [Found(p.label, crops.to_pixels(p.xyxy, size), float(p.conf)) for p in predictions]


# --- Cutting and reading ------------------------------------------------------------------

def view(rgb: np.ndarray, box: XYXY, pad: float, turn: int = 0) -> np.ndarray:
    """One box as a reader sees it, cut as the crop suites cut theirs
    (decision 4): crops.cut with its margin, the box's short side shrunk to
    at most crops.MAX_SHORT, turned `turn` quarters; then the box with `pad`
    (data.plain_view's cut)."""
    crop, inside = crops.cut(Image.fromarray(rgb), box, turn)
    a = np.asarray(crop)
    x0, y0, x1, y1 = crops.view_rect(inside, (a.shape[1], a.shape[0]), pad)
    return np.ascontiguousarray(a[y0:y1, x0:x1])


def views(image: Image.Image, boxes: Sequence[XYXY], pad: float) -> list[np.ndarray]:
    """Each box (pixels of `image`) as a reader sees it, as it lies."""
    rgb = np.asarray(image.convert("RGB"))
    return [view(rgb, b, pad) for b in boxes]


def read_oriented(views: Sequence[np.ndarray], reader: Reader) -> list[dict]:
    """Decision 14: each view read at its two quarter turns
    (vlm.turned_views: a wide view at 0 and 2, a tall one at 1 and 3), in
    one call of the reader; per view the read crop_scores.choose_turn keeps
    (the one that holds a date, then the more confident), with its turn `k`
    and the other read beside it."""
    from .vlm import turned_views
    turned = turned_views(views)
    reads = reader([v for _, _, v in turned]) if turned else []
    out = []
    for i in range(len(views)):
        pair = [{**reads[2 * i + j], "k": turned[2 * i + j][1]} for j in (0, 1)]
        chosen = crop_scores.choose_turn(pair)
        other = pair[1] if chosen is pair[0] else pair[0]
        out.append({**chosen, "other": {key: other.get(key) for key in ("text", "score", "k")}})
    return out


def ctc_reader(probs_of, spec=None, batch: int = 64) -> Reader:
    """A CTC reader (onnx_run's probabilities function: an OnnxReader, a
    TorchReader) as a Reader, read through onnx_run's one pre- and
    post-processing; its confidence the least sure character."""
    from . import onnx_run
    spec = spec or onnx_run.M3_SPEC

    def read(views: Sequence[np.ndarray]) -> list[dict]:
        return [{"text": r.text, "score": r.confidence} for r in onnx_run.read(probs_of, views, batch, spec)]
    return read


@dataclass(frozen=True)
class BoxRead:
    """A date box the detector gave and the read decision 14 kept: its text,
    confidence and turn (the quarter turns anticlockwise it was read at),
    and the other read's text and confidence."""
    box: Found
    text: str
    score: float | None
    turn: int
    other: dict


def read_boxes(image: Image.Image, found: Sequence[Found], reader: Reader, pad: float,
               floor: float) -> list[BoxRead]:
    """Every date box at or above `floor`, read once, in the order found."""
    dates = [f for f in found if f.label == "date" and f.conf >= floor]
    reads = read_oriented(views(image, [f.xyxy for f in dates], pad), reader)
    return [BoxRead(f, r["text"], r.get("score"), r["k"], r["other"]) for f, r in zip(dates, reads)]


def strip_reader(image: Image.Image, reader: Reader) -> Callable[[XYXY, int], str]:
    """read(strip, turn): a shelf-life strip (pixels of `image`) cut as a
    date box is, turned `turn` quarters (the vetoed date's read's turn),
    read once at that turn, its text; each strip read once however often
    it is asked for."""
    rgb = np.asarray(image.convert("RGB"))
    cache: dict = {}

    def read(strip: XYXY, turn: int) -> str:
        key = (tuple(round(v, 3) for v in strip), turn % 4)
        if key not in cache:
            cache[key] = reader([view(rgb, strip, 0.0, turn)])[0]["text"]
        return cache[key]
    read.cache = cache
    return read


# --- The expiry, at a threshold -------------------------------------------------------------

@dataclass(frozen=True)
class Result:
    """A photo's answer at one threshold: the expiry or None, why (a
    roles.WHY key, or "derived"), roles.choose_expiry's choice, the date
    reads found at the threshold and those kept (min_score), each kept
    read's role, and what the strips read."""
    expiry: Expiry | None
    why: str
    choice: roles.Choice
    found: tuple[BoxRead, ...]
    kept: tuple[BoxRead, ...]
    roles: tuple[str | None, ...]
    strip_texts: tuple[str, ...] = ()


def expiry_of(reads: Sequence[BoxRead], found: Sequence[Found], size: tuple[int, int], month: str | None,
              threshold: float = 0.0, min_score: float | None = None,
              read_strip: Callable[[XYXY, int], str] | None = None) -> Result:
    """The expiry of one photo of `size` at a detector threshold: the date
    reads and keyword boxes at or above it, reads under `min_score` (R4's
    threshold) dropped; each read's role (roles.role_of, in its own turn's
    frame); roles.choose_expiry with the photo's month (decision 13: None
    turns the window off); then, if `read_strip` is given (R5) and a date
    was vetoed, the strips after the free due words, nearest first, until
    one reads as a shelf life (roles.derive), counted from the earliest
    manufacture date (roles.manufactured)."""
    at = tuple(r for r in reads if r.box.conf >= threshold)
    kept = tuple(r for r in at if min_score is None or (r.score is not None and r.score >= min_score))
    keywords = [f for f in found if f.label in KEYWORDS and f.conf >= threshold]
    roles_of = tuple(roles.role_of(r.text, r.box.xyxy, keywords, r.turn) for r in kept)
    dated = [x for i, (r, role) in enumerate(zip(kept, roles_of)) for x in roles.dates_in(r.text, role, i)]
    choice = roles.choose_expiry(dated, month)
    expiry, why, texts = choice.expiry, choice.why, []
    if read_strip is not None:
        boxes = [(r.box.xyxy, r.turn) for r in kept]
        for strip in roles.strips(choice, boxes, keywords, size):
            texts.append(read_strip(strip, boxes[choice.date.read][1]))
            if (derived := roles.derive(roles.manufactured(dated, choice, month), texts[-1], month)) is not None:
                expiry, why = derived, "derived"
                break
    return Result(expiry, why, choice, at, kept, roles_of, tuple(texts))


# --- Where a photo was lost ---------------------------------------------------------------------

@dataclass(frozen=True)
class Truth:
    """What a photo should give. `how`: "printed" (the expiry is printed:
    `boxes` hold its labelled boxes, pixels of the photo as it lies),
    "derived" (worked out from the mfg date and a shelf life) or "none" (no
    expiry in frame: other-face, or no date). `expiry` None with "none"."""
    expiry: Expiry | None
    how: str
    boxes: tuple[XYXY, ...] = ()
    tag: str | None = None


def trace(result: Result, truth: Truth) -> dict:
    """The photo's score and where it was lost (LOST): right; for a printed
    expiry, the detector (no date box at FOUND_IOU with its box at the
    threshold), the reader (a box found, but no kept read of one gives the
    expiry: misread, no date, or under min_score) or the role (read right,
    another date chosen or a veto); for a derived expiry, the role (a
    printed date claimed) or the derivation (the strip found no phrase, or
    misread it); with no expiry in frame, right when none is claimed and
    the role when a date is (any date there is a wrong read, counted apart:
    `score` stays None)."""
    claimed = result.expiry is not None
    if truth.how == "none":
        return {"score": None, "claimed": claimed, "lost": "role" if claimed else "right", "why": result.why}
    outcome = score(truth.expiry, result.expiry)
    if outcome == "right":
        lost = "right"
    elif truth.how == "derived":
        lost = "role" if claimed and result.why != "derived" else "derived"
    else:
        on_expiry = [r for r in result.found if any(iou(r.box.xyxy, t) >= FOUND_IOU for t in truth.boxes)]
        read_right = [r for r in on_expiry if r in result.kept
                      and any(score(truth.expiry, x.date) == "right" for x in roles.dates_in(r.text, None))]
        lost = "detector" if not on_expiry else "reader" if not read_right else "role"
    return {"score": outcome, "claimed": claimed, "lost": lost, "why": result.why}


def summarise(rows: Sequence[dict]) -> dict:
    """Counts over per-photo rows (each with `how`, `tag`, `score`,
    `claimed`, `lost`): printed expiries right / wrong / none, all and by
    tag; derived expiries apart; photos with no expiry in frame apart (a
    date claimed there is wrong); and where photos were lost, by how."""
    def tally(rs) -> dict:
        c = Counter(r["score"] for r in rs)
        return {"n": len(rs), **{o: c[o] for o in OUTCOMES}}
    printed = [r for r in rows if r["how"] == "printed"]
    tags = dict.fromkeys(r["tag"] for r in printed)
    none = [r for r in rows if r["how"] == "none"]
    return {"printed": {"all": tally(printed), "by_tag": {t: tally([r for r in printed if r["tag"] == t]) for t in tags}},
            "derived": tally([r for r in rows if r["how"] == "derived"]),
            "no_expiry": {"n": len(none), "claimed": sum(r["claimed"] for r in none)},
            "lost": {how: dict(Counter(r["lost"] for r in rows if r["how"] == how))
                     for how in dict.fromkeys(r["how"] for r in rows)}}
