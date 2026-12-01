"""Roles and the expiry (docs/m3-date-reader.md, "Roles and the expiry",
decisions 11 to 13; M3 S8).

Boxes are in pixels of the upright photo (at most 1,600 px on its long
side, decision 3), (x1, y1, x2, y2): gaps are measured in a date's height,
so a box in 0..1 of a photo that isn't square would stretch them. A
keyword box is anything with `.label` (due, prod or code: the detector's
classes, the store's keyword labels) and `.xyxy`.

A date's role comes from the keyword boxes round it, judged in the date's
own upright frame (beside), or from a keyword inside its own read
(parse.roles_in: EXP.FEB 2027, a word glued to the date and boxed with it).
A sideways date's line runs up or down the photo, so every box is first
turned by the date's turn, the quarter turns anticlockwise that stand it
upright (S4's turn for a labelled box; for a read, the turn decision 14
kept). Then "on its line, to its left" and "just above" mean what they say.

Roles veto, the latest date decides (decision 11, choose_expiry); a
shelf-life strip works out an expiry that isn't printed (decision 12); and
a window round the photo's month drops implausible dates (decision 13).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..samples import Expiry
from . import crops, parse

XYXY = tuple[float, float, float, float]

# beside()'s numbers, set on v1-train and v3-train only (S8). They are the
# plan's; the role measure (experiments/m3-pipeline/) reproduces the plan's
# first count with them, the "above" test included as written here.
LINE_OVERLAP = 0.5      # on the date's line: vertical overlap at least this x the smaller height
LINE_GAP = 4.0          # to its left: at most this many date-heights between them
ABOVE_OVERLAP = 0.5     # just above: horizontal overlap at least this x the smaller width
ABOVE_GAP = 2.0         # at most this many date-heights between them
GLUE = 0.3              # a keyword may overlap its date by this x the date's height (a glued word)
ROLE_OF = {"due": "expiry", "prod": "mfg"}


def upright(box: XYXY, turn: int) -> XYXY:
    """`box` as seen once the photo is turned `turn` quarters anticlockwise.
    Only where boxes lie against each other matters here, so the turn is
    about the origin (crops.turn_box with no size): coordinates may go
    negative."""
    return crops.turn_box(box, (0, 0), turn)


@dataclass(frozen=True)
class Near:
    """The keyword a date takes its role from: its index in the keywords
    given, where it lies ("left" on the date's line, or "above"), and the
    gap between them in date-heights (negative: they overlap)."""
    index: int
    side: str
    gap: float


def nearest(date: XYXY, keywords: Sequence, turn: int = 0) -> Near | None:
    """The due or prod box a date takes its role from, in the date's own
    upright frame: the nearest on its line and to its left (vertical overlap
    at least LINE_OVERLAP of the smaller height, the gap at most LINE_GAP
    date-heights, or an overlap of at most GLUE of them for a glued word);
    if there is none, the nearest just above it (horizontal overlap at least
    ABOVE_OVERLAP of the smaller width, the gap at most ABOVE_GAP heights,
    the same overlap allowed). A word to the right of a date or below it
    belongs to something else. Code boxes never give a role. Two keywords
    at exactly the same gap tie, and the one given first wins. That happens
    on hand-drawn label columns sharing one right edge (3 training boxes,
    S8); the plan's scratch script gave such ties to the due word, which
    experiments/m3-pipeline/measure_roles.py does to reproduce it."""
    x1, y1, x2, y2 = upright(date, turn)
    h, w = y2 - y1, x2 - x1
    if h <= 0 or w <= 0:
        return None
    left, above = [], []
    for i, k in enumerate(keywords):
        if k.label not in ROLE_OF:
            continue
        a1, b1, a2, b2 = upright(k.xyxy, turn)
        if min(y2, b2) - max(y1, b1) >= LINE_OVERLAP * min(h, b2 - b1):
            gap = (x1 - a2) / h
            if -GLUE <= gap <= LINE_GAP:
                left.append((gap, i))
        if min(x2, a2) - max(x1, a1) >= ABOVE_OVERLAP * min(w, a2 - a1):
            gap = (y1 - b2) / h
            if -GLUE <= gap <= ABOVE_GAP:
                above.append((gap, i))
    for side, found in (("left", left), ("above", above)):
        if found:
            gap, i = min(found)
            return Near(i, side, gap)
    return None


def beside(date: XYXY, keywords: Sequence, turn: int = 0) -> str | None:
    """The role the keywords round a date give it: 'expiry' (a due word),
    'mfg' (a prod word) or None, as nearest() finds it."""
    near = nearest(date, keywords, turn)
    return ROLE_OF[keywords[near.index].label] if near else None


def role_of(text: str, date: XYXY, keywords: Sequence, turn: int = 0) -> str | None:
    """A read date's role: a keyword inside its own read first (the
    nearest a word can be), else the keyword boxes beside it. A read
    holding both kinds of word leaves it to the boxes."""
    return parse.roles_in(text) or beside(date, keywords, turn)


# --- The plausibility window (decision 13) ----------------------------------------------

# Fixed, not tuned: an expiry more than this many months before the
# photo's month, or after it, is dropped. Off where the month is unknown
# (ExpDate's photos; store photos without EXIF).
MONTHS_BEFORE = 24
MONTHS_AFTER = 120


def _months(year: int, month: int) -> int:
    return year * 12 + month - 1


def plausible(date: Expiry, month: str | None) -> bool:
    """Whether `date` lies in the window round the photo's month
    ('2026-08'), counted in whole months, its day ignored: exactly
    MONTHS_BEFORE before and MONTHS_AFTER after are kept. Always, when
    `month` is None."""
    if month is None:
        return True
    gap = _months(date.year, date.month) - _months(int(month[:4]), int(month[5:7]))
    return -MONTHS_BEFORE <= gap <= MONTHS_AFTER


def before(date: Expiry, month: str) -> bool:
    """Whether `date` falls in a month before the photo's."""
    return _months(date.year, date.month) < _months(int(month[:4]), int(month[5:7]))


# --- The expiry (decision 11) ------------------------------------------------------------

@dataclass(frozen=True)
class Dated:
    """One date the parser found in one read, with that read's role; `read`
    is the read's index in the caller's list."""
    date: Expiry
    role: str | None
    read: int = 0


def dates_in(text: str, role: str | None, read: int = 0) -> list[Dated]:
    """Every date in one crop's read (parse.read_dates: a range gives two),
    each with the read's role."""
    return [Dated(f.date, role, read) for f in parse.read_dates(text)]


# Why choose_expiry answered as it did; the pipeline adds the strip's.
WHY = {"latest": "the latest plausible date",
       "no date": "no read held a date",
       "implausible": "every date fell outside the window",
       "mfg": "the latest date reads as a manufacture date: none",
       "past": "the only date, no role, before the photo's month: none"}


@dataclass(frozen=True)
class Choice:
    """choose_expiry's answer, why (a WHY key), and the latest plausible
    date: the one answered, or the one vetoed (the strip's mfg date)."""
    expiry: Expiry | None
    why: str
    date: Dated | None = None


def _order(d: Expiry) -> tuple[int, int, int]:
    """Later is larger; a month-only date counts as its month's end (dates.latest's rule)."""
    return d.year, d.month, d.day or 31


def choose_expiry(found: Sequence[Dated], month: str | None) -> Choice:
    """Decision 11. The expiry is the latest printed date, since mfg,
    packing and import dates come before it; roles only veto. Of the dates
    in the window round `month` (decision 13), the latest; the answer is
    none, not the next date, when a read of it takes the mfg role (a prod
    word beside it, or MFG, PKD, IMPORT inside it: a wrong date is worse
    than none), or when it is the photo's only date (one value, however
    often read), takes no role and falls before the photo's month (an mfg
    date with its word missed)."""
    if not found:
        return Choice(None, "no date")
    kept = [f for f in found if plausible(f.date, month)]
    if not kept:
        return Choice(None, "implausible")
    top = max(_order(f.date) for f in kept)
    latest = [f for f in kept if _order(f.date) == top]
    if vetoed := next((f for f in latest if f.role == "mfg"), None):
        return Choice(None, "mfg", vetoed)
    first = latest[0]
    lone = len({f.date for f in kept}) == 1 and all(f.role is None for f in latest)
    if lone and month is not None and before(first.date, month):
        return Choice(None, "past", first)
    return Choice(first.date, "latest", first)


# --- The shelf-life strip (decision 12) -------------------------------------------------

# The strip after a due word: STRIP_LENGTH of its heights long, STRIP_HEIGHT
# high about its centre line. Decision 12 said 12 heights; the owner made it
# 24 after S8 (2026-12-01): one design's "... 24 MONTHS FROM DATE OF
# MANUFACTURE" runs 15 to 23 heights past its word, and 24 holds 7 of the 8
# derived training phrases, none wrong, where 12 held 4.
STRIP_LENGTH = 24.0
STRIP_HEIGHT = 1.4


def life_strip(due: XYXY, size: tuple[int, int], turn: int = 0) -> XYXY | None:
    """The strip after a due word on its line, in pixels of the photo of
    `size` (as it lies): in the word's upright frame (turned `turn`
    quarters anticlockwise), from its right edge STRIP_LENGTH of its
    heights long and STRIP_HEIGHT high about its centre line, clipped to
    the photo; None when nothing of it lies inside."""
    w, h = (size if turn % 2 == 0 else size[::-1])
    x1, y1, x2, y2 = crops.turn_box(due, size, turn)
    height, mid = y2 - y1, (y1 + y2) / 2
    strip = (max(0.0, x2), max(0.0, mid - STRIP_HEIGHT / 2 * height),
             min(float(w), x2 + STRIP_LENGTH * height), min(float(h), mid + STRIP_HEIGHT / 2 * height))
    if strip[2] <= strip[0] or strip[3] <= strip[1]:
        return None
    return crops.turn_box(strip, (w, h), (4 - turn) % 4)


def free_due(dates: Sequence[tuple[XYXY, int]], keywords: Sequence) -> list[int]:
    """Decision 12's due words "with no date after them": the due boxes
    that no date, each (box, turn), takes its role from (nearest()), as
    indices into `keywords`, in their order."""
    taken = {n.index for box, turn in dates if (n := nearest(box, keywords, turn))}
    return [i for i, k in enumerate(keywords) if k.label == "due" and i not in taken]


def strips(choice: Choice, dates: Sequence[tuple[XYXY, int]], keywords: Sequence,
           size: tuple[int, int]) -> list[XYXY]:
    """Where decision 12 reads, in order: only when choose_expiry vetoed a
    date (an mfg date was read and no expiry came out), the strip after
    each due word no date took, in the vetoed date's frame (its read's
    turn), the word nearest that date first. `dates` are the reads' boxes
    and turns, in the order `Dated.read` counts them. What a strip's
    shelf life counts from is manufactured()'s date."""
    if choice.why not in ("mfg", "past"):
        return []
    box, turn = dates[choice.date.read]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def distance(i: int) -> float:
        k = keywords[i].xyxy
        return ((k[0] + k[2]) / 2 - cx) ** 2 + ((k[1] + k[3]) / 2 - cy) ** 2
    found = (life_strip(keywords[i].xyxy, size, turn) for i in sorted(free_due(dates, keywords), key=distance))
    return [s for s in found if s is not None]


def manufactured(found: Sequence[Dated], choice: Choice, month: str | None) -> Expiry | None:
    """The date a shelf life counts from, where choose_expiry vetoed a date
    (None where it didn't): the earliest date in the window that reads as a
    manufacture date, since mfg, packing and import dates come in that
    order and a printed shelf life counts from manufacture (S8: on one
    store design the vetoed, latest date is the import date); with none,
    the vetoed date itself (a lone date with no role)."""
    if choice.why not in ("mfg", "past"):
        return None
    made = [f.date for f in found if f.role == "mfg" and plausible(f.date, month)]
    return min(made, key=_order) if made else choice.date.date


def derive(mfg: Expiry, text: str, month: str | None) -> Expiry | None:
    """The expiry a strip's read gives: the mfg date plus its shelf life
    (parse.shelf_life, parse.add_months), if it reads as one and the result
    lies in the window (decision 13)."""
    months = parse.shelf_life(text)
    if months is None:
        return None
    expiry = parse.add_months(mfg, months)
    return expiry if plausible(expiry, month) else None
