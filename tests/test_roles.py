"""Roles and the expiry (reader/roles.py; docs/m3-date-reader.md, "Roles
and the expiry", decisions 11 to 13), on made-up layouts.

Layouts are drawn upright in pixels, every date 20 px high (H), then turned
the way a photo might show them: `shown` turns every box of a layout as a
photo turned `q` quarters anticlockwise shows it, and the date's turn, the
one that stands it upright again, is (4 - q) % 4.
"""
import pytest

from bestbefore.reader import crops, roles
from bestbefore.samples import Box
from bestbefore.store import parse_date

H = 20.0                    # every date's height
SIZE = (400, 300)           # the upright layout's photo


def kw(label, x1, y1, x2, y2):
    return Box(label, (x1, y1, x2, y2))


def shown(boxes, q, size=SIZE):
    """The boxes (Box or xyxy) as a photo turned q quarters anticlockwise shows them."""
    def turn(b):
        if isinstance(b, Box):
            return Box(b.label, crops.turn_box(b.xyxy, size, q))
        return crops.turn_box(b, size, q)
    return [turn(b) for b in boxes]


def back(q):
    """The date's turn on a photo turned q quarters: what stands it upright."""
    return (4 - q) % 4


# --- beside(): on its line and to its left, else just above ------------------------------

# Two lines: MFG: date / EXP: date.
MFG_WORD, MFG_DATE = kw("prod", 100, 100, 160, 120), (170, 100, 300, 120)
EXP_WORD, EXP_DATE = kw("due", 100, 130, 160, 150), (170, 130, 300, 150)
TWO_LINES = [MFG_WORD, EXP_WORD]


def test_a_keyword_on_the_line_to_the_left_gives_its_role():
    assert roles.beside(MFG_DATE, TWO_LINES) == "mfg"
    assert roles.beside(EXP_DATE, TWO_LINES) == "expiry"


def test_no_keyword_no_role():
    assert roles.beside(EXP_DATE, []) is None


def test_code_words_never_give_a_role():
    lot = kw("code", 140, 130, 165, 150)        # nearer than EXP:, still not a role
    assert roles.beside(EXP_DATE, [EXP_WORD, lot]) == "expiry"
    assert roles.beside(EXP_DATE, [lot]) is None


def test_the_nearest_keyword_to_the_left_wins():
    prod, due, date = kw("prod", 0, 0, 40, 20), kw("due", 50, 0, 90, 20), (100, 0, 180, 20)
    assert roles.beside(date, [prod, due]) == "expiry"
    assert roles.beside(date, [due, prod]) == "expiry"
    near = roles.nearest(date, [prod, due])
    assert near.index == 1 and near.side == "left" and near.gap == pytest.approx(0.5)


def test_a_tie_goes_to_the_keyword_given_first():
    """A hand-drawn label column: MFG: and EXP: share one right edge and the
    date sits half a line off them, on both lines. Exactly equal gaps go to
    the first keyword given (the plan's scratch script gave them to the due
    word: S8, 3 such boxes on the training photos). A word a hair nearer
    wins whatever the order."""
    date = (100, 10, 220, 30)
    prod, due = kw("prod", 40, 0, 90, 20), kw("due", 40, 20, 90, 40)
    assert roles.nearest(date, [prod, due]).gap == roles.nearest(date, [due, prod]).gap
    assert roles.beside(date, [prod, due]) == "mfg"
    assert roles.beside(date, [due, prod]) == "expiry"
    nearer = kw("due", 40, 20, 90.5, 40)
    assert roles.beside(date, [prod, nearer]) == roles.beside(date, [nearer, prod]) == "expiry"


def test_a_keyword_to_the_right_is_the_next_dates_not_this_ones():
    """Only on the date's own side: a word after a date belongs to what follows it."""
    d1, due, d2 = (0, 0, 80, 20), kw("due", 90, 0, 130, 20), (140, 0, 220, 20)
    assert roles.beside(d1, [due]) is None
    assert roles.beside(d2, [due]) == "expiry"


def test_two_dates_on_one_line_each_take_their_own_word():
    prod, mfg = kw("prod", 0, 0, 40, 20), (45, 0, 165, 20)
    due, exp = kw("due", 175, 0, 215, 20), (220, 0, 340, 20)
    assert roles.beside(mfg, [prod, due]) == "mfg"
    assert roles.beside(exp, [prod, due]) == "expiry"


def test_a_range_in_two_boxes_the_word_reaches_the_first_date_only():
    """EXP 03/25 - 03/27: the second date is 4.75 heights from the word."""
    due, d1, d2 = kw("due", 0, 0, 40, 20), (45, 0, 125, 20), (135, 0, 215, 20)
    assert roles.beside(d1, [due]) == "expiry"
    assert roles.beside(d2, [due]) is None


def test_the_left_gap_is_at_most_four_heights():
    date = (200, 0, 300, 20)
    at = kw("due", 100, 0, 200 - roles.LINE_GAP * H, 20)
    past = kw("due", 100, 0, 200 - roles.LINE_GAP * H - 1, 20)
    assert roles.beside(date, [at]) == "expiry"
    assert roles.beside(date, [past]) is None


def test_on_its_line_needs_half_the_smaller_height_of_overlap():
    date = (100, 0, 220, 20)
    half = kw("due", 40, 10, 90, 30)            # 10 px of overlap, half of 20
    less = kw("due", 40, 11, 90, 31)            # 9 px
    assert roles.beside(date, [half]) == "expiry"
    assert roles.beside(date, [less]) is None
    small = kw("due", 40, 15, 90, 25)           # a word half the date's height, inside its line
    assert roles.beside(date, [small]) == "expiry"


def test_a_glued_word_may_overlap_its_date_by_0_3_of_its_height():
    """EXP:12/2027 boxed as two touching boxes: the word overlaps the date a little."""
    date = (170, 130, 300, 150)
    glued = kw("due", 100, 130, 170 + roles.GLUE * H, 150)
    deeper = kw("due", 100, 130, 170 + roles.GLUE * H + 1, 150)
    assert roles.beside(date, [glued]) == "expiry"
    assert roles.nearest(date, [glued]).gap == pytest.approx(-roles.GLUE)
    assert roles.beside(date, [deeper]) is None


def test_else_a_keyword_just_above():
    due, date = kw("due", 100, 0, 160, 20), (100, 25, 220, 45)
    assert roles.beside(date, [due]) == "expiry"
    assert roles.nearest(date, [due]).side == "above"


def test_a_keyword_on_the_line_beats_one_above():
    above, left, date = kw("due", 100, 0, 160, 20), kw("prod", 40, 25, 90, 45), (100, 25, 220, 45)
    assert roles.beside(date, [above, left]) == "mfg"


def test_above_needs_half_the_smaller_width_of_overlap():
    date = (100, 25, 220, 45)
    half = kw("due", 190, 0, 250, 20)           # 30 px of overlap, half of 60
    less = kw("due", 191, 0, 251, 20)
    assert roles.beside(date, [half]) == "expiry"
    assert roles.beside(date, [less]) is None


def test_above_the_gap_is_at_most_two_heights_and_a_glued_word_may_overlap():
    date = (100, 100, 220, 120)
    at = kw("due", 100, 0, 160, 100 - roles.ABOVE_GAP * H)
    past = kw("due", 100, 0, 160, 100 - roles.ABOVE_GAP * H - 1)
    glued = kw("due", 100, 80, 160, 100 + roles.GLUE * H)
    deeper = kw("due", 100, 80, 160, 100 + roles.GLUE * H + 1)
    assert roles.beside(date, [at]) == "expiry"
    assert roles.beside(date, [past]) is None
    assert roles.beside(date, [glued]) == "expiry"
    assert roles.beside(date, [deeper]) is None


def test_a_keyword_below_is_no_role():
    date, below = (100, 0, 220, 20), kw("due", 100, 25, 160, 45)
    assert roles.beside(date, [below]) is None


@pytest.mark.parametrize("q", [1, 2, 3])
def test_a_turned_panel_is_judged_in_the_dates_own_upright_frame(q):
    """The same two lines on a photo turned q quarters: with the date's turn
    the roles come out as upright."""
    words = shown(TWO_LINES, q)
    mfg, exp = shown([MFG_DATE, EXP_DATE], q)
    assert roles.beside(mfg, words, back(q)) == "mfg"
    assert roles.beside(exp, words, back(q)) == "expiry"
    assert roles.nearest(exp, words, back(q)).gap == pytest.approx(0.5)


def test_upside_down_unturned_the_words_fall_to_the_right():
    words = shown(TWO_LINES, 2)
    mfg, exp = shown([MFG_DATE, EXP_DATE], 2)
    assert roles.beside(mfg, words, 0) is None
    assert roles.beside(exp, words, 0) is None


@pytest.mark.parametrize("q", [1, 3])
def test_sideways_the_wrong_quarter_reads_the_panel_upside_down(q):
    """A tall date read at the other of its two turns (decision 14's
    alternative): its keyword falls to the right, so no role."""
    words = shown(TWO_LINES, q)
    (exp,) = shown([EXP_DATE], q)
    assert roles.beside(exp, words, (back(q) + 2) % 4) is None


def test_gaps_are_in_the_dates_height_whichever_way_it_runs():
    """A sideways date's height is its box's width in the photo."""
    words = shown([kw("due", 100, 130, 170 - 4 * H, 150)], 1)
    (date,) = shown([EXP_DATE], 1)
    assert roles.nearest(date, words, back(1)).gap == pytest.approx(4.0)


# --- role_of(): a keyword inside the read first --------------------------------------

def test_a_keyword_inside_the_read_wins_over_the_boxes():
    """The hand-stamped pack's boxes take in EXP. and MFG: (S4)."""
    above = kw("prod", 170, 100, 230, 120)       # just above the expiry
    assert roles.beside(EXP_DATE, [above]) == "mfg"
    assert roles.role_of("EXP.FEB 2027", EXP_DATE, [above]) == "expiry"
    assert roles.role_of("MFG:FEB 2025", EXP_DATE, [EXP_WORD]) == "mfg"
    assert roles.role_of("FEB 2027", EXP_DATE, [above]) == "mfg"


def test_a_read_with_both_words_leaves_it_to_the_boxes():
    assert roles.role_of("MFG 01/25 EXP 01/27", EXP_DATE, [EXP_WORD]) == "expiry"
    assert roles.role_of("MFG 01/25 EXP 01/27", EXP_DATE, []) is None


# --- choose_expiry(): roles veto, the latest date decides (decision 11) ------------------

def d(text: str):
    return parse_date(text)


def found(*pairs, read=0):
    """Dated dates from (value, role) pairs, each from its own read."""
    return [roles.Dated(d(v), role, read + k) for k, (v, role) in enumerate(pairs)]


def test_the_latest_date_is_the_expiry():
    c = roles.choose_expiry(found(("2025-03-11", "mfg"), ("2027-03-10", "expiry")), "2026-08")
    assert (str(c.expiry), c.why) == ("2027-03-10", "latest")
    c = roles.choose_expiry(found(("2027-03-07", None), ("2025-03-07", None), ("2025-05", None)), "2026-08")
    assert str(c.expiry) == "2027-03-07"


def test_a_prod_word_beside_the_latest_date_makes_the_answer_none_not_the_next_date():
    """An mfg-only photo with an earlier date too (an import date before the mfg)."""
    c = roles.choose_expiry(found(("2025-02-19", "mfg"), ("2025-01-10", None)), "2026-08")
    assert (c.expiry, c.why, str(c.date.date)) == (None, "mfg", "2025-02-19")


def test_a_manufacture_word_inside_the_latest_dates_read_vetoes_it():
    for text in ("MFG:FEB 2025", "PKD 02/2025", "IMPORT 02/2025", "Mfd. 02/2025"):
        role = roles.role_of(text, EXP_DATE, [])
        c = roles.choose_expiry(roles.dates_in(text, role), "2026-08")
        assert (c.expiry, c.why) == (None, "mfg"), text


def test_a_range_in_one_read_gives_both_dates_and_the_later_wins():
    dates = roles.dates_in("03/2025-03/2027", "expiry", read=4)
    assert [str(x.date) for x in dates] == ["2025-03", "2027-03"] and {x.read for x in dates} == {4}
    assert str(roles.choose_expiry(dates, "2026-08").expiry) == "2027-03"


def test_a_lone_date_with_no_role_before_the_photos_month_is_none():
    c = roles.choose_expiry(found(("2026-07-30", None)), "2026-08")
    assert (c.expiry, c.why) == (None, "past")


def test_a_lone_date_is_answered_with_a_role_in_the_photos_month_or_without_a_month():
    assert str(roles.choose_expiry(found(("2026-05-18", "expiry")), "2026-08").expiry) == "2026-05-18"
    assert str(roles.choose_expiry(found(("2026-08-04", None)), "2026-08").expiry) == "2026-08-04"
    assert str(roles.choose_expiry(found(("2026-07-30", None)), None).expiry) == "2026-07-30"


def test_a_lone_date_is_one_value_however_often_it_is_read():
    """The same mfg date printed twice, no role: still the photo's only date."""
    c = roles.choose_expiry(found(("2026-04", None), ("2026-04", None)), "2026-08")
    assert (c.expiry, c.why) == (None, "past")
    c = roles.choose_expiry(found(("2026-05", None), ("2026-06", None)), "2026-08")
    assert str(c.expiry) == "2026-06"            # two dates: not lone, the latest answered


def test_two_reads_of_the_latest_date_one_beside_a_prod_word_veto():
    """Contradictory roles on the latest date: none, as a wrong date is worse than none."""
    c = roles.choose_expiry(found(("2027-02", "expiry"), ("2027-02", "mfg"), ("2025-02", "mfg")), "2026-08")
    assert (c.expiry, c.why) == (None, "mfg")


def test_a_month_only_date_counts_as_its_months_end():
    c = roles.choose_expiry(found(("2027-01-15", None), ("2027-01", None)), None)
    assert str(c.expiry) == "2027-01"


def test_no_date_no_answer():
    assert roles.choose_expiry([], "2026-08") == roles.Choice(None, "no date", None)


# --- The plausibility window (decision 13) ----------------------------------------------

@pytest.mark.parametrize("value, kept", [
    ("2024-08", True), ("2024-08-01", True), ("2024-07-31", False), ("2024-07", False),     # 24 months before
    ("2036-08", True), ("2036-08-31", True), ("2036-09-01", False), ("2036-09", False),     # 120 months after
    ("2026-08-15", True)])
def test_the_window_keeps_24_months_before_and_120_after_the_photos_month(value, kept):
    assert roles.plausible(d(value), "2026-08") is kept


def test_the_window_is_off_without_a_month():
    """ExpDate's photos carry no date, nor do store photos without EXIF."""
    assert roles.plausible(d("2015-01"), None) and roles.plausible(d("2039-12"), None)


def test_an_implausible_date_is_dropped_as_a_candidate():
    """08/2027 misread as 08/2037: dropped, so the latest plausible date decides."""
    c = roles.choose_expiry(found(("2037-08", "expiry"), ("2027-08", None), ("2025-08", "mfg")), "2026-08")
    assert str(c.expiry) == "2027-08"
    c = roles.choose_expiry(found(("2037-08", "expiry"), ("2025-08", "mfg")), "2026-08")
    assert (c.expiry, c.why) == (None, "mfg")
    c = roles.choose_expiry(found(("2037-08", "expiry"), ("2022-08", "mfg")), "2026-08")
    assert (c.expiry, c.why) == (None, "implausible")


def test_the_window_is_off_for_expdate():
    c = roles.choose_expiry(found(("2018-02", None), ("2016-02", None)), None)
    assert str(c.expiry) == "2018-02"


# --- The shelf-life strip (decision 12) --------------------------------------------------

DUE = (100.0, 100.0, 200.0, 120.0)       # 20 px high
PHOTO = (1000, 800)


def test_the_strip_is_24_due_word_heights_long_and_1_4_high():
    """Decision 12 as the owner changed it after S8 (12 heights held 4 of 8 derived phrases)."""
    assert (roles.STRIP_LENGTH, roles.STRIP_HEIGHT) == (24.0, 1.4)


def test_the_strip_runs_from_the_due_words_right_edge_along_its_line():
    half = roles.STRIP_HEIGHT / 2 * 20
    assert roles.life_strip(DUE, PHOTO) == pytest.approx((200, 110 - half, 200 + roles.STRIP_LENGTH * 20, 110 + half))
    assert roles.life_strip(DUE, PHOTO) == pytest.approx((200, 96, 680, 124))


def test_the_strip_is_clipped_to_the_photo():
    assert roles.life_strip((850, 0, 900, 20), PHOTO) == pytest.approx((900, 0, 1000, 24))
    assert roles.life_strip((900, 100, 1000, 120), PHOTO) is None


@pytest.mark.parametrize("q", [1, 2, 3])
def test_a_sideways_strip_runs_along_the_due_words_line_in_the_photo(q):
    (due,) = shown([DUE], q, PHOTO)
    turned_size = PHOTO if q % 2 == 0 else PHOTO[::-1]
    (want,) = shown([roles.life_strip(DUE, PHOTO)], q, PHOTO)
    assert roles.life_strip(due, turned_size, back(q)) == pytest.approx(want)


def test_free_due_words_are_the_ones_no_date_took():
    """EXP: date on one line; 'Best Before' alone on the next, its phrase after it."""
    lone = kw("due", 100, 160, 200, 180)
    words = [MFG_WORD, EXP_WORD, lone]
    assert roles.free_due([(MFG_DATE, 0), (EXP_DATE, 0)], words) == [2]
    assert roles.free_due([(MFG_DATE, 0)], words) == [1, 2]
    assert roles.free_due([], [MFG_WORD]) == []


def test_strips_only_where_a_date_was_vetoed_nearest_that_date_first():
    near_due, far_due = kw("due", 100, 160, 200, 180), kw("due", 100, 400, 200, 420)
    words = [MFG_WORD, far_due, near_due]
    dates = [(MFG_DATE, 0)]
    vetoed = roles.choose_expiry([roles.Dated(d("2025-01-10"), "mfg", 0)], "2026-08")
    assert roles.strips(vetoed, dates, words, PHOTO) == [roles.life_strip(near_due.xyxy, PHOTO),
                                                         roles.life_strip(far_due.xyxy, PHOTO)]
    answered = roles.choose_expiry([roles.Dated(d("2027-01-10"), "expiry", 0)], "2026-08")
    assert roles.strips(answered, dates, words, PHOTO) == []
    assert roles.strips(roles.choose_expiry([], "2026-08"), dates, words, PHOTO) == []


def test_a_sideways_strip_is_cut_in_the_vetoed_dates_frame():
    q = 1
    words = shown([MFG_WORD, kw("due", 100, 160, 200, 180)], q, PHOTO)
    (mfg,) = shown([MFG_DATE], q, PHOTO)
    turned_size = PHOTO[::-1]
    vetoed = roles.choose_expiry([roles.Dated(d("2025-01-10"), "mfg", 0)], "2026-08")
    assert roles.strips(vetoed, [(mfg, back(q))], words, turned_size) == [
        roles.life_strip(words[1].xyxy, turned_size, back(q))]


def test_a_shelf_life_counts_from_the_earliest_manufacture_date_not_the_vetoed_one():
    """MFD and IMPORT dates both beside prod words: the import date is the
    latest and vetoed, but '24 months from date of manufacture' counts
    from the manufacture date, the earliest of them."""
    dates = found(("2025-01-10", "mfg"), ("2025-02-19", "mfg"))
    choice = roles.choose_expiry(dates, "2026-08")
    assert str(choice.date.date) == "2025-02-19"
    assert str(roles.manufactured(dates, choice, "2026-08")) == "2025-01-10"


def test_with_no_manufacture_word_the_vetoed_lone_date_is_the_mfg_date():
    dates = found(("2026-07-30", None))
    choice = roles.choose_expiry(dates, "2026-08")
    assert choice.why == "past" and str(roles.manufactured(dates, choice, "2026-08")) == "2026-07-30"
    assert roles.manufactured(dates, roles.choose_expiry(dates, None), None) is None     # answered: nothing vetoed


def test_a_manufacture_date_outside_the_window_doesnt_count():
    dates = found(("2022-01-10", "mfg"), ("2025-02-19", "mfg"))
    choice = roles.choose_expiry(dates, "2026-08")
    assert str(roles.manufactured(dates, choice, "2026-08")) == "2025-02-19"


@pytest.mark.parametrize("mfg, text, want", [
    ("2025-01-10", "BEST BEFORE 24 MONTHS FROM DATE OF MANUFACTURE", "2027-01-10"),
    ("2024-12", "Best before: 18 months from Mfg. date.", "2026-06"),
    ("2026-07-30", "Best Before 1 Year from Mfg. Dt.", "2027-07-30"),
    ("2026-07-30", "24 MONTHS FROM DA", None),            # cut short: no phrase
    ("2026-07-30", "", None)])
def test_derive_adds_the_shelf_life_to_the_mfg_date(mfg, text, want):
    got = roles.derive(d(mfg), text, "2026-08")
    assert (str(got) if got else None) == want


def test_a_derived_expiry_outside_the_window_is_none():
    assert roles.derive(d("2016-01"), "24 months from Mfg.", "2026-08") is None
    assert str(roles.derive(d("2016-01"), "24 months from Mfg.", None)) == "2018-01"
