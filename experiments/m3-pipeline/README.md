# M3 / S8: roles, the expiry and the shelf-life strip

S12 adds the pipeline's operating points (R4 to R6) here. This part is
S8's: the rules on the store's **training** photos (v1-train, v3-train)
only. v1-val and v3-val are counted, never looked into; store set v2 is
never touched.

## Question

With perfect boxes and perfect reads, do decision 11's rules (roles veto,
the latest date decides) pick the expiry on the store's training photos,
once sideways dates are judged in their own upright frame? What numbers
should `beside()` use? How far does decision 12's shelf-life strip reach?

## Method

- `measure_roles.py` prints every table below from the numbered store
  export (`$STORE_TRAIN_DIR`: upright copies, label files, manifest, S4's
  `text.json`), read through `piles.store_layouts`. Counts only: no photo
  name or number. Run: `python experiments/m3-pipeline/measure_roles.py`.
- **The role measure** (`roles.beside`, `roles.role_of`): each expiry and
  mfg box takes the role of the nearest `due` or `prod` box on its line
  and to its left (vertical overlap at least half the smaller height, the
  gap at most 4 date-heights, a glued word overlapping by at most 0.3 of
  one), else just above it (horizontal overlap at least half the smaller
  width, the gap at most 2 heights, the same overlap allowed). First as the
  plan measured it on 2026-11-11 (wide boxes, unturned), then every box
  turned upright by S4's turn, then with a keyword inside the read first.
- **The rules' upper bound**: `roles.choose_expiry` on every training photo
  with its true date boxes, S4's text as each read and S4's turn, the
  photo's EXIF month for the window (decision 13; off without one); then
  decision 12's strip.
- **The strip's reads are estimated**: a perfect reader of a strip is taken
  to read the characters of S4's shelf-life box whose share of the
  phrase's length falls inside it, the characters spread evenly along one
  line; nothing if the strip holds under half the phrase's height.
- **Drawings** (`draw_roles.py`): every training date box that is tall,
  holds a keyword in its read, overlaps a keyword box, ties two keywords,
  or takes no role or the wrong one, drawn turned upright with its search
  zones and the keyword it took: 85 panels on 15 sheets, written only to
  `data/store/runs/m3-s8-roles/` (700, files 600, gitignored), looked at
  before the numbers were set.

## Results

### 1. What the photos hold (validation counted only)

| part | photos | date boxes | expiry | mfg | other | added by M2b's review | dropped (slips) | frozen labels: expiry / mfg / other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1-train | 70 | 148 | 56 | 64 | 28 | 3 | mfg 1 | 56 / 65 / 25 |
| v3-train | 10 | 21 | 8 | 10 | 3 | 0 | 0 | 8 / 10 / 3 |
| all-train | 80 | 169 | 64 | 74 | 31 | 3 | mfg 1 | 64 / 75 / 28 |
| v1-val | 29 | 54 | 25 | 26 | 3 | 1 | 0 | 25 / 26 / 2 |
| v3-val | 5 | 9 | 4 | 5 | 0 | 0 | 0 | 4 / 5 / 0 |
| all-val | 34 | 63 | 29 | 31 | 3 | 1 | 0 | 29 / 31 / 2 |

Keyword boxes on the training photos: due 92, prod 137, code 82

| a training photo shows | photos |
|---|---:|
| the expiry and the mfg date | 62 |
| an mfg date, no expiry: derived | 8 |
| an mfg date, no expiry: other-face | 4 |
| no date | 4 |
| the expiry only | 2 |

The last column rebuilds the plan's table from the export (the export
drops one slip of the pen, an mfg box 1.1 by 3.8 px, and holds the dates
M2b's keyword review added).

### 2. The role measure (training photos)

The plan's first measure: wide boxes only, unturned (`beside(box, keywords, 0)`), a tie between two keywords at the same gap going to the due word, as the plan's scratch script broke it.

| true label | right | wrong | none | the plan's | ties in the label file's order |
|---|---:|---:|---:|---:|---:|
| expiry (50 wide boxes) | 39 | 3 | 8 | 39 / 3 / 8 | 39 / 3 / 8 |
| mfg (58 wide boxes) | 40 | 8 | 10 | 40 / 8 / 10 | 41 / 7 / 10 |

Reproduces the plan's numbers: **yes**. Boxes whose nearest keyword ties with another (turned): 3. Tall boxes left out: expiry 14, mfg 16 (30).

Every expiry and mfg box, turned upright by S4's turn (`beside(box, keywords, turn)`); upside-down wide boxes among them: expiry 1, mfg 1.

| true label | right | wrong | none |
|---|---:|---:|---:|
| expiry, wide (50) | 40 | 3 | 7 |
| expiry, tall (14) | 11 | 2 | 1 |
| **expiry, all (64)** | **51** | **5** | **8** |
| mfg, wide (58) | 42 | 7 | 9 |
| mfg, tall (16) | 13 | 0 | 3 |
| **mfg, all (74)** | **55** | **7** | **12** |

With a keyword inside the read first (`role_of(text, box, keywords, turn)`, S4's text as the read):

| true label | right | wrong | none |
|---|---:|---:|---:|
| expiry (64) | 54 | 2 | 8 |
| mfg (74) | 58 | 7 | 9 |

Other dates' roles (turned, with the read): None 4, mfg 27

### 2b. What if a glued word could overlap its date more (a what-if, not a setting)

| GLUE (date-heights) | expiry: right / wrong / none | mfg: right / wrong / none |
|---|---:|---:|
| 0.3 (the plan's) | 54 / 2 / 8 | 58 / 7 / 9 |
| 0.4 | 53 / 3 / 8 | 58 / 7 / 9 |
| 0.5 | 53 / 3 / 8 | 59 / 7 / 8 |
| 0.6 | 54 / 2 / 8 | 59 / 7 / 8 |

### 3. The rules' upper bound: true boxes, true reads (training photos)

Each photo's true date boxes, S4's text as the read, S4's turn; `choose_expiry` with the photo's month (the window off where it has none); then the strip, read as estimated (section 5).

| the photo shows | photos | no EXIF month | the rules alone: right / wrong / none | with the strip: right / wrong / none | why (with the strip) |
|---|---:|---:|---:|---:|---:|
| expiry printed | 64 | 25 | 62 / 0 / 2 | 62 / 0 / 2 | latest 62, mfg 2 |
| derived (mfg and a shelf life) | 8 | 3 | 0 / 0 / 8 | 7 / 0 / 1 | derived 7, mfg 1 |
| other-face, a date shown | 4 | 1 | 0 claimed | 0 claimed | mfg 4 |
| no date shown | 4 | 3 | 0 claimed | 0 claimed | no date 4 |

Dates the window saw: dropped: mfg 5, dropped: other_date 2, kept 98, on photos with no month (the window off) 64.

### 4. The other dates on the training photos with no expiry

| other date | against the mfg date | its role | the photo, with the strip | dates |
|---|---:|---:|---:|---:|
| added by M2b's review | after the mfg date | role mfg | photo answered derived (right) | 1 |
| added by M2b's review | the mfg date's own value | role mfg | photo answered mfg | 1 |
| the plan's (frozen labels) | after the mfg date | role mfg | photo answered derived (right) | 2 |
| the plan's (frozen labels) | after the mfg date | role mfg | photo answered mfg (none) | 1 |
| the plan's (frozen labels) | the mfg date's own value | role mfg | photo answered mfg | 1 |

### 5. The shelf-life strip on the training photos that print a shelf life

The strip: from the free due word's right edge, 24 of its heights long, 1.4 high. Distances in that word's heights, past its right edge (the nearest free due word's): where the phrase box ends, where the part the parser needs ends (estimated from the characters' share of the phrase), and the phrase box's height.

| the photo's expiry | free due words | the rules said | phrase ends | parser's part ends | phrase height | the strip holds (estimate) | with the strip |
|---|---:|---:|---:|---:|---:|---:|---:|
| derived | 1 | mfg | 10.0 | 10.0 | 2.26 | cut short | none |
| derived | 1 | mfg | 10.9 | 8.0 | 0.76 | the phrase's shelf life | right |
| derived | 1 | mfg | 13.4 | 9.7 | 0.88 | the phrase's shelf life | right |
| derived | 1 | mfg | 14.8 | 14.8 | 0.77 | the phrase's shelf life | right |
| derived | 1 | mfg | 17.5 | 17.5 | 1.15 | the phrase's shelf life | right |
| derived | 1 | mfg | 23.3 | 23.3 | 1.78 | the phrase's shelf life | right |
| derived | 1 | past | 5.7 | 4.5 | 1.23 | the phrase's shelf life | right |
| derived | 1 | past | 6.3 | 4.9 | 1.39 | the phrase's shelf life | right |
| none | 1 | no date | 5.7 | 4.3 | 0.97 | no strip read | - |

### 6. The strip at other lengths (a what-if on the derived training photos)

| strip length (due-word heights) | right | wrong | none |
|---|---:|---:|---:|
| 12 (decision 12 as planned) | 4 | 0 | 4 |
| 16 | 6 | 0 | 2 |
| 20 | 7 | 0 | 1 |
| 24 (set: the owner's, after S8) | 7 | 0 | 1 |

## What it shows

- **The plan's measure is reproducible.** `beside()` with the plan's numbers
  gives its 39 / 3 / 8 and 40 / 8 / 10 exactly, once "just above" is read
  as the line test is (overlap at least half the smaller width, 0.3 of a
  height of overlap allowed) and a tie goes to the due word. With any
  horizontal overlap it gives 42 / 6 / 10. The 3 exact ties are
  hand-drawn label columns sharing one right edge, the dates half a line
  off them; in the label file's order one goes the other way (41 / 7 / 10).
- **Turned by S4's turn, the tall boxes take their own words**: tall
  expiries 11 / 2 / 1, tall mfg dates 13 / 0 / 3. With a word inside the
  read first, expiries 54 / 2 / 8: the hand-stamped pack's `EXP.` beats the
  `MFG:` box just above it. The 8 expiries with no role have no keyword
  within reach, none printed or a header out of range (they are still the
  latest date).
- **The 2 expiries that take a `prod` role** are layouts no number fixes:
  a glued `EXP.` boxed with its full stop running 0.43 of a height into its
  date, which then takes the `IMPORT.` box above it; and a slanted date
  whose box spans two lines of left-aligned labels of different lengths,
  `Date of Mfg` the nearer by length alone. Every larger GLUE breaks
  another expiry, an overlapping `MFG` box from a tightly stacked line
  above then counting as on its line (2b): 0.4 rescues nothing, 0.5 the
  glued pack's mfg date, 0.6 its expiry too, the same expiry count with
  another box wrong. A tie-break by the larger overlap across the line
  changed no count either (a scratch check).
- **The rules' upper bound is high and never wrong**: 62 of 64 printed
  expiries right, the 2 nones those two vetoes, **0 wrong**; no date
  claimed on the 8 photos that show no expiry; the 8 derived photos all
  none by the rules alone, as decision 11 means them to be.
- **The window never dropped an expiry**: it dropped 5 mfg dates and 2
  other dates more than 24 months before their photo. It was off for 64
  dates, the photos without an EXIF month (25 of the 64 printed photos).
- **The plan's 4 "other" dates** (and the 2 M2b's review added): 4 of the
  6 come after the photo's mfg date, an import date on one design and so
  the latest date on its photo, 2 equal the mfg value; all 6 take the `mfg`
  role from a `prod` word beside them, so the veto holds and no photo
  claims one. Without that role, the 4 photos with an import date would
  answer it.
- **The strip as decision 12 first set it, 12 heights, held 4 of the 8
  derived phrases** (estimated). The other 4 are one design, whose `BEST
  BEFORE 24 MONTHS FROM DATE OF MANUFACTURE` runs 14.8 to 23.3 of its due
  word's heights (3) or rises on a tilt across 2.26 heights (1). Longer
  strips hold 6 (16 heights) or 7 (20, 24), none wrong (6). **At 24, the
  owner's choice, the tables above hold 7 / 0 / 1**: only the tilted phrase
  is missed, and no printed expiry or photo without one changes.
- **What a shelf life counts from matters**: on that design the vetoed,
  latest date is the import date. Counted from it, a longer strip gave 3
  wrong reads (16 heights: 2). The strip now counts from the earliest date
  read as a manufacture date (`roles.manufactured`), which makes the
  tables above.

## Decision

- **`beside()` keeps the plan's numbers**: line overlap 0.5, line gap 4,
  above overlap 0.5, above gap 2, GLUE 0.3 (`roles.py`). The drawings
  show no number that helps without breaking another box.
- **The strip is 24 × 1.4** (`roles.STRIP_LENGTH`): lengthened from
  decision 12's 12 heights by the owner on 2026-12-01, after these tables
  (the plan's decision 12 and S8 record). 24 rather than 20 leaves room for
  a longer phrase on packs not seen here; it costs a strip about 17 times
  as wide as high, which the CRNN squeezes past 10:1 and PP-OCRv6 doesn't.
  Whether the strip stays at all is R5's, on store-val, in S12.

## Not checked

The rules on real reads and detector boxes (S12: the pipeline on
store-val and real-val); the strip on real reads (each read here is an
estimate from S4's phrase boxes, characters taken as evenly spread on one
line); any validation photo; store set v2.
