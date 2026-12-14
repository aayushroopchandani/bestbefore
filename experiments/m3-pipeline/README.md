# M3 / S8 and S12: roles, the strip, and the pipeline end to end

Two parts. [S12](#s12-the-pipeline-end-to-end-on-validation), at the end,
puts the pipeline through the validation photos and sets its operating
points (R4 to R6). The first part is S8's: the rules on the store's **training** photos (v1-train, v3-train)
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

---

## S12: the pipeline end to end on validation

### Question

With the detector's boxes and real reads, how many validation photos does
the pipeline read right, and where is each of the rest lost? At which
settings: each reader's confidence threshold (R4), whether the shelf-life
strip stays (R5), and the detector's threshold (R6), with no more wrong
reads than baseline B. And does one VLM read more through the pipeline
(its crop arm on the detector's boxes) or on its own (its photo arm on the
whole photo)?

### Method

- **One CPU job**, `slurm/m3_cpu.sbatch e2e all` (job 74901, 16 CPUs of
  `cn1`, commit `2cd9a6e`), sized by a 5-photo smoke (job 74900). For each
  detector and set it runs `scripts/score_pipeline.py`: real-val (165
  photos) and store-val (39: v1-val's 34, v3-val's 5). **Both detectors**,
  the owner's choice: M2's stand-in (`gen-rot-1280` seed 0), as the plan
  wrote S12, and M2b's chosen `n1280-ft-s0`, whose R6 S13 uses. The
  detector runs once a photo at confidence 0.001. Every reader then reads
  the same boxes: the 13 CTC runs through ONNX Runtime (CRNN `exp`,
  `exp+gen` and `all`, PP-OCRv6 fine-tuned, 3 seeds each, and PP-OCRv6 off
  the shelf), and the VLM's crop arm, untrained and fine-tuned (Q8_0, 4
  llama-servers of 4 threads). The detector thresholds run from 0.01 to
  0.5, plus M2b's own 0.1641 with its detector, each with the strip and
  without it.
- **The sweep went on to 0.9 with M2b's detector**, at the owner's word,
  after R6 first landed on 0.5, the top of the plan's sweep. First R3's
  reader's three seeds (job 74906), then every reader again (job 74907,
  `m3_cpu.sbatch e2e all` with `THRESHOLDS` and `DETECTORS` set), then
  the understanding table at the new R6 (job 74908). Both jobs read down
  to the same floor (0.01), so they read the same boxes.
- **R4 comes from the crop suites, not the pipeline** (`m3.r4`). Its
  inputs are the hand-drawn boxes of real-val and store-val that S10 and
  S11 scored, each read's confidence in its record. So R4 is set on known
  text, as the rule was written, and one threshold per reader serves both
  detectors. The photo arm's constrained answers get theirs from their own
  records (`score_vlm.py confidences` adds the untrained arm's).
- **R5 and R6 in one order** (`m3.operating_points`; the plan left it
  open, since each needs the other's answer). R6 without the strip gives a
  base threshold. R5 judges the strip at that threshold on store-val. R6
  then runs again on the version R5 keeps. R3's reader decides,
  PP-OCRv6 fine-tuned seed 0 (the owner's choice); seeds 1 and 2 are shown
  beside it and decide nothing.
- **A photo's outcome**: its printed or derived expiry is right, wrong or
  none. On a photo with no expiry in frame (`other-face` among them), a
  claimed date counts as wrong. **B's cap** (`b_store_val.py`): M0's reads
  on v1-val plus S12's on v3-val's 5 photos (laptop, Scanify's venv).
  Wrong reads and claims add up to 2.
- **Understanding** (`understanding.py`, run on the cluster, since it
  reads the per-photo rows): photo by photo, the pipeline with the VLM's
  crop arm, at R6's threshold and R5's choice of strip, against the photo
  arm constrained at its R4. It is run once for the untrained VLM and once
  for the fine-tuned one.
- `summarise.py` rebuilds every table below from the records and checks
  R4 to R6 against `m3-decisions.json`. Counts only: per-photo rows stay
  owner-only on the cluster.

### Results

<!-- results:start -->
### R4

**R4**, each reader configuration's confidence threshold: the lowest at which, on real-val and on store-val each, wrong reads kept are at most max(1, 2% of the set's dates). A CTC run and the VLM's crop arm on the sets' crop suites (every date box drawn by hand, its text known), the photo arm on its constrained answers (a date claimed where none is in view counted wrong). No detector takes part, so one threshold serves both.

| Configuration | R4 | real-val dates | no threshold | at R4 | store-val dates | no threshold | at R4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `crnn-exp-s0` | 0.5743 | 183 | 181 / 2 / 0 | 181 / 2 / 0 | 60 | 54 / 3 / 3 | 54 / 1 / 5 |
| `crnn-exp-s1` | 0.674 | 183 | 178 / 3 / 2 | 177 / 3 / 3 | 60 | 56 / 3 / 1 | 55 / 1 / 4 |
| `crnn-exp-s2` | 0 | 183 | 178 / 3 / 2 | 178 / 3 / 2 | 60 | 58 / 1 / 1 | 58 / 1 / 1 |
| `crnn-exp+gen-s0` | 0 | 183 | 179 / 2 / 2 | 179 / 2 / 2 | 60 | 58 / 0 / 2 | 58 / 0 / 2 |
| `crnn-exp+gen-s1` | 0 | 183 | 177 / 3 / 3 | 177 / 3 / 3 | 60 | 57 / 0 / 3 | 57 / 0 / 3 |
| `crnn-exp+gen-s2` | 0.574 | 183 | 177 / 5 / 1 | 177 / 3 / 3 | 60 | 58 / 0 / 2 | 57 / 0 / 3 |
| `crnn-all-s0` | 0.5917 | 183 | 177 / 4 / 2 | 176 / 3 / 4 | 60 | 59 / 0 / 1 | 58 / 0 / 2 |
| `crnn-all-s1` | 0.7412 | 183 | 177 / 5 / 1 | 177 / 3 / 3 | 60 | 60 / 0 / 0 | 59 / 0 / 1 |
| `crnn-all-s2` | 0 | 183 | 178 / 3 / 2 | 178 / 3 / 2 | 60 | 60 / 0 / 0 | 60 / 0 / 0 |
| `ppocrv6-ft-s0` | 0 | 183 | 179 / 3 / 1 | 179 / 3 / 1 | 60 | 60 / 0 / 0 | 60 / 0 / 0 |
| `ppocrv6-ft-s1` | 0 | 183 | 179 / 1 / 3 | 179 / 1 / 3 | 60 | 60 / 0 / 0 | 60 / 0 / 0 |
| `ppocrv6-ft-s2` | 0 | 183 | 179 / 3 / 1 | 179 / 3 / 1 | 60 | 60 / 0 / 0 | 60 / 0 / 0 |
| `ppocrv6-off` | 0.5114 | 183 | 175 / 5 / 3 | 172 / 3 / 8 | 60 | 58 / 0 / 2 | 57 / 0 / 3 |
| `vlm-crop-untrained` | 0.834 | 183 | 166 / 11 / 6 | 157 / 3 / 23 | 60 | 58 / 1 / 1 | 58 / 0 / 2 |
| `vlm-crop-ft` | 0.6537 | 183 | 170 / 13 / 0 | 167 / 3 / 13 | 60 | 59 / 1 / 0 | 58 / 1 / 1 |
| `vlm-photo-untrained` | 0.9667 | 158 | 140 / 18 / 0 | 103 / 3 / 52 | 32 | 13 / 19 / 0 | 5 / 1 / 26 |
| `vlm-photo-ft` | 0.621 | 158 | 151 / 6 / 1 | 151 / 3 / 4 | 30 | 27 / 3 / 0 | 26 / 0 / 4 |

**B on store-val** (R6's cap): v1-val 20 / 2 / 3 of 25 scored, 0 of 4 without an expiry claimed (M0, `20261021-212627-baseline-b-store`); v3-val 4 / 0 / 1 of 5, 0 of 0 claimed (S12, `20261214-182449-baseline-b-v3-val`): **2 wrong reads**.

### M2's stand-in, `gen-rot-1280` seed 0

R6's sweep for R3's reader, seed 0:

`ppocrv6-ft-s0` at its R4 (0), right / wrong / none by photo (a date claimed where no expiry is in frame counted wrong); caps: store-val wrong at most B's 2, real-val at most 3.2 (2% of 158 photos).

| Threshold | store-val, no strip | real-val, no strip | within caps | store-val, strip | real-val, strip | within caps |  |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 18 / 3 / 9 | 148 / 5 / 5 | no | 18 / 3 / 9 | 148 / 5 / 5 | no |  |
| 0.02 | 17 / 4 / 9 | 152 / 3 / 3 | no | 17 / 4 / 9 | 152 / 3 / 3 | no |  |
| 0.05 | 17 / 3 / 10 | 153 / 2 / 3 | no | 17 / 3 / 10 | 153 / 2 / 3 | no |  |
| 0.1 | 13 / 4 / 13 | 153 / 2 / 3 | no | 13 / 4 / 13 | 153 / 2 / 3 | no |  |
| 0.15 | 13 / 4 / 13 | 153 / 2 / 3 | no | 13 / 4 / 13 | 153 / 2 / 3 | no |  |
| 0.2 | 12 / 4 / 14 | 153 / 2 / 3 | no | 12 / 4 / 14 | 153 / 2 / 3 | no |  |
| 0.25 | 11 / 4 / 15 | 153 / 2 / 3 | no | 11 / 4 / 15 | 153 / 2 / 3 | no |  |
| 0.3 | 11 / 4 / 15 | 153 / 2 / 3 | no | 11 / 4 / 15 | 153 / 2 / 3 | no |  |
| 0.4 | 11 / 4 / 15 | 153 / 2 / 3 | no | 11 / 4 / 15 | 153 / 2 / 3 | no |  |
| 0.5 | 11 / 4 / 15 | 153 / 2 / 3 | no | 11 / 4 / 15 | 153 / 2 / 3 | no |  |

**No threshold keeps within both caps without the strip: R5 and R6 undecided.**

Seed 1, deciding nothing: R6 would be none (base none, strip dropped).

Seed 2, deciding nothing: R6 would be none (base none, strip dropped).

### M2b's `n1280-ft-s0`

R6's sweep for R3's reader, seed 0:

`ppocrv6-ft-s0` at its R4 (0), right / wrong / none by photo (a date claimed where no expiry is in frame counted wrong); caps: store-val wrong at most B's 2, real-val at most 3.2 (2% of 158 photos).

| Threshold | store-val, no strip | real-val, no strip | within caps | store-val, strip | real-val, strip | within caps |  |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 20 / 1 / 9 | 150 / 3 / 5 | yes | 20 / 1 / 9 | 150 / 3 / 5 | yes |  |
| 0.02 | 21 / 1 / 8 | 151 / 2 / 5 | yes | 21 / 1 / 8 | 151 / 2 / 5 | yes |  |
| 0.05 | 23 / 1 / 6 | 152 / 1 / 5 | yes | 23 / 1 / 6 | 152 / 1 / 5 | yes |  |
| 0.1 | 24 / 1 / 5 | 152 / 1 / 5 | yes | 24 / 1 / 5 | 152 / 1 / 5 | yes |  |
| 0.15 | 24 / 1 / 5 | 152 / 1 / 5 | yes | 24 / 1 / 5 | 152 / 1 / 5 | yes |  |
| 0.1641 | 24 / 1 / 5 | 152 / 1 / 5 | yes | 24 / 1 / 5 | 152 / 1 / 5 | yes |  |
| 0.2 | 24 / 1 / 5 | 153 / 1 / 4 | yes | 24 / 1 / 5 | 153 / 1 / 4 | yes |  |
| 0.25 | 23 / 1 / 6 | 154 / 1 / 3 | yes | 23 / 1 / 6 | 154 / 1 / 3 | yes |  |
| 0.3 | 23 / 0 / 7 | 154 / 2 / 2 | yes | 23 / 0 / 7 | 154 / 2 / 2 | yes |  |
| 0.4 | 24 / 0 / 6 | 154 / 2 / 2 | yes | 24 / 0 / 6 | 154 / 2 / 2 | yes | base, **R6** |
| 0.5 | 24 / 1 / 5 | 153 / 3 / 2 | yes | 24 / 1 / 5 | 153 / 3 / 2 | yes |  |
| 0.6 | 24 / 0 / 6 | 153 / 3 / 2 | yes | 24 / 0 / 6 | 153 / 3 / 2 | yes |  |
| 0.7 | 24 / 1 / 5 | 153 / 3 / 2 | yes | 24 / 1 / 5 | 153 / 3 / 2 | yes |  |
| 0.8 | 22 / 2 / 6 | 153 / 3 / 2 | yes | 22 / 2 / 6 | 153 / 3 / 2 | yes |  |
| 0.9 | 3 / 3 / 24 | 143 / 2 / 13 | no | 3 / 3 / 24 | 143 / 2 / 13 | no |  |

**R6 without the strip: 0.4. R5 at it** on store-val: without the strip 24 / 0 / 6, with it 24 / 0 / 6: +0 right, +0 wrong, so the strip **goes**. **R6: 0.4** (the base).

Seed 1, deciding nothing: R6 would be 0.4 (base 0.4, strip dropped).

Seed 2, deciding nothing: R6 would be 0.1641 (base 0.1641, strip dropped).

Every reader at R6's threshold (0.4), strip off, each at its R4, right / wrong / none:

| Reader | R4 | real-val printed | derived | no expiry: claimed | store-val printed | derived | no expiry: claimed | read s a photo (store-val) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `crnn-exp-s0` | 0.5743 | 152 / 3 / 2 | 0 / 0 / 0 | 1 of 1 | 21 / 1 / 7 | 0 / 0 / 1 | 0 of 4 | 0.23 |
| `crnn-exp-s1` | 0.674 | 149 / 4 / 4 | 0 / 0 / 0 | 1 of 1 | 21 / 1 / 7 | 0 / 0 / 1 | 0 of 4 | 0.34 |
| `crnn-exp-s2` | 0 | 148 / 6 / 3 | 0 / 0 / 0 | 1 of 1 | 22 / 1 / 6 | 0 / 0 / 1 | 0 of 4 | 0.43 |
| `crnn-exp+gen-s0` | 0 | 149 / 5 / 3 | 0 / 0 / 0 | 1 of 1 | 23 / 1 / 5 | 0 / 0 / 1 | 0 of 4 | 0.45 |
| `crnn-exp+gen-s1` | 0 | 147 / 6 / 4 | 0 / 0 / 0 | 1 of 1 | 24 / 1 / 4 | 0 / 0 / 1 | 0 of 4 | 0.51 |
| `crnn-exp+gen-s2` | 0.574 | 151 / 2 / 4 | 0 / 0 / 0 | 1 of 1 | 20 / 3 / 6 | 0 / 0 / 1 | 0 of 4 | 0.49 |
| `crnn-all-s0` | 0.5917 | 148 / 3 / 6 | 0 / 0 / 0 | 1 of 1 | 23 / 2 / 4 | 0 / 0 / 1 | 0 of 4 | 0.51 |
| `crnn-all-s1` | 0.7412 | 149 / 3 / 5 | 0 / 0 / 0 | 1 of 1 | 22 / 1 / 6 | 0 / 0 / 1 | 0 of 4 | 0.47 |
| `crnn-all-s2` | 0 | 150 / 4 / 3 | 0 / 0 / 0 | 1 of 1 | 23 / 1 / 5 | 0 / 0 / 1 | 0 of 4 | 0.58 |
| `ppocrv6-ft-s0` | 0 | 154 / 1 / 2 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 0.67 |
| `ppocrv6-ft-s1` | 0 | 154 / 1 / 2 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 0.63 |
| `ppocrv6-ft-s2` | 0 | 152 / 3 / 2 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 0.64 |
| `ppocrv6-off` | 0.5114 | 144 / 4 / 9 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 0.51 |
| `vlm-crop-untrained` | 0.834 | 137 / 3 / 17 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 7.90 |
| `vlm-crop-ft` | 0.6537 | 142 / 5 / 10 | 0 / 0 / 0 | 1 of 1 | 24 / 0 / 5 | 0 / 0 / 1 | 0 of 4 | 7.26 |

Where printed expiries were lost (the first stage that failed each):

| Reader | Set | detector | reader | role | right |
|---|---|---:|---:|---:|---:|
| `crnn-exp-s0` | real-val | 0 | 4 | 1 | 152 |
| `crnn-exp-s0` | store-val | 3 | 4 | 1 | 21 |
| `crnn-exp-s1` | real-val | 0 | 7 | 1 | 149 |
| `crnn-exp-s1` | store-val | 3 | 4 | 1 | 21 |
| `crnn-exp-s2` | real-val | 0 | 8 | 1 | 148 |
| `crnn-exp-s2` | store-val | 3 | 2 | 2 | 22 |
| `crnn-exp+gen-s0` | real-val | 0 | 7 | 1 | 149 |
| `crnn-exp+gen-s0` | store-val | 3 | 1 | 2 | 23 |
| `crnn-exp+gen-s1` | real-val | 0 | 9 | 1 | 147 |
| `crnn-exp+gen-s1` | store-val | 3 | 0 | 2 | 24 |
| `crnn-exp+gen-s2` | real-val | 0 | 5 | 1 | 151 |
| `crnn-exp+gen-s2` | store-val | 3 | 6 | 0 | 20 |
| `crnn-all-s0` | real-val | 0 | 8 | 1 | 148 |
| `crnn-all-s0` | store-val | 3 | 2 | 1 | 23 |
| `crnn-all-s1` | real-val | 0 | 7 | 1 | 149 |
| `crnn-all-s1` | store-val | 3 | 3 | 1 | 22 |
| `crnn-all-s2` | real-val | 0 | 6 | 1 | 150 |
| `crnn-all-s2` | store-val | 3 | 1 | 2 | 23 |
| `ppocrv6-ft-s0` | real-val | 0 | 2 | 1 | 154 |
| `ppocrv6-ft-s0` | store-val | 3 | 0 | 2 | 24 |
| `ppocrv6-ft-s1` | real-val | 0 | 2 | 1 | 154 |
| `ppocrv6-ft-s1` | store-val | 3 | 0 | 2 | 24 |
| `ppocrv6-ft-s2` | real-val | 0 | 4 | 1 | 152 |
| `ppocrv6-ft-s2` | store-val | 3 | 0 | 2 | 24 |
| `ppocrv6-off` | real-val | 0 | 12 | 1 | 144 |
| `ppocrv6-off` | store-val | 3 | 0 | 2 | 24 |
| `vlm-crop-untrained` | real-val | 0 | 19 | 1 | 137 |
| `vlm-crop-untrained` | store-val | 3 | 1 | 1 | 24 |
| `vlm-crop-ft` | real-val | 0 | 14 | 1 | 142 |
| `vlm-crop-ft` | store-val | 3 | 1 | 1 | 24 |

store-val's printed expiries by tag, right / wrong / none:

| Reader | clean | dot-matrix | sideways | small-print |
|---|---:|---:|---:|---:|
| `crnn-exp-s0` | 10 / 0 / 3 | 3 / 0 / 0 | 4 / 0 / 2 | 4 / 1 / 2 |
| `crnn-exp-s1` | 10 / 0 / 3 | 3 / 0 / 0 | 4 / 0 / 2 | 4 / 1 / 2 |
| `crnn-exp-s2` | 10 / 1 / 2 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |
| `crnn-exp+gen-s0` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 4 / 1 / 2 |
| `crnn-exp+gen-s1` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 1 / 1 | 5 / 0 / 2 |
| `crnn-exp+gen-s2` | 11 / 0 / 2 | 3 / 0 / 0 | 2 / 2 / 2 | 4 / 1 / 2 |
| `crnn-all-s0` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 1 / 1 | 4 / 1 / 2 |
| `crnn-all-s1` | 12 / 0 / 1 | 3 / 0 / 0 | 3 / 1 / 2 | 4 / 0 / 3 |
| `crnn-all-s2` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 4 / 1 / 2 |
| `ppocrv6-ft-s0` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |
| `ppocrv6-ft-s1` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |
| `ppocrv6-ft-s2` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |
| `ppocrv6-off` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |
| `vlm-crop-untrained` | 12 / 0 / 1 | 2 / 0 / 1 | 5 / 0 / 1 | 5 / 0 / 2 |
| `vlm-crop-ft` | 12 / 0 / 1 | 3 / 0 / 0 | 4 / 0 / 2 | 5 / 0 / 2 |

Reading against understanding (decision 23, table 2) with M2b's `n1280-ft-s0` at 0.4, strip off: the pipeline with the VLM's crop arm against its photo arm (constrained), each at its R4, photo by photo; the pipeline right, the photo arm right. For a claim, whether a date was claimed.

| Model | Set | Expiries | Photos | both | only the pipeline | only the photo arm | neither |
|---|---|---|---:|---:|---:|---:|---:|
| untrained | real-val | printed | 157 | 93 | 44 | 10 | 10 |
| untrained | real-val | no expiry in frame: claimed | 1 | 1 | 0 | 0 | 0 |
| untrained | store-val | printed | 29 | 5 | 19 | 0 | 5 |
| untrained | store-val | printed, clean | 13 | 2 | 10 | 0 | 1 |
| untrained | store-val | printed, dot-matrix | 3 | 1 | 1 | 0 | 1 |
| untrained | store-val | printed, sideways | 6 | 0 | 5 | 0 | 1 |
| untrained | store-val | printed, small-print | 7 | 2 | 3 | 0 | 2 |
| untrained | store-val | derived | 1 | 0 | 0 | 0 | 1 |
| untrained | store-val | no expiry in frame: claimed | 4 | 0 | 0 | 0 | 4 |
| fine-tuned | real-val | printed | 157 | 138 | 4 | 13 | 2 |
| fine-tuned | real-val | no expiry in frame: claimed | 1 | 1 | 0 | 0 | 0 |
| fine-tuned | store-val | printed | 29 | 21 | 3 | 4 | 1 |
| fine-tuned | store-val | printed, clean | 13 | 11 | 1 | 1 | 0 |
| fine-tuned | store-val | printed, dot-matrix | 3 | 2 | 1 | 0 | 0 |
| fine-tuned | store-val | printed, sideways | 6 | 3 | 1 | 1 | 1 |
| fine-tuned | store-val | printed, small-print | 7 | 5 | 0 | 2 | 0 |
| fine-tuned | store-val | derived | 1 | 0 | 0 | 1 | 0 |
| fine-tuned | store-val | no expiry in frame: claimed | 4 | 0 | 0 | 0 | 4 |

Each disagreement on printed expiries: where the pipeline lost it, and the photo arm's answer:

| Model | Set | Which | Pipeline lost at | Photo arm |
|---|---|---|---|---|
| untrained | real-val | only pipeline | right 44 | none 42, wrong 2 |
| untrained | real-val | only photo | reader 10 | right 10 |
| untrained | real-val | neither | reader 9, role 1 | none 10 |
| untrained | store-val | only pipeline | right 19 | none 18, wrong 1 |
| untrained | store-val | neither | detector 3, reader 1, role 1 | none 5 |
| fine-tuned | real-val | only pipeline | right 4 | none 4 |
| fine-tuned | real-val | only photo | reader 13 | right 13 |
| fine-tuned | real-val | neither | reader 1, role 1 | wrong 2 |
| fine-tuned | store-val | only pipeline | right 3 | none 3 |
| fine-tuned | store-val | only photo | detector 3, role 1 | right 4 |
| fine-tuned | store-val | neither | reader 1 | none 1 |

### The photo arm

The VLM's photo arm on the same photos (no detector, no rules; its own records), its expiry right / wrong / none, with the dates it claimed where none is in frame; at R4 a claim counts wrong:

| Photo arm | real-val | claimed | store-val | claimed | R4 | real-val at R4 | store-val at R4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| untrained, free (S7) | 124 / 9 / 24 | 1 | 10 / 9 / 11 | 1 | — | — | — |
| untrained, constrained (S7b) | 140 / 17 / 0 | 1 | 13 / 17 / 0 | 2 | 0.9667 | 103 / 3 / 52 | 5 / 1 / 26 |
| fine-tuned, free (S11) | 151 / 5 / 1 | 1 | 27 / 3 / 0 | 0 | — | — | — |
| fine-tuned, constrained (S11) | 151 / 5 / 1 | 1 | 27 / 3 / 0 | 0 | 0.621 | 151 / 3 / 4 | 26 / 0 / 4 |
<!-- results:end -->

### What it shows

- **M2b's detector is what makes the pipeline work on store photos.**
  With M2's stand-in, store-val keeps 3 or 4 wrong reads at every
  threshold, over B's 2, so R5 and R6 have no answer. The stand-in doesn't
  find 9 to 18 of store-val's 29 printed expiries (0.01 to 0.5). M2b's
  `n1280-ft-s0` finds all 29 up to 0.1641, misses 3 at 0.4, 5 from 0.5 to
  0.7 and 26 at 0.9, with 0 or 1 wrong read up to 0.7.
- **At R6 (0.4), R3's reader reads store-val 24 / 0 / 6, B 24 / 2 / 4** on
  the same 34 photos (B: M0's reads of v1-val, S12's of v3-val). Real-val:
  154 / 2 / 2, its 2 wrong counting the one photo with no expiry, where
  every reader and both photo arms claim a date. This is validation, not a
  test: R6 and its tie rule were chosen on these counts, and store set v2
  judges (S13).
- **The threshold trades the detector's losses for the rules'.** With M2b,
  store-val's right reads are 24 from 0.1 to 0.2 and from 0.4 to 0.7 (23
  at 0.25 and 0.3), then 22 at 0.8. Up to 0.1641 every printed expiry is
  found, but some are lost to the roles: 9 at 0.01, 4 at 0.1641. Extra
  low-scoring boxes pull the rules to another date or a veto. Higher up,
  the roles lose fewer (none from 0.5) and the detector misses more (5
  from 0.5 to 0.7).
- **Above 0.4, raising the threshold turns a manufacture date into a
  wrong expiry.** Each of R3's reader's wrong reads above 0.4 is the same
  failure: the detector drops the expiry's box, and the rules take an
  earlier date as the expiry (`latest`), where at lower thresholds they
  had marked that date a manufacture date and answered none. On store-val
  it is **one pack design**, four of whose photos are in store-val: the
  sideways photo at 0.5, the small-print one from 0.7 and a clean one at
  0.8, each read as the same day two years before its expiry. On real-val
  it is one photo, from 0.5. So the evidence is one store design and one
  real-val photo. Which box took the manufacture date's role with it isn't
  recorded. Thresholds 0.4 and 0.6 escape it on store-val by luck of which
  boxes go (24 / 0 / 6 both); real-val's photo is wrong from 0.5.
- **R6 moved twice: 0.5, 0.7, then 0.4.** Swept to 0.5, R6 sat on the
  sweep's top edge. Swept on to 0.9, 0.4 to 0.7 tie at 24 right, and the
  tie rule as first written took the highest, 0.7 (24 / 1 / 5, real-val
  153 / 3 / 2). On seeing the failure above, the owner changed the tie
  rule (2026-12-14, before store set v2 was opened): a tie in right reads
  goes to fewer wrong reads on store-val, then on real-val, then to the
  higher threshold. 0.4 and 0.6 both read store-val 24 / 0 / 6; real-val
  breaks the tie (2 wrong at 0.4, 3 at 0.6). Every count at the first 11
  thresholds came out the same in both sweeps, for all 15 readers on both
  sets.
- **The strip adds nothing on validation.** With either detector, at every
  threshold, both sets count the same with the strip and without it.
  Real-val has no derived expiry, and store-val has one. With M2b from
  0.5 up, no read holds a date there, so the strip has no manufacture date
  to count from and isn't cut. Up to 0.4 the date is read, with no role
  and before the photo's month; one or two strips are read (one at 0.4)
  and none gives an expiry. With the stand-in no read holds a date at any threshold. R5
  drops the strip on that one photo.
- **The readers at R6 (M2b, 0.4):**
  - **PP-OCRv6 reads store-val alike** whatever the training: every seed
    fine-tuned and the off-the-shelf model all read 24 / 0 / 5 printed.
    The CRNN's nine runs read 20 to 24 right with 1 to 3 wrong.
  - **On real-val, PP-OCRv6 fine-tuned is the best:** seeds 0 and 1 read
    154 / 1 / 2 printed. The CRNN reads 147 to 152 right with 2 to 6
    wrong. PP-OCRv6 off the shelf reads 144 / 4 / 9: its R4 (0.5114) turns
    reads into none.
  - **The VLM's crop arm reads no better and costs far more.** Untrained
    it reads real-val 137 / 3 / 17 and store-val 24 / 0 / 5; fine-tuned
    142 / 5 / 10 and 24 / 0 / 5. It takes 7.3 to 7.9 s a store-val photo
    (4 llama-servers of 4 threads), the CTC readers 0.23 to 0.67 s (16
    threads, `cn1`).
- **Understanding (table 2), the fine-tuned VLM:**
  - **On store-val's printed expiries,** both the pipeline and the photo
    arm are right on 21, only the pipeline on 3, only the photo arm on 4,
    neither on 1. Of the photo arm's 4, the detector missed 3 at 0.4 and
    the roles lost 1; on the pipeline's 3 the photo arm answered none. At
    0.5 and 0.7 the counts were the same, the photo arm's 4 all detector
    misses.
  - **On real-val,** the photo arm is right where the crop arm misreads
    (13 photos), and the pipeline right on 4 the photo arm leaves none.
  - **On its own, the photo arm reads more of store-val right**, at its R4
    (0.621): 26 / 0 / 4, the derived expiry among the 26, against the
    pipeline's 24 / 0 / 6. It is the model that can't ship (decision 26).
  - **The untrained VLM barely competes.** At the untrained photo arm's
    R4, 0.9667, it answers little (store-val 5 right), so the pipeline is
    right on 19 photos it misses, and it is right on none the pipeline
    misses.

### Decision

- **R4 for every reader configuration** is as in the table above and in
  `m3-decisions.json`. R3's reader, `ppocrv6-ft-s0`, gets 0: every read
  is kept.
- **With M2's stand-in, R5 and R6 are undecided** (None): no threshold
  keeps store-val's wrong reads within B's 2.
- **With M2b's `n1280-ft-s0`, R6 is 0.4 and the strip goes (R5).** S13
  runs this: M2b's detector at 0.4, no strip, PP-OCRv6 fine-tuned seed 0
  with every read kept. Seeds 1 and 2, deciding nothing, would give 0.4
  and 0.1641. (R6 was 0.5 until the sweep went on to 0.9, then 0.7 until
  the owner's tie rule: fewer wrong reads first.)

### Not checked

- Thresholds between 0.3 and 0.5 (the sweep's step there is 0.1).
- Which box takes a manufacture date's role with it at higher thresholds:
  a keyword box or another date's.
- Which low-scoring boxes pull the rules away below 0.5: keyword boxes or
  date boxes. The records don't split them.
- The one real-val photo with no expiry that every reader claims a date
  on.
- Why the VLM's crop arm took longer with M2b's boxes (10.5 min on
  real-val against the stand-in's 7.7, in both of M2b's runs).
- The strip on more than one derived expiry.
- The pipeline against B tag by tag.
- The jobs' memory: `sacct` couldn't reach its database all day.
- Store set v2 and ExpDate test (never opened).

