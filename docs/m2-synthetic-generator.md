# M2: Synthetic generator

Planned 2026-10-21. Status: **done 2026-10-28**: S1 done 2026-10-22 (GPU jobs A
`72914` and B `72915` held); S2 done 2026-10-22 (the derived sets, on both
machines); S3 done 2026-10-22 (the M2 recipe and the chain; job A released,
expected to start between 2026-10-25 and about 2026-11-09); S4 done
2026-10-23 (fonts, text and rendering; the owner's two questions
answered the same day: 7 and 9 dot rows, times boxed as `code`); S5 done
2026-10-23 (geometry, composing, camera; the 500-photo sample looked at;
the owner's decisions on its two findings the same day: a floor on faint
ink, applied; blocks near the background's dates, checked first and found
no help, so the plan's placement is kept and a mask of the pack goes to
Later); S6 done 2026-10-23 (the 50,000 training photos and synth-val made
and checked on the cluster in one CPU job, `72995`, which released job B);
job A started 2026-10-24 at 12:00 and chose its loader (8 workers); S7
done 2026-10-24 (the scoring, tables and report code, checked on M1's runs,
validation and job A's first records); job A trained and scored every run
by 2026-10-26; S8 done 2026-10-28 (every run scored once on the store
photos, the M2 detector, `gen-rot-1280` seed 0, once on ExpDate test);
S9 done 2026-10-28 (`results/m2_detector.md` written by its script, the
README, this plan closed). Nothing in M2's results changes from here. The
learnings guide for M2 (`learnings/m2.md`) is written separately, later.

**Goal.** Teach the date detector the dates M1 never learned: sideways,
month written as a word, and small. A generator draws such dates onto real
pack photos. An ablation measures what it adds on the store photos, next
to a cheap rival (the training photos turned 90°) and a larger input
(1280 px).

**Done when.** `results/m2_detector.md` reports, for every arm of the
ablation (3 seeds each):

- the **validation suite**: ExpDate validation (must not get worse) and
  three hard sets (real dates turned sideways, real dates made small,
  synthetic dates one difficulty at a time);
- the **store photos** by failure tag and by cause (month as a word;
  numbers by print size), next to M1;
- the **M2 detector**, chosen on validation by a rule written below,
  scored once on ExpDate test.

M2 is still judged only on **finding** dates. Reading them is M3's job.

---

## What M1 tells us

### The gap

| Expiry dates found | ExpDate test | Store photos |
|---|---:|---:|
| the M1 detector (`n640`, seed 0) | 637 / 665 | 18 / 81 |
| mean of 3 seeds | 97.1% | 26.7% |

By store tag (mean of 3 seeds): dot-matrix 73%, clean 23%, sideways 0 of
15, small print 0 of 15. Precision stayed at 0.93 to 0.95. The detector
rarely invents dates; it misses them. Four causes explain the misses.

### Cause 1: sideways dates were never in training

17.6% of store date boxes are taller than wide. ExpDate has 0% (real) and
0.5% (synthetic). No seed found a sideways expiry, and none even got a box
at low confidence. This is plain absence from the training data.

### Cause 2: month words were in training, but not like the store's

M1's analysis said ExpDate's dates are about 94% numbers. That's true of
the **real** photos. It isn't true of the **synthetic** photos M1 also
trained on. Counted for this plan, from the ExpDate files:

| | real train | synthetic |
|---|---:|---:|
| dates with the month as a word | 77 of 1,244 (6.2%) | **8,026 of 16,674 (48.1%)** |
| full month names (`April`, `December`) | 0 | 0 |
| ordinals (`19th`) | 0 | 0 |
| median height of those dates at 640 px | 16.0 px | 26.4 px |

So M1 saw about 8,000 month-word dates in training and still found 3% of
the store's (44% got a box at some confidence). And it does find
ExpDate-style month words: it found 185 of 187 validation dates, so at
least 10 of the 12 that have a month word.

The store's month-word dates differ from ExpDate's in three ways:

1. **Full names and ordinals.** 22 of the 36 store expiries with a month
   word spell it out (`Month YYYY` 19, `DDth Month YYYY` 2,
   `DD Month YYYY` 1; `results/m0_store_stats.md`). ExpDate has none:
   every month word is a three-letter abbreviation.
2. **Size.** ExpDate's synthetic month-word dates are big (26 px at
   640 px input). Store dates are small (median 11 px).
3. **Look.** ExpDate's synthetic dates are single, isolated lines, often
   with heavy noise and pasted black shapes (M0's synthetic contact
   sheet). A model can tie "month word" to that synthetic look instead of
   to the word.

So simply adding month-word formats would repeat what Products-Synth
already did. The generator has to fix all three. (The README's "6% of
ExpDate's dates" is corrected in S9.)

### Cause 3: small print is mostly seen, but doubted

| Numeric store expiries, by print height | Found | Boxed at any confidence |
|---|---:|---:|
| 2.5% of the long side and up | 87% | 92% |
| 1.5 to 2.5% | 46% | 91% |
| under 1.5% | 12% | 54% |

At 640 px input the median store date is 11.0 px tall (ExpDate 15.5 px),
and 17.6% are under 8 px. At 1280 px only 0.5% are. Two fixes: small
synthetic dates (data) and a 1280 px input (resolution).

### Cause 4: a threshold chosen where everything is easy

56% of store expiry dates got a box at some confidence; 27% cleared the
thresholds (0.728 for seed 0, about 0.665 for the others). Each threshold
maximised F1 on ExpDate validation, where nearly every date is found with
high confidence. On harder photos confidence drops, and a strict
threshold cuts real dates. The ExpDate
test split showed it too: seed 0's stricter threshold found 14 fewer
expiry dates than seeds 1 and 2, with the same mAP.

### What already works, and what M2 can't fix

- **Works:** numeric dot-matrix dates (73% found, 93% boxed), precision
  (0.93 to 0.95), and box placement (IoU 0.3 adds almost nothing).
- **Not M2's job:** `other-face` photos (a capture problem) and reading
  (M3).
- **The store set is small:** 15 sideways and 15 small-print expiries. A
  difference of 1 to 3 dates between two arms is noise; the report gives
  `k/n` and the range over seeds.
- **The store photos are less independent now.** M1's store result chose
  M2's targets, so M2's store numbers are a somewhat optimistic estimate
  for a new store. Two guards: nothing in this plan changes after a store
  score, and the generator is built from the failure *causes*, never by
  copying any store photo. A fresh set of store photos would be the clean
  test (Later).

## How M2 closes the gap

| Cause | What M2 changes | Measured on |
|---|---|---|
| sideways | generated sideways dates; rival: the training photos turned 90° or 270° | `real-val-rot`, synth-val `sideways`, store `sideways` |
| month as a word | full names, ordinals and abbreviations, drawn small and realistic, inside blocks of other text | synth-val `month-word`, store month-word dates |
| small print | small generated dates; a 1280 px arm | `real-val-small`, synth-val `small`, store `small-print` |
| strict threshold | threshold for recall (F2), chosen on validation photos that include hard cases | store: found vs boxed |
| validation blind to all of the above | a validation suite with real turned dates, real small dates and synthetic hard dates | — |

## What we expect (written before any run)

| Arm | sideways | month as a word | small print | ExpDate validation |
|---|---|---|---|---|
| `base`: M1's data, M2's recipe | still about 0 | low | slightly up (threshold) | as M1 |
| `rot`: + turned copies | up a lot | low | as `base` | as M1 |
| `gen`: + generated photos | up | up a lot | up | as M1, perhaps 1 point lower |
| `gen-rot`: both | up the most | up a lot | up | as M1 |
| `gen-rot-1280`: both, at 1280 px | as `gen-rot` | as `gen-rot` | up the most | as M1 |

If `gen` scores high on synth-val month words but doesn't lift the store's
month-word dates, the generated dates don't look like real ones. That is a
finding about synthetic realism, and it gets written up as one.

---

## What we start from

| Fact | Where it comes from | What it means for M2 |
|---|---|---|
| YOLO lists in `$EXPDATE_DIR/yolo/`: `train_real` 937, `train_synth` 11,858, `val` 165, `test` 665 | M0 A4 | the pools every arm draws from |
| background photos: real train 937 (930 at least 640 px on the long side, 711 at least 1,000 px); synthetic 11,844 once the 14 copies are out (7,255 at least 640 px, 3,143 at least 1,000 px); validation 165 (590 to 2,048 px) | measured for this plan | enough real pack surfaces to draw on |
| `n640` trained 1.28 M images (100 epochs × 12,795) in 66 min, at 22.1 batches of 16 a second (354 images/s) with 8 loader workers; `n1280` at 13.5 batches a second (216 images/s) | M1 GPU budget, job log | the speeds every estimate below starts from |
| `s640` trained as fast as `n640`, and the log warned of slow image access (17.7 MB/s) | M1, learnings §2.9 | loading photos, not the GPU, set the pace |
| `optimizer=auto` gave MuSGD (lr 0.01) to runs over 10,000 steps and AdamW to shorter ones, and set `warmup_bias_lr` to 0. The momentum 0.9 it printed lasted only until warmup, which moves momentum to the `momentum` argument (default 0.937) for the rest of training (found in S3) | M1 job log and checkpoint; Ultralytics `trainer.py` | set it by hand, the same for every arm |
| with `val=False`, Ultralytics validates only after the last epoch; `patience=0` turns early stopping off | Ultralytics 8.4.177 source | how the fixed budget is run |
| Ultralytics reads list files without removing repeats | `data/base.py`, `get_img_files` | listing a file twice repeats its photos |
| Ultralytics checks free RAM for `cache="ram"` on the **node**, not the job's Slurm limit | `data/base.py`, `check_cache_ram` | our own check, or the job is killed |
| `opencv-python` 5.0 comes with Ultralytics; `fonttools` with matplotlib | the laptop venv | the generator needs no new heavy dependency |

**The 14 synthetic copies of validation photo `img_00277.jpg`**, read off
the near-duplicates contact sheet (`3-reused-1.jpg`, checked by eye on
2026-10-20) and confirmed today to be synthetic file names: `img_04501`,
`img_02041`, `img_03967`, `img_00948`, `img_04759`, `img_03871`,
`img_02734`, `img_05924`, `img_02301`, `img_04028`, `img_08236`,
`img_08164`, `img_05985`, `img_08250`. Until now no file listed them; S2
puts them in code.

**M1's Later items given to M2:**

| M1 Later item | In M2 |
|---|---|
| leave out the 14 copies | decision 18, S2 |
| pick the threshold for recall | decision 11 (F2) |
| set `optimizer` and `lr0` explicitly | decision 9 |
| train `n640` for longer | decision 7 (twice M1's budget) |
| faster data loading (RAM cache, more workers) | decision 15 (speed test) |
| `n1280` on the store photos | decision 13 (`gen-rot-1280`) |
| month-name dates for the generator | the generator's text spec |
| exact 90° turns as a rival to synthetic sideways dates | the `rot` arm |
| tiled inference | stays in Later: the 1280 arm asks the same question first |

---

## Decisions

Each comes with its reason. **(new)** marks a choice not written down
before. **(changes M1 n)** marks a departure from M1's decision n.

1. **(new) Backgrounds are ExpDate training photos: half real, half
   synthetic.** Real pack surfaces keep the photos realistic; the
   synthetic ones add variety (11,844 photos against 937). Validation and
   test photos are never used, and neither are the 14 copies. Only
   photos at least 640 px on the long side are used (930 real, 7,255
   synthetic), so no background is enlarged at 640 px input. Their own
   labelled boxes stay.
2. **(new) Generate 50,000 training photos, plus 2,100 for synth-val.**
   Generating is cheap (minutes on the CPU nodes); training is the cost.
   Variety in the causes matters more than count: each real background
   is used about 27 times and each synthetic one about 3 times, always
   with different text, places and effects. Whether more distinct photos
   help is measured (decision 14), not assumed.
3. **(new) The mix of difficulties is set by one rule, not fitted to the
   store photos:** each hard factor (sideways, month word, small print,
   dot-matrix) appears in about 30 to 45% of generated blocks, so the
   model sees plenty of each. The ExpDate photos and the backgrounds' own
   dates, all of the easy kind, keep easy dates at about half of
   everything it sees. Format weights are equal within a family, not the
   store's frequencies.
4. **(new) Every box comes from the ink that was drawn.** The generator
   knows each character it rendered, so a box is the tight rectangle
   around that token's ink after all bending and turning. No box is
   estimated.
5. **(new) A validation suite instead of ExpDate validation alone**
   (changes M1 3). ExpDate validation can't see sideways, month-name or
   small dates, so it can't tell the arms apart. The suite is in
   [Training and validation](#training-and-validation).
6. **The ablation** (M1 Later's none / 90° / synthetic / both, plus two):
   `base`, `rot`, `gen`, `gen-rot`, plus `gen10k` (data size) and
   `gen-rot-1280` (input size), **3 seeds each** (0, 1, 2). **(new)** M1's
   seeds differed by up to 7 of 81 store dates, so one seed per arm can't
   separate arms on the store photos.
7. **(new) Every arm trains on the same number of images: 2.56 million**
   (changes M1 4). An arm with more photos would otherwise also get more
   training steps, and we couldn't tell whether the photos or the extra
   steps helped. 2.56 M is twice `n640`'s 1.28 M, since `n640` was still
   improving at its last epoch. Epochs follow from the budget; warmup
   and the mosaic-off phase keep M1's shares of training (3% and 10%).
8. **(new) Real photos stay at about 7% of what every arm sees**, M1's
   share (937 of 12,795). They are listed several times when generated
   photos are added. Arms then differ only in what the other 93% is made
   of.
9. **(new) The optimiser is set by hand: MuSGD, `lr0=0.01`,
   `momentum=0.937`, `warmup_bias_lr=0.0`** (from M1 Later). That's
   exactly what `n640` trained with under `optimizer=auto`, so `base`
   repeats M1's recipe, and no arm's optimiser depends on its data size
   (M1 C2's caveat). **(changed 2026-10-22, S3)** The plan said
   `momentum=0.9`, read off M1's log line `MuSGD(lr=0.01, momentum=0.9)`.
   That is only the starting value: Ultralytics' warmup moves every
   parameter group's momentum from 0.8 to the `momentum` argument, which
   auto leaves at its default of 0.937, and never resets it. M1's
   checkpoint records `momentum: 0.937`, and two tiny CPU runs ended
   warmup exactly where that predicts (S3).
10. **(new) The final weights are the model; no early stopping**
    (changes M1 4). `best.pt` is picked on ExpDate validation, which can't
    see the hard dates, so it would pick for ExpDate's kind of date.
    Training uses `val=False` and `patience=0`: no validation until the
    end, which also saves time. The run's model is `last.pt`.
11. **(new) Threshold: the best F2 on the three real validation sets
    pooled** (changes M1 5; M1 Later). F2 counts a missed date twice as
    much as a false box. The pool (`real-val`, `real-val-rot`,
    `real-val-small`) holds real photos with hard dates, so the threshold
    isn't set where everything is easy. Synthetic photos don't set it:
    their confidences may not carry over to real ones. Each run keeps its
    own threshold, unchanged on test and store photos.
12. **(new) The M2 detector is chosen by a rule written now, on
    validation only**, before any store score (rule in [Decision
    rules](#decision-rules)). The store photos then judge every arm; none
    is picked by its store score.
13. **(new) The 1280 px question uses one arm chosen now: `gen-rot`.** It
    has the most varied data. Choosing it in advance means the 1280 runs
    don't wait for any result, so no GPU waits either. Tiled inference,
    M1's other option, goes to Later.
14. **(new) Data size is measured by distinct photos, at the same mix:**
    `gen10k` lists 10,000 generated photos 5 times, `gen` lists 50,000
    once. Same share of generated photos, same training budget; only the
    number of different generated photos changes.
15. **Loader settings come from a speed test before the arms** (M1
    Later): 3 epochs of `base` with 8 workers, 24 workers, and 24 workers
    plus RAM cache. The fastest wins; within 10%, the simpler. RAM cache
    is used only when our own estimate fits in 60% of the job's memory.
16. **(new) Two GPU jobs share one work queue, and both are queued on
    day one, held** (changes M1's single holder job). See S1 and [The
    chain](#the-chain-two-gpu-jobs-one-work-queue). The cluster's caps
    (2 running and 5 submitted, counting every job of ours: S1) allow
    it, but the two run together only while nothing else of ours runs.
17. **Store photos never go to the cluster** (as M1 7). Store scoring
    runs on the laptop's CPU. ExpDate test is scored once, for the M2
    detector's 3 seeds only (as M1 6).
18. **The 14 synthetic copies of `img_00277.jpg` leave training** (M1
    Later), so validation is fully clean from M2 on.

---

## The generator

### One generated photo

1. **Background.** Pick an ExpDate training photo (decision 1), shrunk to
   at most 1,600 px on the long side. No model input is bigger than
   1,280 px, so more pixels would only cost disk and loading time.
2. **Blocks.** Draw 1 block (60%) or 2 (40%). A block is 1 to 5 lines
   printed together, like the panel on a pack:

   ```
   MFG: 12/2025          ← prod  + date (mfg)
   EXP: 11/2027          ← due   + date (expiry)
   BATCH NO: K2311       ← code
   MRP Rs. 450.00        ← no box: a distractor
   ```

3. For each block: choose its text, style, size, angle and surface;
   render it at 4× the final resolution; bend and turn it; shrink it to
   its final size; find a free place; blend it in.
4. **Camera effects** on the whole photo, so the new text and the
   background share the same blur, noise and compression.
5. **Save** the JPEG, its YOLO label file, and one JSON line describing
   everything drawn.

### Text (`synth/text.py`)

**Date values:** years 2018 to 2035, any valid day. In a block with two
dates the expiry is the mfg date plus 6 to 36 months.

**Formats:**

| Family | Formats |
|---|---|
| numbers, with a day | `DD/MM/YYYY` `DD-MM-YYYY` `DD.MM.YYYY` `DD MM YYYY` `DD/MM/YY` `DD.MM.YY` `DD-MM-YY` `YYYY.MM.DD` `YYYY/MM/DD` `YYYY-MM-DD` `YY.MM.DD` `YYYYMMDD` `DDMMYYYY` `DDMMYY` |
| numbers, month only | `MM/YYYY` `MM-YYYY` `MM.YYYY` `MM/YY` `YYYY.MM` `YYYY/MM` |
| month word, full name | `Month YYYY` `DD Month YYYY` `DDth Month YYYY` `Month DD, YYYY` |
| month word, abbreviation | `MON YYYY` `MON-YYYY` `MON.YYYY` `MON/YYYY` `MON YY` `DD MON YYYY` `DD-MON-YYYY` `DD/MON/YYYY` `DD.MON.YYYY` `DDMONYY` `DD MON YY` `DDth MON YYYY` `MON DD YYYY` `YYYY.MON.DD` `YYYY MON DD` |
| range | `MM/YYYY-MM/YYYY` `MM/YY-MM/YY`: two dates, mfg then expiry |

The list comes from `CLAUDE.md`'s store formats, ExpDate's own shapes and
how packs print dates generally. **Sampling:** numbers 55%, month word
45%; within month words, full name 50% and abbreviation 50%; a day is
printed on 70% of numeric dates and 40% of month-word ones; half of the
month-word dates with a day use an ordinal (`1st`, `2nd`, `3rd`, `4th` …
`11th`, `12th`, `13th` … `21st`, `22nd`, `23rd` … `31st`). Words are UPPER
50%, Title 45%, lower 5%. Within those choices the format is uniform.

**Other tokens:**

| Class | Examples |
|---|---|
| `due` (expiry words) | `EXP`, `EXP.`, `EXP:`, `EXP DATE`, `EXPIRY DATE:`, `Best Before`, `BEST BEFORE:`, `BB`, `B.B.`, `USE BY`, `Use before` |
| `prod` (mfg words) | `MFG`, `MFG:`, `MFD`, `Mfg. Date:`, `MFG DT`, `PKD`, `PKD:`, `Packed on:`, `DOM`, `Date of Mfg.` |
| `code` (lot, batch and time) | `LOT A23K7`, `B.No. 2307B`, `BATCH: K2311`, `L 21346`, `14:32` |
| no box (distractors) | `MRP Rs. 450.00`, `(Incl. of all taxes)`, `Net Wt. 1.2 kg`, `Net Qty 400 g`, `Best Before 12 months from Mfg.` (only `Best Before` is `due`), `1800 123 4567`, `Lic. No. 10012345678901` |

Distractors teach "digits are not always a date", which keeps precision
high next to prices, weights and licence numbers. **(changed 2026-10-23,
S4)** A time like `14:32` is a `code`, not a distractor: ExpDate's own
photos, real and synthetic, box the time printed beside a date as
`code`, and they are half of what every arm sees (S4's record).

**Block kinds:**

| Kind | Share | Lines |
|---|---:|---|
| single | 35% | `[expiry word] date` (the word on 70% of lines) |
| pair | 35% | mfg line and expiry line, same format (mfg first 80% of the time) |
| panel | 20% | a pair plus 1 to 3 lines of codes and distractors, in the same font |
| range | 5% | `[word] MM/YYYY-MM/YYYY` |
| relative | 5% | an mfg line and `Best Before N months from Mfg.`: only the mfg date is a date |

Panels and pairs give the two-dates-per-photo layout of real packs (64%
of store photos show two dates, 9 to 13% of ExpDate's real photos), and
the **same font** for the date and its neighbours makes the model find a
date by what it says, not by looking different (cause 2).

### Print styles (`synth/render.py`)

| Style | Share | How |
|---|---:|---|
| solid | 40% | a TrueType font, regular or bold |
| dot-matrix / inkjet | 35% | "dotify": render the text, sample it on a grid, draw a dot where the grid point is inked (below) |
| label | 15% | a white or cream sticker behind the block, crisp black text (thermal printer look) |
| embossed | 10% | no ink: the text raises or presses the surface, lit from one side |

**Dotify**, the dot-matrix renderer:

```
mask = the text rendered in a bold font, 4× size
rows = 7 or 9 dots per character height        (5×7 and 7×9 printer fonts are 7 and 9 dots tall)
pitch = character height / rows
for every grid point:                          (horizontal pitch × 0.8 to 1.2)
    if the mask covers ≥ 40% of the point's cell: draw a round dot there
dot radius 0.30 to 0.48 × pitch, position jitter σ = 0.06 × pitch,
2 to 8% of dots dropped, inkjet look: blur σ = 0.15 to 0.35 × pitch
```

It works on any font, so dot-matrix month names come for free. The pixel
font VT323 gives blocky glyphs close to a real coding printer's; other
fonts give inkjet-like ones. **(changed 2026-10-23, S4)** The plan said
5, 7 or 9 rows. At 5 rows a font's strokes are about one cell wide and
its dates garble (`experiments/m2-dot-rows/`), and the standards named
are 7 and 9 dots tall, so 5 rows was dropped.

**Rendering at 4×, then shrinking with an area filter**, gives small text
the soft, anti-aliased look a camera gives it, instead of sharp pixels.
Each token gets its own mask, so its box is known exactly.

**Fonts** (`synth/fonts.py`): about 20 families under the SIL Open Font
License or Apache 2.0, fetched from the Google Fonts repository at a
pinned commit and checked by SHA-256 (as `download_expdate.py` does). A
check with `fontTools` confirms every font has every character the text
spec uses. Pinned in S4 (google/fonts `e7db6ca`, all 20 in its `ofl/`
folder):

| Split | Families |
|---|---|
| training (16) | Roboto, Open Sans, Lato, Montserrat, Source Sans 3, Noto Sans, Work Sans, Oswald, Roboto Condensed, Barlow Condensed, Noto Serif, Merriweather, Roboto Mono, Source Code Pro, Share Tech Mono, VT323 |
| synth-val only (4) | IBM Plex Sans, Archivo Narrow, PT Serif, IBM Plex Mono |

The 4 held-out families never appear in training photos, so synth-val
measures whether the model learned dates or memorised fonts.

### Geometry (`synth/warp.py`)

| Factor | Shares |
|---|---|
| orientation | upright (within ±5°) 55%; tilted 5° to 35° either way 15%; sideways 90° or 270° (±8°) 30% |
| surface | flat 75%; cylinder (a can or bottle: the text compresses towards the edges) 15%; bend (a cap or jar: the line arcs) 10% |
| perspective | a mild random homography on 40% of blocks |

Exact quarter turns use `numpy.rot90`, which loses nothing. Other angles
and the warps use OpenCV (`warpAffine`, `warpPerspective`, `remap`) on an
enlarged canvas, so nothing is cut off. After every transform, each
token's box is recomputed from its warped mask: the tightest upright
rectangle around its ink. Tilted dates therefore get the same kind of box
as the store labels: an upright rectangle around the date.

### Size

The **print height** is the height of the date's ink across its line,
divided by the photo's long side: the same measure as the store's
small-print rule (`store_import.print_height`).

| Band | Share | Range (log-uniform) |
|---|---:|---|
| normal | 70% | 1.5% to 4.5% |
| small | 30% | 0.6% to 1.5% |

0.6% is 8 px at 1,280 px input, about the smallest a date can be and still
be found; 4.5% covers ExpDate's large dates. Sizes are drawn before the
background: **a photo with a small block gets a background of at least
1,000 px**, so a small date has real pixels behind it instead of being
enlarged later at 1,280 px input.

### Placement and blending (`synth/compose.py`)

- **A free place:** inside the photo, clear of every existing labelled box
  and every block already placed, with a margin of half a line. Of 20
  random candidates, the one over the plainest surface (lowest mean
  gradient) is taken 70% of the time, a random one 30%. After 30 failed
  tries the block shrinks by 20%; then it's skipped and recorded.
- **Ink against the surface:** dark ink (black, dark blue, brown, dark
  red) on light surfaces, light ink (white, cream, silver, yellow) on
  dark ones; 15% colourful ink; 20% low contrast (luminance only 8 to 15%
  apart).
- **Blending:** dark ink multiplies the surface, so its texture and
  shading show through; light ink is laid over. The ink is also scaled by
  the surface's local brightness, so a shadow falls across text and
  background alike.
- **Ink defects:** opacity 75 to 100%, uneven density, a slight spread,
  and now and then a scratch through a character.
- **No box round ink that barely shows** (added 2026-10-23, owner, after
  S5's look check): once a block is laid on, every boxed token's ink must
  change the photo by at least 0.04, or the block is taken off again and
  gets a fresh ink; after 3 inks it is skipped and recorded. The change is
  the colour distance, weighted by the ink's alpha and scaled so that a
  grey change is its change in luminance (0 to 1): 0.04 is half the
  smallest low-contrast gap above. Colour counts as well as light: strong
  blue on dark brown is close in luminance, yet a camera sees it. An
  embossed block's relief is its only "ink", so one too faint is skipped.

### Camera effects (`synth/camera.py`)

Applied to the whole photo, mild on purpose: heavy damage belongs to M4's
readability checker, which can reuse this module with stronger settings.

| Effect | Share of photos | Range |
|---|---:|---|
| defocus blur | 40% | Gaussian σ 0.3 to 1.2 px |
| motion blur | 10% | 3 to 7 px line kernel |
| sensor noise | 50% | Gaussian σ 2 to 6 (of 255) |
| glare | 15% | 1 or 2 soft bright ellipses, 5 to 25% of the short side, centred near a block half the time |
| uneven light | 30% | a linear or radial brightness ramp of ±25% |
| dim light | 10% | brightness × 0.5 to 0.8, plus noise |
| colour cast | 30% | white balance shifted up to 8% per channel |
| JPEG | all | quality 70 to 95, as the photo is saved |

### Labels and the sidecar

- **YOLO label lines** (`class cx cy w h`, classes `0 date`, `1 due`,
  `2 prod`, `3 code`, as `yolo.CLASSES`) for every token with a class,
  plus the background's own boxes.
- **The box rule is ExpDate's and the store's:** a date box covers the
  date value with its separators and ordinal (`19th December 2026` is one
  box), not the `EXP` word (`due`) and not a time or code after it. A
  range is two dates.
- **The sidecar**, one JSON line per photo: background, and for each block
  its kind, style, font, size, angle, surface, ink and camera effects; for
  each token its text, class, box, and for dates the role (expiry or mfg),
  the format, and the year, month and day. The label lines are written in
  the sidecar's token order, so the two always match. M3 can reuse the
  roles and parts.

### synth-val: the held-out synthetic check

2,100 photos, generated with a different seed, the 4 held-out font
families, and the **165 validation photos as backgrounds** (never trained
on). Each photo has **one** new date on a single line, the **target**,
loaded as an `exp` box, so the evaluator's expiry recall is the target
recall. The validation photos' own dates count as ordinary dates.

| Stratum | Photos | The target date |
|---|---:|---|
| `clean` | 300 | upright, numbers, normal size, solid or label style, flat |
| `sideways` | 300 | as `clean`, turned 90° or 270° |
| `month-word` | 300 | as `clean`, month as a word (full name and abbreviation, half each) |
| `small` | 300 | as `clean`, small band, on validation photos of at least 1,000 px |
| `dot-matrix` | 300 | as `clean`, dot-matrix style |
| `curved` | 300 | as `clean`, cylinder or bend |
| `mixed` | 300 | drawn with the training spec |

Each stratum changes one thing from `clean`, so recall per stratum shows
what the model learned, one difficulty at a time. Camera effects follow
the training spec in every stratum.

### Four rules for realism

1. **Real surfaces underneath:** backgrounds are pack photos, not flat
   colours.
2. **One camera for everything:** blur, noise, light and JPEG are applied
   to the finished photo, never to the text alone.
3. **Big, then small:** text is rendered at 4× and shrunk, as a camera
   sees it.
4. **Dates among look-alikes:** panels put the date in the same font as
   prices, weights and codes, so the model must learn what a date says.

And one rule against leaks: **nothing is designed from a store photo.**
The causes come from M1's aggregate analysis; the formats from
`CLAUDE.md`, ExpDate and general packaging practice.

### The spec (`synth/spec.py`)

All shares and ranges above live in one frozen dataclass, `GenSpec`, with
the synth-val strata as overrides of it. The spec's SHA-256 (of its JSON)
goes into every manifest and every training run's record, so each model
names exactly the data it saw. Photo `i` of a set is drawn from its own
random generator, `numpy.random.default_rng([set_seed, i])`, so the same
photo comes out however the work is split into jobs. Set seeds: `gen` 1,
`synth-val` 2, `gen-sample` 3.

### Code layout

```
src/bestbefore/synth/
  spec.py      GenSpec, the training spec and the synth-val strata
  fonts.py     font list (family, file, SHA-256, style, split), loading
  text.py      dates, formats, tokens, blocks
  render.py    block → 4× RGBA layer + one mask per token, in 4 styles
  warp.py      turn, tilt, perspective, cylinder, bend; boxes from masks
  compose.py   backgrounds, placement, ink colour, blending
  camera.py    whole-photo effects
  make.py      make_one(i, spec, ...) → image, boxes, sidecar line; write_one()
```

The data types, in `text.py`:

```python
@dataclass(frozen=True)
class Token:
    text: str
    cls: str | None                  # "date", "due", "prod", "code" or None (no box)
    role: str | None = None          # dates only: "expiry", "mfg" or "target"
    parts: tuple[int, int, int | None] | None = None   # dates only: year, month, day
    format: str | None = None        # dates only, e.g. "DDth Month YYYY"
    space_before: bool = True        # False: printed against the token before (a range; S4)

@dataclass(frozen=True)
class Block:
    lines: tuple[tuple[Token, ...], ...]
    kind: str                # single, pair, panel, range, relative
```

---

## Training and validation

### The validation suite

| Set | Photos | Dates | Made from | Measures |
|---|---:|---:|---|---|
| `real-val` | 165 | 187 | ExpDate validation, as it is | no regression (the guard) |
| `real-val-rot` | 165 | 187 | each validation photo turned 90° or 270° | sideways, on real print |
| `real-val-small` | 41 | about 186 | the validation photos in 2 × 2 grids | small print, on real print |
| `synth-val` | 2,100 | 2,100 targets, plus the backgrounds' dates | the generator (held-out fonts, validation backgrounds) | each difficulty alone; month words |

A 2 × 2 grid halves every date's size relative to the photo: ExpDate's
median of 16 px at 640 px input becomes about 8 px, the size of store
small print. The pixels are still real print. 165 photos make 41 grids;
the one photo left over is named in the manifest.

**Scoring a run** (`scripts/score_suite.py`, written to `suite.json`):

- predictions on all four sets with `rect=False`, as M1 D3;
- the threshold: best F2 over `real-val`, `real-val-rot` and
  `real-val-small` pooled (decision 11);
- per set: found at IoU 0.5 and 0.3 at that threshold, boxed at any
  confidence, precision, false boxes per photo, and Ultralytics' mAP@0.5
  per class (one dataset file per set);
- synth-val per stratum: target recall at the threshold and at any
  confidence.

### The arms

R = ExpDate real train (937). E = ExpDate synthetic without the 14 copies
(11,844). `-rot` = one copy of each photo turned 90° or 270° (a seeded
coin per photo). G50k = the 50,000 generated photos; G10k = the first
10,000 of them.

| Arm | Real photos (repeated to about 7%) | Other photos | Photos listed | Epochs | Input |
|---|---|---|---:|---:|---:|
| `base` | R × 1 | E | 12,781 | 200 | 640 |
| `rot` | (R + R-rot) × 1 | E + E-rot | 25,562 | 100 | 640 |
| `gen` | R × 5 | E + G50k | 66,529 | 38 | 640 |
| `gen-rot` | (R + R-rot) × 3 | E + E-rot + G50k | 79,310 | 32 | 640 |
| `gen10k` | R × 5 | E + G10k × 5 | 66,529 | 38 | 640 |
| `gen-rot-1280` | as `gen-rot` | | 79,310 | 32 | 1,280 |

Each arm sees 2.53 to 2.56 million images. The code (`m2.py`):

```python
BUDGET = 2_560_000     # images per run: twice M1's n640 (100 epochs x 12,795)
REAL_SHARE = 0.07      # M1's share of real photos (937 of 12,795)

def real_repeats(n_real: int, n_other: int) -> int:
    """How often to list the real photos so they're about REAL_SHARE of the mix."""
    return max(1, round(REAL_SHARE * n_other / ((1 - REAL_SHARE) * n_real)))

def schedule(n_listed: int, share: float = 1.0) -> dict:
    """Epochs for the budget; warmup and mosaic-off keep M1's 3% and 10%."""
    epochs = max(1, round(share * BUDGET / n_listed))
    return dict(epochs=epochs, warmup_epochs=round(0.03 * epochs, 2),
                close_mosaic=max(1, round(0.10 * epochs)))
```

### The recipe

```python
RECIPE = dict(batch=16, fliplr=0.0, deterministic=True,     # as M1
              optimizer="MuSGD", lr0=0.01, momentum=0.937,   # what n640 trained with (decision 9)
              warmup_bias_lr=0.0,                            # auto sets this too
              patience=0, val=False)                         # no early stopping; validate at the end
```

Everything else is Ultralytics' default, as in M1 (mosaic, HSV, ±10%
shift, ±50% zoom; no rotation, no flips). `rot` turns photos by exact
quarter turns in its data, never by Ultralytics' `degrees`, which loosens
the boxes of long, thin dates. M1's `detector.SETTINGS` stays as it is,
so M1's runs remain reproducible.

### Decision rules

Written before any run, as code in `m2.py`, applied by the chain and
re-checked by each experiment's `summarise.py` (as M1 did).

**1. Loader** (after the speed test):

```python
def loader_choice(speed: dict[str, float]) -> str:
    """Images per second in epoch 2 of each speed run: a = 8 workers,
    b = 24 workers, c = 24 workers + RAM cache. The fastest; within 10%
    of it, the simplest (a, then b, then c)."""
```

Epoch 2 is timed because epoch 1 includes the loader workers' start-up
and the first, uncached read of every photo, and the last epoch includes
the final validation (Ultralytics' `results.csv` has a cumulative `time`
column). **(corrected in S3)** The RAM cache is filled before that
clock starts, so it isn't in epoch 1's time either; it is in the wait
for the first row, which the watchdog counts separately. An arm uses RAM
cache only if 30 sampled photos, scaled to the arm's size, need under 60%
of `SLURM_MEM_PER_NODE`.

**2. Pilot gate** (before the generated arms):

```python
def pilot_passes(suite: dict) -> bool:
    """The generated labels are learnable: a short run on `gen` boxes at
    least half of synth-val's targets at any confidence (IoU 0.5)."""
    return suite["synth-val"]["any_conf"]["expiry_recall"] >= 0.5
```

A model nearly always learns its own training distribution, so failing
this means broken labels. The chain then stops the generated arms before
about 30 GPU-hours are spent on them.

**3. The M2 detector** (once every candidate's 3 seeds are scored):

```python
NOISE = 0.01
CANDIDATES = ("base", "rot", "gen", "gen-rot", "gen-rot-1280")   # cheapest first
HARD = ("real-val-rot", "real-val-small", "synth-val")

def decide_detector(suites: dict[str, list[dict]]) -> str:
    """Eligible: mean mAP@0.5 for dates on real-val no more than NOISE
    under base's. Among them, the highest mean mAP@0.5 over the HARD sets;
    any candidate within NOISE of it goes to the cheapest."""
```

mAP is used because it doesn't depend on a threshold. The M2 detector is
the chosen arm's **seed 0**, declared in advance as in M1, with its own
F2 threshold. `gen10k` isn't a candidate: it answers the data-size
question.

**Reading the side questions** (also fixed now):

- **Data size:** if `gen` beats `gen10k` by more than 1 point on the hard
  sets, more distinct photos help, and 200,000 becomes a Later candidate.
  Otherwise 50,000 is already enough.
- **Input size:** `gen-rot-1280` against `gen-rot`, on `real-val-small`
  first.
- **Rotation:** `rot` against `base`, and `gen-rot` against `gen`.

### The chain: two GPU jobs, one work queue

`scripts/m2_chain.py`, run by every GPU job. It walks a fixed task list
and runs the first task that is **ready** (its data and inputs exist),
**not done**, and **not claimed**:

```
stage 1: needs the derived sets (S2)
  m2-smoke              1 epoch on 2% of base, then scored at once      ~3 min
                        (synth-val missing), so scoring is tested on the GPU too
  m2-speed-a, -b, -c    3 epochs of base each                           ~5 min each
  → loader decision
  m2-base-s0, m2-rot-s0, then the s1s, then the s2s                     ~2 h each

stage 2: needs the generated sets (S6)
  m2-pilot              gen, seed 0, 10% of the budget, then scored     ~15 min
  → pilot gate
  m2-gen-rot-1280-s0..s2   (longest first)                              ~3.3 h each
  m2-gen-s0, m2-gen-rot-s0, m2-gen10k-s0, then the s1s, then the s2s    ~2 h each

scoring: needs a finished run and all four suite sets (the smoke: the three real ones)
  suite.json for each run but the speed runs                            ~3 min each
  → the M2 detector, once every candidate is scored
```

- **Claims.** A task is claimed by creating `results/runs/m2-claims/<task>/`
  with `os.mkdir`, which is atomic: of two jobs trying at once, exactly
  one succeeds. The folder holds the Slurm job id. A claim whose job is no
  longer in `squeue` is stale, and is taken over. **(added in S3)** So is
  a claim holding this job's own id: it dates from before a Slurm requeue
  (this cluster requeues a job whose node fails, `JobRequeue=1`). Of two
  jobs taking over the same stale claim, one wins: each first creates a
  takeover marker named after that claim, again with `os.mkdir`.
- **Done** means the run's `run.json` says `finished` (training), or its
  `suite.json` exists (scoring). A run cut off midway is restarted from
  scratch in a new folder.
- **Order:** scoring tasks first (quick, and they unblock decisions);
  then longest first, so the two GPUs finish together; seed 0 of every
  arm before any seed 1, so early results already cover every arm.
- **Nothing to do:** the job exits, freeing the GPU, except while the
  other job is running the pilot, which unlocks most of stage 2 within
  minutes: then it waits up to 30 minutes, checking every 5.
- **Watchdog** (added 2026-10-22, with the 3-day limit): the chain stops
  a training run when its `results.csv` gains no epoch for 2 hours (the
  longest epoch, `gen-rot-1280`'s, is about 6 minutes at M1's speed),
  marks it failed in its `run.json`, and moves on. A hung loader or a
  stuck read on the shared filesystem doesn't crash, so without this it
  would hold the GPU until the time limit. **(added in S3)** Training
  starting counts as progress too: a callback records it in `run.json`
  once the label scan and the RAM cache are done. So caching has its own
  2 hours and never counts against the first epoch, and a read stuck
  during caching is still caught. `results.csv` gains a row every epoch
  with `val=False` too (checked in S3).
- **Failures** (added in S3): a task that fails twice (an error, or
  stopped by the watchdog) is left for a person. The dry run lists it,
  and it doesn't keep a job alive or earn a replacement.
- **Time left** (added in S3): a task starts only if twice its estimate
  fits before the job's end (`SLURM_JOB_END_TIME`). Otherwise the job
  ends with tasks left and gets a replacement, so the time limit doesn't
  cut runs short in normal running. A run cut off anyway (a much slower
  run, a `scancel`) is restarted from scratch by a later job, once its
  claim is stale.
- **Decisions** are written to `results/runs/m2-decisions.json` as soon as
  their inputs are complete. `--dry-run` prints every task with its state
  (done, claimed by job N, ready, waiting for X).
- **A job that ends with tasks left** (time limit, crash, or nothing ready
  yet) gets a replacement at once: held if its data isn't ready, released
  if it is. At most two GPU jobs are kept. The replacement counts toward
  the 5-job cap (S1), which other jobs of ours share, so if `sbatch`
  refuses, the chain logs it and exits normally. **(added in S3)** An
  error in the chain itself ends the job without a replacement, which
  would only fail the same way.

---

## Slices

Slices are numbered in the order to do them. A slice that ends in an HPC
job comes as early as its inputs allow, so the job waits in the queue
while the next slice is written. Each slice says where it runs and how
it touches the cluster.

### S1. Queue the GPU jobs · cluster · *submits 2 GPU jobs*

**Goal:** two GPU jobs in the queue from day one, held so neither starts
before its work is ready.

**Why held.** In M1 the placeholder job had to exit if it started before
the chain existed, which would have lost its place. A job submitted with
`--hold` can't start; `scontrol release` makes it eligible when its work
is ready. It keeps its place because the queue is ordered by submit time
alone (every job has priority 1, every partition the same tier) and a
release keeps the submit time (both measured in step 3).

1. **Laptop:** write `slurm/m2_gpu.sbatch`, commit, push.

   ```bash
   #!/bin/bash
   # Holds a place in the GPU queue for M2's training (docs/m2-synthetic-generator.md, S1).
   #
   #   cd ~/bestbefore && sbatch --hold slurm/m2_gpu.sbatch   # twice: jobs A and B
   #   scontrol release <job id>                              # once its work is ready
   #
   # The queue is first come, first served by submit time, and a release
   # keeps the submit time, so a held job keeps its place without starting
   # early. Slurm copies this script at submission but reads
   # slurm/m2_chain.sh when the job starts, so the chain can be written
   # after submitting. If it isn't there yet, the job exits at once rather
   # than keep a GPU idle.
   #SBATCH --job-name=m2
   #SBATCH --partition=gpu
   #SBATCH --gres=gpu:1
   #SBATCH --cpus-per-task=24
   #SBATCH --mem=96G
   #SBATCH --time=3-00:00:00
   #SBATCH --output=slurm/logs/%x-%j.out

   echo "started $(date '+%F %T') on $(hostname)"
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
   df -h /tmp | sed 's/^/local disk: /'
   if [ ! -f slurm/m2_chain.sh ]; then
       echo "slurm/m2_chain.sh is not there yet: exiting without using the GPU"
       exit 1
   fi
   exec bash slurm/m2_chain.sh
   ```

   24 CPUs and 96 GB are half a GPU node's CPUs and a fifth of its
   memory: room for 24 loader workers and a RAM cache of the smaller arms.
   They fit beside any GPU job queued on 2026-10-22 (8 to 23 CPUs, 110 to
   230 GB each). The plan said they couldn't be raised once the job
   waits; step 3 found they can (`scontrol update`), so S3 and S6 can
   adjust them before releasing a job. Only the script is fixed at
   submission, which is why it does nothing but start the chain.
2. **Cluster, login node:**

   ```bash
   cd ~/bestbefore && git pull && mkdir -p slurm/logs
   sbatch --hold slurm/m2_gpu.sbatch       # job A: stage 1, released in S3
   sbatch --hold slurm/m2_gpu.sbatch       # job B: stage 2, released by S6's check job
   squeue -u $USER -o "%.10i %.6j %.9T %.16r"
   ```

3. **Read the limits** and write them here. Measured 2026-10-22 with
   `sacctmgr`, `scontrol show config`, `sprio`, `sinfo`, and three
   throwaway jobs on `short` (held, never run, cancelled at once):

   | What | Measured | What it means for M2 |
   |---|---|---|
   | job caps | `limit_gpu_qos` is our account's only QOS, so it covers **every** job of ours on every partition, CPU jobs and other projects' jobs included: **2 running**, **5 submitted** (waiting + running) | A, B and every CPU job share 2 run slots and 5 queue slots |
   | job arrays | each task counts as one job: with 1 job queued, a 6-task array was refused (`QOSMaxSubmitJobPerUserLimit`), a 4-task one accepted | S6's 51-task array can't be submitted (note in S6) |
   | queue order | every job has priority 1 (`priority/multifactor`, all weights 0), every partition priority tier 1; Slurm 23.11, backfill | first come, first served by submit time |
   | hold, then release | a held job kept its submit time after `scontrol release`, at priority 1 | a released job keeps its place |
   | changing a waiting job | `scontrol update` raised a held job's CPUs, memory and time limit | S1's resources aren't final |
   | CPU partitions | `short`: `cn1`–`cn4`, 6 h; `defaultq`: `cn1`–`cn4`, 3 days; 48 CPUs and about 500 GB per node | S2's derive job (16 CPUs, 1 h) fits `short` |

   **Can 2 GPU jobs wait while 2 CPU jobs run?** Yes: that is 4 of the
   5 submitted. But only 2 jobs of ours run at once, so while 2 CPU jobs
   run neither GPU job can start, and A and B run together only while
   nothing else of ours runs. A job from another project of ours was
   running on 2026-10-22 (ends 2026-10-23), so A, B and S2's derive job
   bring us to 4 of 5.

   **The GPU queue on 2026-10-22:** all four H100s are in jobs of up to
   7 days; the first ends about 2026-10-25 22:45. 10 GPU jobs from 3
   other users, submitted earlier, wait ahead of A and B (each user runs
   at most 2). So job A is unlikely to start before 2026-10-26 and may
   wait a week or more. S2 and S3 have time; releasing A as soon as S3 is
   done costs nothing.

**Check:** both jobs `PENDING`, reason `JobHeldUser`. Their ids go into
this plan.
**Commit:** `feat: m2 GPU job script, submitted held`

**Done 2026-10-22.** Job A is **`72914`**, job B **`72915`**: both
`PENDING`, reason `JobHeldUser`, submitted at 20:41:43 with 24 CPUs,
96 GB and 2 days, logging to `slurm/logs/m2-<id>.out`. The script on the
cluster has the same SHA-256 as the committed one. `sbatch --test-only`
gave an unheld copy a start of 2026-10-27 on `cn5`. That estimate leaves
out the jobs ahead that are waiting only on their owners' caps, so the
real start is likely later.

**Changed 2026-10-22: 3 days, not 2.** A GPU is hard to get here, and a
job cut off by its limit means queueing again. 3 days is the `gpu`
partition's maximum, so the partition stays the same; stage 2 alone
(about 29 GPU-hours at M1's speed) then fits even if the generated photos
load 2.5 times slower. The two held jobs were raised on 2026-10-22 with
`scontrol update JobId=72914 TimeLimit=3-00:00:00` (and the same for
72915; S1's check showed a waiting job's limit can be raised). `squeue`
then showed both still `PENDING`, reason `JobHeldUser`, with a time limit
of `3-00:00:00` and their submit time unchanged (2026-10-22 20:41:43),
so they kept their place in the queue. The script now says 3 days for
any replacement. `long` would allow 7 days, but nothing in M2 needs more
than 3.

### S2. Derived sets · laptop, then a CPU job · *submits 1 CPU job*

**Goal:** the turned training copies (for `rot`), the two real hard
validation sets, and the training list without the 14 copies, on both
machines.

**Code:**

- `config.py`: `generated_dir()`, read from `GENERATED_DIR` (laptop
  `data/generated`, cluster `~/bestbefore-data/generated`); added to
  `.env.example`.
- `src/bestbefore/derived.py`:
  - `turn(image, boxes, quarter)`: exact quarter turns with
    `Image.transpose`. A box `(x1, y1, x2, y2)` in 0..1 becomes
    `(y1, 1−x2, y2, 1−x1)` for 90° anticlockwise and
    `(1−y2, x1, 1−y1, x2)` for 270°.
  - `grid(four samples)`: each photo centred in a C × C cell (grey 114
    padding, C = the longest side of the four), on a 2C × 2C canvas;
    boxes scaled and shifted. **(new)** The photos go into grids in fours
    of similar size (sorted by long side), so every grid halves its
    dates' size nearly exactly; the largest photo is the one left over.
  - `write_yolo(...)`: the JPEG (quality 95) into `images/<set>/`, the
    label lines (`yolo.label_lines`) into `labels/<set>/`; then
    `check_written` reads every one back (size, classes, boxes).
  - `load_yolo_set(list_path) -> list[Sample]`: samples from images and
    label files, so the evaluator, `contact_sheet.py` and `box_stats.py`
    work on every derived and generated set. **(changed)** The `sidecar`
    argument (`target` dates as `exp`, the stratum as `tag`) moves to S6,
    which writes synth-val. Its sidecar's format is only fixed in S5, so
    writing the reader now would mean guessing that format.
- `src/bestbefore/m2.py` (begun): `REUSED_VAL_COPIES`, the 14 ids, with a
  comment pointing to the near-duplicates experiment; the
  `$GENERATED_DIR/m2/` layout: `derived/images/<set>/` and
  `derived/labels/<set>/`, `lists/<name>.txt`, `manifests/<name>.json`.
- `scripts/derive_sets.py [--only val] [--workers N]`: writes
  `m2/derived/`, the lists (`train_synth_clean`, `real_rot`, `synth_rot`,
  `real_val_rot`, `real_val_small`) and `m2/manifests/derived.json`
  (counts, seed, git commit). It stops if any of the 14 ids is missing
  from the synthetic list. Details fixed while writing it:
  - **Sources** are ExpDate's YOLO lists and label files, exactly what M1
    trained and validated on, not the JSON annotations.
  - **The coin** for each photo's turn is seeded with its set and file
    name, not the file name alone: real and synthetic photos share names
    (`img_00003.jpg` is in both).
  - **Lists** hold absolute paths, one per line, written on each machine.
    `train_synth_clean` lists ExpDate's own `yolo/images/synth/` paths
    without resolving their symlinks, because Ultralytics finds a label
    by turning `/images/` into `/labels/` in the path as listed.
- `sets.py`: `real-val-rot`, `real-val-small`.
- `slurm/m2_derive.sbatch`: partition `short`, 16 CPUs, 16 GB, 1 hour;
  loads the Python module and the venv as `m1_chain.sh` does, then runs
  `derive_sets.py --workers $SLURM_CPUS_PER_TASK`.
- `tests/test_derived.py`: a made-up 200 × 100 image with one red
  rectangle; after each turn the mapped box covers the red pixels, which
  catches a formula turning the wrong way; four turns give back the
  original; grid boxes land in the right cell; label lines round-trip.

**Steps:**

1. Laptop: `python scripts/derive_sets.py --only val`, then
   `contact_sheet.py --set real-val-rot` and `--set real-val-small`: are
   the boxes on the dates?
2. Commit and push. Cluster: add `GENERATED_DIR` to `.env`, `git pull`,
   `sbatch slurm/m2_derive.sbatch`.

**Check:** `real_rot` 937, `synth_rot` 11,844, `train_synth_clean` 11,844
(11,858 − 14), `real-val-rot` 165 photos and 187 dates, `real-val-small`
41 photos.
**Commits:** `feat: GENERATED_DIR and the derived sets (turned copies, 2×2 grids)`,
then `feat: slurm job for the derived sets`

**Done 2026-10-22.** All from commit `7b3fc0b`, clean tree, seed 0:

| Set | Photos | Dates | Turned 90° / 270° | Worst box error after reading back |
|---|---:|---:|---:|---:|
| `real_val_rot` | 165 | 187 | 75 / 90 | 0.0 px |
| `real_val_small` | 41 | 186 | | 0.002 px |
| `train_synth_clean` | 11,844 | | | (a list) |
| `real_rot` | 937 | 1,057 | 442 / 495 | 0.0 px |
| `synth_rot` | 11,844 | 16,652 | 5,910 / 5,934 | 0.0 px |

- **The boxes are right.** Breaking the formulas on purpose (turning the
  wrong way, mirroring, swapping a grid's rows and columns, dropping
  the centring) fails `tests/test_derived.py` every time. The laptop's
  contact sheets show every turned and gridded box on its date.
- **The sets measure what they should** (`box_stats.py`): every date box
  in `real-val-rot` is tall (0% in `real-val`), and in `real-val-small`
  the median date's short side at 640 px drops from 16.0 to 8.0 px, with
  51.6% under 8 px (0% at 1280 px). The left-over photo is
  `img_00500.jpg`, the largest.
- **The same on both machines:** the validation sets' label files are
  byte-identical on the laptop and the cluster.
- **Checked on the cluster:** every list matches its image and label
  folders, none of the 24,831 listed photos lacks a label file, and none
  of the 14 copies is left in either synthetic list.
- **Cost:** CPU job `72917` took 2.5 minutes on 16 CPUs (`short`, `cn2`).
  The photos take **2.8 GB**, not the 1.5 GB estimated: re-saving at
  quality 95 makes `synth_rot` (2.4 GB) twice the size of the synthetic
  originals. That's fine against 950 GB of quota.

### S3. The M2 recipe and the chain · laptop · *releases GPU job A*

**Goal:** everything stage 1 needs, so job A can be released.

**Code:**

- `detection_eval.best_threshold(m, beta=1.0)`: F-beta instead of F1.
  M1's calls don't change (beta 1).
- `detector.py`:
  - `dataset_yaml(...)` also takes absolute list paths, repeats
    (`train_real*5` lists the file five times) and a chosen `val` list.
    M1's calls write the same file as before (a test).
  - `train(..., keep="best")`: `"last"` returns `last.pt`.
  - `score_suite(checkpoint, imgsz, device) -> dict`, as described in
    [The validation suite](#the-validation-suite). A set that doesn't
    exist yet is marked missing, not skipped silently.
- `m2.py`: `ARMS`, `BUDGET`, `REAL_SHARE`, `real_repeats()`,
  `schedule()`, `RECIPE`, `loader_choice()`, the RAM check,
  `pilot_passes()`, `decide_detector()`, `NOISE`.
- `scripts/train_detector.py`: `--milestone m1|m2` (default `m1`, which
  changes nothing). With `m2`: `--arm <name>` gives the lists, repeats,
  input size and schedule; `--budget-share` (0.1 for the pilot);
  `--epochs` and `--fraction` still override, for smoke and speed tests;
  `--workers`, `--cache`. The run record adds the arm's lists and counts,
  the schedule, the loader settings and the manifests' hashes.
  Ultralytics' output goes to `$CHECKPOINT_DIR/m2/<id>/`.
- `scripts/score_suite.py --run <name>`: writes `results/runs/<run>/suite.json`.
- `scripts/m2_chain.py` and `slurm/m2_chain.sh` (as M1's, calling
  `m2_chain.py`).
- `tests/test_m2_rules.py`: repeats and epochs for every arm (the table
  above), `decide_detector` on made-up numbers (a tie, an ineligible
  winner), `loader_choice` within 10%, a stale claim found with a fake
  `squeue`, task readiness.
- `tests/test_detection_eval.py`: on a small example, F2 picks a lower
  threshold than F1.
- Details fixed while writing it:
  - **The recipe is checked, not assumed.** At train start (after
    `optimizer=auto` would have been resolved) a callback records what
    Ultralytics actually uses: its arguments, the optimiser, the number
    of training images (repeats included) and whether the RAM cache was
    filled. The run stops there if any of it differs from the recipe,
    the schedule, the input size, the seed or the fraction. The loader is
    only recorded: Ultralytics uses no workers on a CPU, on purpose (the
    laptop smoke run's first try stopped on that). At the end it records
    the momentum after warmup.
    (`detector.train(..., keep, callbacks)`, `detector.applied(trainer)`,
    `m2.recipe_problems()`.)
  - **`--epochs` recomputes warmup and mosaic-off** from the epochs
    given, so a 3-epoch speed run keeps mosaic on in epoch 2 (with
    `base`'s 200-epoch schedule, `close_mosaic=20` would turn it off from
    the start).
  - `yolo.split_repeats("train_real*5")` and `m2.mix()`: an arm's lists
    with the real photos' repeats, from the lists' line counts.
    `m2.list_missing()`: a list is usable once its file exists and the
    manifest that made it names it (S6's must also say complete).
  - `detection_eval.pooled()`: several sets' matches as one, for the
    pooled threshold.
  - `score_suite(checkpoint, imgsz, out_dir, device)`: one dataset file
    per set, kept in `out_dir/suite/`. The threshold is stored
    unrounded, for S7 to use exactly (see S7).
  - `src/bestbefore/slurm.py` (new): `squeue`, `sbatch`, the job's time
    left, and the claims, apart from the chain so a test can fake
    `squeue`. `tests/test_slurm.py` holds those tests.
  - `runs.update_run` writes `run.json` atomically (a temporary file,
    then `os.replace`): the two jobs read each other's records, and half
    a file would stop the other job's chain.
  - `scripts/derive_sets.py --only lists`: writes `train_synth_clean`
    without the 2.4 GB of turned copies, merged into the manifest as
    `--only val` is. The laptop's smoke run needs it.
  - `tests/test_detector.py`: M1 unchanged (`SETTINGS`, M1's
    `data.yaml` text, and `train_detector.py`'s m1 path: same run
    record, same calls); Ultralytics keeps a list's repeats.

**Steps:**

1. Laptop smoke: `python scripts/derive_sets.py --only lists` (the
   same 11,844 names as the cluster's list, none of the 14 copies), then
   `python scripts/train_detector.py --milestone m2 --arm
   base --epochs 1 --fraction 0.02 --device cpu --name smoke-laptop`,
   then `python scripts/score_suite.py --run smoke-laptop` (synth-val
   shows as missing).
2. `python scripts/m2_chain.py --dry-run` on the laptop.
3. Commit, push. Cluster: `git pull`; once S2's job has finished,
   `python scripts/m2_chain.py --dry-run` must show stage 1 as ready and
   stage 2 as waiting for the generated data. Then `scontrol release 72914`
   and note its expected start (`squeue --start -j 72914`).

**Check:** the laptop smoke writes `run.json`, `data.yaml`, `last.pt` and
`suite.json`.
**Commits:** `feat: F-beta threshold in the detection evaluator`,
`feat: m2 arms, budget and decision rules`,
`feat: training script runs the m2 recipe and keeps the final weights`,
`feat: validation suite scoring with a pooled F2 threshold`,
`feat: m2 chain, two GPU jobs sharing one work queue`

**Done 2026-10-22.** Code from `95a2261` to `814d825`, 193 tests pass.
Job A (`72914`) was released at 22:24 (step 3); job B (`72915`) stays
held for S6. What was measured:

- **Job A after its release** (`squeue --start`, `scontrol show job`,
  22:25): `PENDING`, reason `Priority` (no longer `JobHeldUser`), and its
  submit time is still 20:41:43. So it kept its place in the queue: the
  risk that a released hold loses it didn't happen. Slurm's estimated
  start is **2026-10-25 22:45** (end 2026-10-28 22:45). That is only when
  the first H100 frees up, and Slurm gives four of mehul's jobs the same
  time. It leaves out the six jobs waiting only on their owners' 2-job
  caps, as S1 found. Ten GPU jobs submitted earlier wait ahead of A (shovik
  3, meera 3, mehul 4). Taking them first come, first served, with each
  user's cap, job A gets about the 11th GPU to free up. If every job runs
  to its time limit (7 days for most), that is about **2026-11-09**. It
  will be earlier by however much those jobs finish early. Jobs submitted
  later queue behind A and B. Slurm's backfill may slip a short one in,
  but only where that doesn't delay them.

  Who gets each H100 as it frees up, in that worst case (first come,
  first served, at most 2 running jobs per user, every job running to its
  time limit):

  | GPU frees up | It goes to |
  |---|---|
  | 2026-10-25 22:45 | shovik's `72861` |
  | 2026-10-26 10:27 | shovik's `72864` (meera's older `72863` waits: meera already runs 2) |
  | 2026-10-29 02:10 | meera's `72863` |
  | 2026-10-29 11:29 | mehul's `72868` (shovik already runs 2) |
  | 2026-11-01 22:45 | shovik's `72867` (a 12-hour job) |
  | 2026-11-02 10:27 | mehul's `72869` |
  | 2026-11-02 10:45 | meera's `72886` |
  | 2026-11-05 02:10 | meera's `72889` |
  | 2026-11-05 11:29 | mehul's `72870` |
  | 2026-11-09 10:27 | mehul's `72888` |
  | **2026-11-09 10:45** | **job A** |

  Job B, released by then, would get the next one, about 2026-11-12.

- **The recipe, on a real trainer.** The laptop smoke run's log says
  `optimizer: MuSGD(lr=0.01, momentum=0.937)`, with no `optimizer=auto`
  line, and its record of what Ultralytics applied matches the recipe and
  schedule: `lr0` 0.01, `momentum` 0.937, `warmup_bias_lr` 0, `patience` 0,
  `val` False, `batch` 16, `fliplr` 0. The first try stopped at train
  start, as the check is meant to: Ultralytics sets `workers` to 0 on a
  CPU. The loader is now recorded, not checked (`3efe889`).
- **Momentum (decision 9's correction).** M1's `n640` checkpoint
  records `momentum: 0.937`. Two CPU runs with 4 warmup batches ended
  warmup at 0.9028 (argument 0.937) and 0.875 (argument 0.9), which is
  0.8 + (momentum − 0.8) × 3/4 both times. So the `momentum` argument,
  not the logged 0.9, sets the momentum training runs at.
- **`val=False`** still writes one `results.csv` row per epoch (3 rows
  for 3 epochs), with the cumulative `time` column.
- **Repeats.** A laptop run on `train_real*5` + `train_synth_clean`,
  stopped before epoch 1, logged `Using 16529 train, 165 val images`
  (5 × 937 + 11,844) from 12,781 distinct photos; its label scan counted
  16,529 photos, 0 corrupt. Stage 1 lists nothing twice, so every M2 run
  checks the count at train start.
- **The laptop's list.** `derive_sets.py --only lists` took 0.3 s:
  11,844 names in the same order as the cluster's list (the same SHA-256
  of the names, `71f49c3a…`), each under its own machine's
  `yolo/images/synth/`, and none of the 14 copies.
- **Laptop smoke** (`smoke-laptop`, CPU): 256 photos for 1 epoch in
  1.7 minutes; `run.json` (finished), `data.yaml`, `last.pt`; then
  `score_suite.py` in 1.0 minute, writing `suite.json` with synth-val
  marked missing. A 1-epoch model's scores mean nothing.
- **The suite on a real model** (M1's `n640`, laptop CPU, validation
  sets only). Pooled F2 threshold 0.182, against the F1 threshold of 0.728
  M1 chose:

  | Set | Dates found | Boxed at any confidence | Precision | mAP@0.5 date |
  |---|---:|---:|---:|---:|
  | `real-val` | 187 / 187 (M1 at F1: 184) | 187 | 0.921 | 0.991 |
  | `real-val-rot` | 0 / 187 | 0 | | 0.000 |
  | `real-val-small` | 167 / 186 | 179 | 0.729 | 0.898 |

  Ultralytics' own recall at the threshold agrees within 1.1 points. The
  hard sets see what M1 missed (no sideways date boxed at all), and F2
  lowers the threshold, as decision 11 intends.
- **The chain's dry run**, on the laptop and on the cluster (at
  `814d825`): smoke and speed runs ready; `base` and `rot` waiting only
  for the loader decision (on the laptop, `rot` also waits for its turned
  copies, which stay on the cluster); stage 2 waiting for `gen50k` and
  `gen10k` (S6); every scoring task waiting for its run. `squeue --me`
  answers as the chain reads it. The cluster's Slurm tracks a job's
  processes by cgroup (`ProctrackType=proctrack/cgroup`), so a training
  run in its own process group still ends with its job; `KillWait` is
  30 s, `JobRequeue` 1.
- **Ultralytics' label cache.** The cache sits beside the first label
  file in sorted order, and every dataset here starts in ExpDate's
  `labels/real-train/`, so they all share `labels/real-train.cache`. Each
  run rebuilds it (3 s for 16,529 photos on the laptop). Ultralytics
  checks the cache's hash and rescans on any mismatch or unreadable file,
  so two jobs at once only cost a rescan.
- **A 2% smoke run trains on real photos only.** With `--fraction`,
  Ultralytics keeps the first round(n × fraction) photos of the *sorted*
  list (`data/base.py`, `get_img_files`). ExpDate's `real-train` paths
  sort before `synth` on both machines, so `m2-smoke`'s 256 photos are
  all real. That's fine for a test of the plumbing, and only smoke runs
  use a fraction (the pilot shortens its epochs instead).
- **The mAP comes from batches grouped by shape.** `suite.json`'s mAP,
  the decision rule's measure, comes from Ultralytics' `model.val()`.
  That call sets `rect=True` by default (`engine/model.py`), so it pads
  photos less than our own predictions do, exactly as for M1's mAP. Only
  our matching, the threshold and the recall use `rect=False`. mAP needs
  no threshold, and every arm is measured the same way, so the rule
  stays fair. But a set's mAP and its recall come from slightly different
  predictions.
- **The RAM cache, in detail.** Ultralytics caches every *listed* photo
  separately, so a photo listed five times takes five times the memory;
  `m2.ram_check` scales its 30-photo sample to the whole list for that
  reason. Ultralytics' own check (`check_cache_ram`) also wants twice its
  estimate free on the node. When the node is that busy, it trains
  without the cache and only warns in the log. Each run's record says
  whether the cache was really filled (`applied.ram_cache`).
- **What `val=False` leaves behind.** Ultralytics still writes `best.pt`
  every epoch: with no validation, the epoch's score and the best score
  are both empty, and it treats them as equal. At the end `best.pt` is
  the same as `last.pt`. It also validates twice at the end, after the
  last epoch and again when it checks `best.pt`, which takes seconds on
  a GPU. Harmless: M2's model is `last.pt`.

### S4. Generator, part 1: fonts, text and rendering · laptop

**Goal:** any block of text drawn in any of the four styles, with an
exact box per token.

**Code:**

- `pyproject.toml`: a `synth` extra with `fonttools`; OpenCV comes from
  the `train` extra (Ultralytics), so generation runs in the training
  environment. `runs.PACKAGES` adds `opencv-python` and `fonttools`.
- `synth/fonts.py` and `scripts/fetch_fonts.py`: the font table (family,
  file, licence folder, SHA-256, style, split), downloaded from the
  Google Fonts repository at a pinned commit into `$GENERATED_DIR/fonts/`,
  hashes checked, and every character of the text spec checked in each
  font's character map with `fontTools`.
- `synth/text.py`: the formats, tokens and block kinds above.
- `synth/render.py`: layout from font metrics (letter spacing, line
  spacing 1.2 to 1.6), the four styles, dotify, 4× rendering, one mask
  per token.
- `scripts/render_sheet.py`: a sheet of rendered blocks on plain grey,
  every style × format family, with each token's box drawn. Nothing from
  ExpDate is on it.
- `tests/test_synth_text.py`: every format turns a known date into the
  right string, and back with a format-specific pattern; ordinal suffixes
  (`1st`, `2nd`, `3rd`, `4th`, `11th`, `12th`, `13th`, `21st`, `22nd`,
  `23rd`, `31st`); month-only formats drop the day; a pair's expiry
  falls 6 to 36 months after its mfg date; sampled shares within 3
  points of the spec over 10,000 blocks.
- `tests/test_synth_render.py`: every box holds all of its token's ink
  and touches it on all four sides (±1 px); dotify draws dots on a
  character and none on a blank; same seed, same pixels.
- Details fixed while writing it:
  - **Text before fonts in the commits** (the plan listed fonts first):
    the font check needs the characters the text can print
    (`text.CHARSET`), so the text commit comes first and every commit
    runs on its own.
  - **`synth/spec.py` begins in S4**, with `TextSpec` and `StyleSpec`:
    the shares S4 uses. S5 adds the rest, `GenSpec` and its hash. Every
    number has one home from the start.
  - **`Token.space_before`** (default `True`): a range prints
    `05/2025-04/2027` with no spaces, as two date tokens and a dash.
  - **Ink is alpha ≥ 0.25** (`render.INK`, the one definition): at least a
    quarter of a pixel covered. A faint fringe doesn't stretch a box, and
    the thin strokes of small print still count. It is measured on the
    drawn alpha, before S5 picks the ink's colour and opacity.
  - **Each token is a sprite:** its own ink, styled, on a patch of the
    block. Sprites sit on the 4× grid (positions and sizes multiples of
    4), so shrinking a sprite gives exactly the pixels that shrinking the
    whole block would, and a box is the tight rectangle around its
    sprite's ink at any size.
  - **Size is the digits' height:** `render(..., size)` takes the height
    of the digits in final pixels, measured per face as the median top
    and bottom of the ten digits (Merriweather's `6` and `9` stand out
    from the rest), so a date is the same size in every font.
  - **Basic layout, no shaping:** glyph positions don't depend on whether
    a machine's Pillow has libraqm. No kerning; coding printers don't
    kern either. Pillow has no letter spacing, so a token is stamped
    glyph by glyph from bitmaps cached per block; a test compares it with
    Pillow drawing the whole string.
  - **Left open by the plan, fixed by rule** (in `spec.py`; nothing looked
    at the store photos):
    - the case share applies to month words and ordinal suffixes
      (`4TH DECEMBER`, `4th December`, `4th december`); the `due`,
      `prod` and code words print as listed;
    - numbers are zero-padded (`DD` is `04`), ordinals never (`4th`);
    - both lines of a pair carry their word (`MFG`, `EXP`): without them
      the two dates can't be told apart;
    - a panel's 1 to 3 extra lines (uniform) are each a code or a
      distractor, half each, put anywhere among the lines; the pair keeps
      its order;
    - a range has an expiry word on 70% of lines, as a single date; its
      two dates record their own format (`MM/YYYY`), the block's kind
      says it was a range;
    - a relative block's shelf life is 6, 9, 12, 18, 24 or 36 months, its
      mfg line first 80% of the time, as a pair's;
    - every date is any real day of 2018 to 2035, all equally likely; a
      pair's mfg date is drawn only up to where its expiry still falls
      in 2035;
    - solid and label text is bold half the time; dotify and emboss
      always use the bold instance (dotify as the plan says, emboss so
      the relief has room);
    - letter spacing 0 to 0.12 em after every character; every line
      starts at the same left edge, as a coding printer prints;
    - label: the sticker's margin 0.3 to 0.6 em, its corners rounded 0 to
      0.3 em, white or cream;
    - embossed: the relief is the text blurred by 0.02 to 0.05 em, lit
      from any direction, raised or pressed half each, its steepest
      edge at alpha 0.5 to 0.9.

**Check by eye:** the render sheet. Month words legible, dot-matrix that
looks printed, boxes hugging the ink.
**Commits:** `feat: date strings and text blocks for the generator`,
`feat: font list and fetch script with hashes`,
`feat: text renderer: solid, dot-matrix, embossed and label styles`

**Done 2026-10-23.** Code from `757149d` to `846410a`, the owner's two
decisions included (`fa8fe86`, `846410a`); 329 tests pass (136 new:
`test_synth_text.py` 70, `test_synth_fonts.py` 23, `test_synth_render.py`
43), and each commit's tests pass in a checkout of that commit alone.
**(changed)** The font tests have their own file,
`tests/test_synth_fonts.py`, so each of the three modules has one. The
render sheet, drawn after the decisions, is
`results/runs/20261023-134925-render-sheet/sheet.png` (seed 0; drawn
again, it is byte-identical). What was found:

- **Fonts.** 24 files, 15.6 MB, from google/fonts at `e7db6ca` (main on
  2026-10-23). Each download matched the git blob hash GitHub lists for
  its path; the SHA-256s are in `fonts.py`. On the laptop
  `fetch_fonts.py` fetched two of the files itself and checked all 24:
  hash, the 67 characters the text can print (every face has all of
  them), axes and licence.
  - **All 20 families are SIL OFL**, in the repository's `ofl/` folder:
    Roboto, Roboto Condensed and Roboto Mono, once Apache 2.0, have moved
    there. Roboto Condensed's own name table still says Apache 2.0;
    either is allowed.
  - **Four variable fonts default to lighter than regular:** Montserrat
    Thin (100), Source Sans 3 and Source Code Pro ExtraLight (200),
    Merriweather Light (300). Loaded without their axes set, they would
    draw hairline dates. Every instance names all its axes (`wght` 400 or
    700, `wdth` 100, Merriweather's `opsz` 18, its default); a test
    checks that Montserrat's regular draws over 1.5 times the ink of its
    default.
  - VT323 and Share Tech Mono have no bold. They draw regular wherever
    bold is asked, and the layer's record says so.
  - A loaded face at a new size costs 0.03 to 0.07 ms (FreeType reads the
    file lazily), so faces are cached per size, and each face's axis
    order and digit height once.
  - On the laptop's connection the two largest files (Merriweather
    4.6 MB, Noto Serif 1.9 MB) took over a minute each. `fetch_fonts.py`
    waits up to 60 s between reads, not for a whole file, and moves a
    file into place only once it is complete.
- **Text.** Over 10,000 blocks every share is within 3 points of the
  spec, the plan's and those fixed in S4 (a test; the range shares over
  10,000 ranges).
- **Boxes come from the ink, checked another way.** Each box is made from
  its token's own shrunk sprite; the tests find the block's ink a second
  way, all sprites on one 4× canvas shrunk with a plain numpy mean. In
  every style, at 6 to 40 px, over 160 random blocks and 60 lone tokens,
  every box holds all of its token's ink and touches it on all four sides
  within 1 px, and no ink lies outside every box. No sprite has ink on its
  edge, so nothing is cut off.
- **Size.** `size` is the digits' height: `2031` comes out within −1 to
  +2 px of 8, 20 and 45 px in every training font (a test). Measuring the
  ten digits together instead made Merriweather's dates about 8% too
  small: its `6` rises above the other digits and its `9` drops below the
  baseline.
- **The tests catch what they should.** 20 deliberate bugs, one at a
  time: 9 in the text (`11st`, no day clamp, unpadded days, month-only
  dates keeping a day, a pair running past 2035, month words at 40%, mfg
  always first, a spaced range dash, `Month` printed as `MON`) and 11 in
  the renderer (sprites off the 4× grid, a shrunk sprite 1 px off, boxes
  from any alpha instead of `INK`, an inclusive box end, a dot kernel cut
  at its radius, a relief margin of 1 px and of 2 sigma, dots without
  soft edges, dot-matrix left undotted, variable axes not set, the
  digits' height over all ten). All are caught. Two first got through,
  the cut kernel and the 1 px margin, because OpenCV's blur reflects at
  an image's border. Dots and relief now blur with a zero border (outside
  a sprite is flat surface), and two new tests catch both.
- **By eye, the render sheet** (each style by format family, a normal size
  over small print shown 3×): solid, label and embossed text looks
  printed, month words are legible at both sizes in those styles, and the
  boxes hug the ink, the light and shade of embossed text included.
  Dot-matrix at 7 and 9 rows looks like a coding printer next to ExpDate
  validation dates (`contact_sheet.py --set real-val --n 80 --seed 1`):
  distinct round dots, mostly dark, some faint. Oswald, condensed and
  bold, stays hard to read at 7 rows.
- **Dot-matrix at 5 rows garbles** (`2` reads as `Z`, `1` as `!`, Oswald's
  `EXP` as `#KP`). Measured in `experiments/m2-dot-rows/`: at 5 rows a
  bold stem is about one cell wide (median 0.99, at the edge of what the
  40% rule keeps), 5 rows is too coarse for a TrueType glyph's curves,
  and RapidOCR reads 1 of 160 dates at 5 rows against 13 at 7 and 41 at
  9 (155 when drawn solid). The plan's reason for its rows names 7 and 9
  ("5×7 and 7×9 are printer standards"). **Decided 2026-10-23
  (owner): 5 rows dropped**, so `dot_rows` is `(7, 9)`.
- **Dots lighten as they blur, as the plan's ranges make them.** A dot's
  darkest point is 1 − exp(−r²/2σ²): from 0.31 (radius 0.30, blur 0.35)
  to 0.99 (radius 0.48, blur 0.15) of full ink. Kept as the plan says:
  spread ink is lighter, and faint dot-matrix is among the validation
  dates too.
- **ExpDate's other labels**, seen by eye on 24 crops each of `code`, `due`
  and `prod` boxes from real-train and from the synthetic set (seed 0;
  counts not kept): a `code` box holds a time printed after a date
  (`10:13`, `22:54`) or a short lot code (`L20640`, `A1`), never a word
  like LOT; a `due` or `prod` box holds the key word only (`EXP`, `PROD`,
  `BEFORE` of `BEST BEFORE`, `BY` of `BEST BY`), sometimes with its
  colon. The plan had times as distractors with no box, the opposite of
  ExpDate's photos, which are half of what every arm sees. **Decided
  2026-10-23 (owner): generated times are `code`**, as in ExpDate.
  Phrases like `Best Before` keep one `due` box, as the plan says; M2
  scores dates only.
- **Codes and times print on lines of their own**, never right after a
  date on its line (`EXP 11/2027 14:32`): the plan gives no share for
  that, so none was invented. A date box stopping before a time on the
  same line is therefore taught by ExpDate's photos only (Later).
- **Speed**, on one CPU (OpenCV's own threads off, as in S6's workers):
  1,000 blocks drawn as the spec draws them, print heights from the
  plan's size bands (`render_sheet.py --time 1000 --long-side N`):

  | Photo's long side | Mean per block | Median | 95th percentile | Slowest | Dot-matrix mean |
  |---|---:|---:|---:|---:|---:|
  | 1,600 px | 10.7 ms | 4.7 ms | 44.9 ms | 146 ms | 20.2 ms |
  | 1,000 px | 5.2 ms | 3.2 ms | 17.2 ms | 41 ms | 8.7 ms |

  At 1.4 blocks a photo, that's at most about 15 ms of S6's 0.2 s per
  photo. Large dot-matrix dates are the slow tail: their dots are drawn at
  4× with kernels up to 159 px wide (`filter2D`). Measuring each cell's
  coverage with `cv2.integral` instead of numpy's `cumsum` saved 15%;
  dropping 5 rows, whose dots were the largest, another 12% of
  dot-matrix's time. No boxed token lost all its ink at its final size
  (3,265 of 3,265). Measured with nothing else running: a run beside the
  dot-rows experiment came out about 40% slower.
- **A slip:** looking for real dates to compare with, I opened
  `docs/assets/expdate_dates.jpg` before noticing it is made from the test
  split. Nothing was designed from it; the comparison used validation
  photos only.
- **Not checked:** that the cluster's Pillow and FreeType draw the same
  pixels as the laptop's (Pillow 12.3.0, FreeType 2.14.3; see S6),
  `fetch_fonts.py` on the cluster's login node (S6), and how a block looks
  turned, on a real surface and through a camera (S5).
- **For S5:** `render.render()` gives the block at 4× (a `Layer`, one
  sprite per token in `Block.tokens` order): warp the sprites at 4×, then
  `render.shrink()`, then `render.boxes()`, with `INK` the one definition
  of ink. Training text takes its font from `fonts.random_family(rng,
  "train")`, synth-val's from `"held-out"` (S6): the held-out test checks
  that function, so it must be the one used. `size` is the digits' height in final pixels: the print height
  times the photo's long side. A boxed token whose ink is gone at its
  final size gets no box (`None`); none did here, but S5 must redraw or
  skip such a block rather than write a date without its box. The ink's
  colour and opacity are S5's to choose: the boxes measure the drawn
  alpha. A label's text is black on its sticker (`params["label"]`), and
  embossed ink is white where lit, black in shade (`render.tone`).

### S5. Generator, part 2: geometry, composing, camera · laptop

**Goal:** complete generated photos with labels, and a 500-photo sample
that passes a look check.

**Code:**

- `synth/warp.py`, `synth/compose.py`, `synth/camera.py`, as described
  above.
- `synth/spec.py`: `GenSpec` with the training shares, and its hash.
- `synth/make.py`: `make_one(i, spec, pool, fonts, set_seed)` returns the
  image, the boxes and the sidecar line; `write_one()` saves all three.
- `scripts/generate.py --set gen-sample --count 500 --workers 4` (the
  scale-out comes in S6).
- `sets.py`: `gen-sample`, read back through `derived.load_yolo_set`.
- `tests/test_synth_warp.py`: a quarter turn maps boxes exactly; after a
  tilt, perspective, cylinder or bend, each box still holds all of its
  token's ink.
- `tests/test_synth_compose.py`: a placed block never overlaps an
  existing box; every box lies inside the photo; YOLO lines round-trip;
  the same `i` gives the same JPEG bytes.
- Details fixed while writing it:
  - **Warped sprite by sprite.** Each sprite is resampled onto its own
    new patch, big enough for all of its warped ink: that is the plan's
    "enlarged canvas", per sprite, so no canvas the size of the whole
    block is made. The patches go back onto the 4× grid
    (`render.aligned`, `render.assemble`, made public from S4's
    `_aligned` and `_placed`), so a box is still the tight rectangle
    around its token's shrunk ink. The order is the one a pack is
    printed, turned and photographed in: the surface (cylinder or bend),
    then the exact quarter turn, then the angle left over and the
    perspective as one homography, so one resampling.
  - **`make_one(i, spec, pool, set_seed)`**: the font split and the
    background lists are fields of `GenSpec` (`fonts`, `backgrounds`), so
    the spec's hash covers them and synth-val's overrides (S6) set them
    with the rest. They are the plan's separate `fonts` argument.
  - **Left open by the plan, fixed by rule** (in `spec.py`; nothing looked
    at the store photos):
    - cylinder: the block's width wraps 40 to 100° of a can's round, both
      ends within 70° of facing the camera (so an end is squeezed to no
      less than cos 70° = 0.34 of its width), seen square on;
    - bend: the lines follow circles round one centre, below the block
      (arching up, like the top edge of a cap) or above it, half each;
      the middle line covers 20 to 70° of its circle, whose radius is at
      least the block's height so no line folds;
    - perspective: the block's plane turned 10 to 30° about any axis in
      it, seen from 2 to 5 block diagonals: its near side up to about
      1.3× its far side;
    - inks (RGB): black (24, 24, 27), dark blue (30, 45, 110), brown
      (90, 55, 30), dark red (120, 25, 32); white (246, 246, 242), cream
      (238, 228, 196), silver (196, 199, 205), yellow (242, 208, 64). A
      colourful ink is any hue at saturation 0.6 to 1.0, value 0.35 to 0.7
      as dark ink and 0.75 to 1.0 as light ink;
    - a surface takes dark ink when its mean luminance (Rec. 601, 0 to 1)
      under the block is at least 0.5;
    - low contrast's "8 to 15% apart" is the luminance gap, 0 to 1, as
      blended at the ink's opacity;
    - ink defects: density up to 40% lighter in places, varying about a
      character apart; a spread of σ 0 to 0.4 px on solid and dot-matrix
      text (a label's thermal print stays crisp); a scratch on 10% of
      inked blocks, 0.5 to 1 px wide and a digit long, through one boxed
      token; none on embossed text, which has no ink. They change the
      drawn ink at 4×, so the boxes, made after, include them;
    - the surface's local brightness: the light falling on it, estimated
      as the luminance's brightest within 5% of the long side, blurred
      over 2%; light ink, a label's sticker and an embossed highlight
      darken with it, down to 0.6 (fixed after the look check: see the
      record);
    - glare: a Gaussian ellipse whose long radius is 5 to 25% of the short
      side (σ half of it), its short radius 0.4 to 1.0 of the long one,
      raising the photo towards white by 0.4 to 0.9 at its centre; "near a
      block" is a centre inside one;
    - uneven light: brightness up and down by 10 to 25%, half linear
      (along any direction, across the whole photo), half radial (from a
      point to the corner farthest from it);
    - dim light brings noise: every dim photo is noisy, so noise is on
      55% of photos, not 50%;
    - the camera's order is the light's: uneven and dim light, glare (the
      sensor saturates there), defocus, motion, noise, colour cast; the
      JPEG save is last;
    - a block whose boxed token loses all its ink is drawn again, 3 draws
      in all, then skipped and recorded.
  - **Backgrounds are refused, not trusted:** `compose.forbidden` stops
    a list holding a test photo, one of the 14 copies, or a validation
    photo (except the `val` list itself, synth-val's in S6). Shrinking
    uses libjpeg's own scaling (`Image.draft`, 1/2 to 1/8) and then PIL's
    BOX filter, which is the area filter: about 30 ms for the largest
    synthetic background, against 180 ms for OpenCV's area resize.
  - **The sidecar** (`$GENERATED_DIR/m2/gen/sidecars/<list>.jsonl`, one
    line per photo, in photo order): `image`, `i`, `seed`, `size`; the
    `background` (list, image, size, its boxes); per block its kind,
    style, font, weight, size band, digits' height in pixels and as a
    print height, whether it shrank, its redraws, the render's own
    record, geometry, defects, ink and place; per token its text, class
    and box (photo pixels, ends exclusive) and, for dates, the role,
    format and parts; the skipped blocks and why; the camera effects; the
    JPEG quality. The label file is built from the sidecar alone
    (`make.label_text`): every boxed token, block by block, then the
    background's boxes. So S6's check can rebuild each label file from
    its sidecar line and compare them byte for byte.
  - **Where it goes:** `$GENERATED_DIR/m2/gen/images/<list>/` and
    `gen/labels/<list>/` (`000000.jpg` on), the list `lists/gen_sample.txt`,
    and `manifests/gen-sample.json` with the counts, the shares measured
    against the spec, the spec and its hash, the font and code hashes and
    the timing. The 500 photos are built on ExpDate's, so they stay in
    `data/`, never committed.
  - **Month words are counted from the sidecar.** YOLO label files carry
    no text, so `box_stats.py` can't tell a month word; `generate.py`
    prints every share the spec sets against what the photos show.
  - **`tests/test_synth_camera.py`** is new: the camera module has its own
    tests, as each module does since S4.

**Look check** (written down in this plan when done):

- `contact_sheet.py --set gen-sample --n 50`: boxes on all drawn text
  that should have one, no box on anything else, nothing cut off;
- `box_stats.py gen-sample`: shares of tall boxes, month words, small
  print and dates per photo, against the spec (not against the store
  photos);
- the date crops, side by side with real ExpDate dates: does anything
  look obviously pasted?

**Commits:** `feat: geometry for text layers (turn, tilt, perspective, curve)`,
`feat: compose generated dates onto ExpDate backgrounds`,
`feat: camera effects for generated photos`

**Done 2026-10-23.** Code from `682ea21` to `d4de541`, the owner's
decision on faint ink included (`d4de541`); 434 tests pass (105 new:
`test_synth_warp.py` 67, `test_synth_compose.py` 26,
`test_synth_camera.py` 12), and each commit's tests pass in a checkout of
that commit alone. The sample looked at, `gen-sample`: 500 photos from
`edfe264` (clean tree), seed 3, in `$GENERATED_DIR/m2/gen/` with
`manifests/gen-sample.json` (run `20261023-201420-m2-generate-gen-sample`;
contact sheet `results/runs/20261023-201527-contact-gen-sample/`). Made
again after the decisions from `d4de541` (clean tree; run
`20261023-203147-m2-generate-gen-sample`, contact sheet
`results/runs/20261023-203225-contact-gen-sample/`), it is the same but
for 45 photos ([after the decisions](#after-the-decisions), the last
finding). The owner decided on its two findings the same day (below).
What was found:

- **The sample.** 701 blocks placed; 6 skipped for want of a free place
  (0.8%), 17 placed after shrinking to 80%, none drawn again for lost
  ink. 1,129 generated dates, 2.26 a photo (the spec gives 1.4 blocks ×
  1.6 dates = 2.24), beside the backgrounds' own 641. Boxes: 1,770 date,
  939 due, 494 prod, 412 code. The JPEGs take 175 kB a photo and the
  sidecar 1.6 kB, so S6's 50,000 photos come to about 8.7 GB (the plan
  allowed 12.5 GB). Backgrounds to draw from: 930 real and 7,255
  synthetic, 711 and 3,143 of them for small print, as the plan counted.
- **Every share, as drawn** (`generate.py`'s table; "drawn" counts the
  skipped blocks too, geometry and ink the placed ones):

  | Share | Spec | Sample | n |
  |---|---:|---:|---:|
  | photos with 2 blocks | 40% | 41.4% | 500 |
  | background real / synthetic | 50% / 50% | 47.8% / 52.2% | 500 |
  | kind: single / pair / panel / range / relative | 35 / 35 / 20 / 5 / 5% | 34.4 / 37.3 / 19.1 / 4.5 / 4.7% | 707 |
  | style: solid / dot-matrix / label / embossed | 40 / 35 / 15 / 10% | 42.7 / 35.5 / 13.3 / 8.5% | 707 |
  | size: normal / small | 70 / 30% | 70.6 / 29.4% | 707 |
  | upright / tilted / sideways | 55 / 15 / 30% | 55.2 / 16.7 / 28.1% | 701 |
  | flat / cylinder / bend | 75 / 15 / 10% | 74.0 / 16.6 / 9.4% | 701 |
  | perspective | 40% | 38.7% | 701 |
  | colourful / low-contrast ink (solid, dot-matrix) | 15 / 20% | 13.2 / 20.3% | 547 |
  | a scratch (inked blocks) | 10% | 9.5% | 641 |
  | month as a word (dates outside ranges) | 45% | 46.8% | 1,065 |
  | full month name (of month words) | 50% | 49.4% | 498 |
  | a day printed: numeric / month-word dates | 70 / 40% | 73.4 / 39.2% | 567 / 498 |
  | an ordinal (month words with a day) | 50% | 59.5% | 195 |
  | uneven / dim / glare / defocus / motion / cast | 30 / 10 / 15 / 40 / 10 / 30% | 34.6 / 10.6 / 16.0 / 41.2 / 11.0 / 29.6% | 500 |
  | noise (with every dim photo) | 55% | 55.8% | 500 |

  Three are more than 3 points off: ordinals (+9.5, of 195), uneven light
  (+4.6) and a day on numeric dates (+3.4, where the two dates of a pair
  share one format). That is 2.6, 2.2 and under 2 standard errors, and
  the tests hold each within 3 points over 10,000 draws: noise in 500
  photos. S6's check measures them on 50,000.
- **Box stats** (`box_stats.py gen-sample real-val`): 17.9% of all date
  boxes are tall (real-val 0%). The backgrounds' own dates are almost
  never tall, so that is about 28% of the generated dates, as many as the
  blocks drawn sideways (28.1%; spec 30%). Date box area, p10 / median /
  p90: 0.12 / 0.55 / 2.21% of the photo (real-val 0.29 / 0.45 / 0.95%).
  83% of the photos show 3 or more dates (real-val: 87% show one): 2.26
  generated and 1.28 of the background's own. That follows from 1 or 2
  blocks with pairs and panels, as designed.
- **A box is taller than its digits.** 23.9% of the generated dates have
  digits under 8 px at 640 px input (the bands give 30% × 80% = 24%), but
  only 11.5% of their boxes have a short side under 8 px (7.9% of all date
  boxes). An upright rectangle round a date is 1.3 times its digits'
  height when upright (±5° across a long date, ordinals, dots), 1.5
  times sideways and 2.8 times tilted. The store's small-print rule
  measures the box, so generated small print, measured as the store's
  is, comes out somewhat bigger than its digits.
- **The same bytes however the work is split.** One worker and four
  write the same 1,001 files (500 JPEGs, 500 label files, the sidecar),
  and so did runs before and after a refactor of `make.py`. Every label
  file equals the one rebuilt from its sidecar line.
- **Speed, one CPU** (the laptop's M2, OpenCV's threads off, other
  programs open): **54 ms a photo** on average, median 45, 95th
  percentile 123, slowest 318. By stage: drawing the blocks (render,
  warp, defects, shrink, boxes) 17.4 ms, camera 14.2, decoding and
  shrinking the background 7.2, JPEG 6.5, blending 4.3, reading the
  surface 3.9, writing 0.4, placing 0.3. Loading the 8,185 backgrounds'
  sizes and labels takes 3 s, once per run. Four workers made the 500 in
  11.3 s (78 ms a photo each: they share the laptop's mixed cores). So a
  photo takes about a quarter of S6's 0.2 s budget. The slow tail is
  large dot-matrix blocks and bends at 1,600 px: a bend's map costs 19 ms
  a block, after computing it in float32 on a row and a column (35 ms
  before). Noise over the whole photo costs 25 ms when it is drawn. A
  first timing with more running on the laptop gave 67 ms.
- **The tests catch what they should.** 31 deliberate bugs, one at a
  time. 29 are caught: quarter turns swapped or misplaced, a negative
  margin round a patch, patches off the grid, a clockwise angle, bends upside down, bounds from a curved
  patch's corners only, a cylinder's inverse that isn't its forward
  map's, an embossed tone resampled without its alpha, no perspective, no
  margin round a placed block, a block running off the photo, the
  plainest never preferred, validation backgrounds allowed, no
  shrinking, dark and light ink swapped, low contrast ignoring opacity,
  light ink ignoring shadows, dark ink laid over, ink spread with no room,
  no uneven density, no scratch, small print on any background, the
  background's labels first, a date kept without its box, noise from
  global random state, dim light without noise, glare never near a block,
  a radial ramp inverted. The other two moved a patch's outline 4 px
  inward, which the patch's slack (1 px beyond its outer pixels, a 2 px
  margin) and every sprite's blank border absorb, so no ink was lost;
  moved 7 px, both are caught. **Six first got through:** checking that a
  warped patch's edges are blank proves nothing, because the patches are
  padded back onto the grid afterwards (S4's lesson about borders,
  again). Each warp step is now also run with plenty of room round every
  patch and must keep the same ink, as S4's relief test does; and ink
  spread from 1 px inside its patch must keep all of it.
- **By eye: the boxes.** On the contact sheet and, for 10 photos, every
  block at full size with the sidecar's text beside it: every date, due,
  prod and code token has its box, tight on its warped ink, and no
  distractor has one (`Net Wt. 18.7 kg`, `Lic. No. …`, `MRP Rs. …`,
  `(Incl. of all taxes)`, `24 months from Mfg.`). Nothing is cut off. Two
  boxes looked missing on the sheet: grey `code` boxes on grey stickers,
  there at full size. ExpDate's synthetic backgrounds bring their own
  pasted dark polygons and their own text (an impossible `2024/11/31`, a
  time left without a box), which M1 trained on too.
- **Changed after the look check: the light on a sticker.** The first
  estimate of the surface's local brightness, its luminance blurred over
  2% of the long side and darkening down to 0.4, printed the background
  onto labels: a can lid's dark rings and an ExpDate polygon showed
  through white stickers, an obvious sign of pasting. A photo can't tell
  a shadow from dark print, but light varies slowly and print has edges:
  the light is now the luminance's brightest within 5% of the long side,
  blurred over 2%, darkening ink and stickers down to 0.6 at most. Seen
  again on the same photos, the ringed sticker is plain; over the
  polygon, which is wider than 5%, a soft shade of up to 40% remains,
  like a shadow. A test checks that print narrower than the window isn't
  taken for shadow and a wide shadow still is. These are numbers S5
  fixed, not the plan's shares.
- **For the owner (1): blocks off the pack.** On the 50 photos of the
  sheet, with each generated block outlined, 21 of 72 blocks lie mostly
  off the pack: on hands, floors, tables, shelves and walls, mostly near
  the photo's edges. **(corrected 2026-10-24, S7)** First recorded as 20;
  recounted from the labels, now in `experiments/m2-generated-look/`, and
  the edge margin's counts below with them. The plainest of 20 free places, taken 70% of the
  time, is often not the pack: a hand or an out-of-focus shelf has a lower
  gradient than printed packaging. So crisp text lands on blurred
  surfaces, a sign of pasting a model could learn instead of the date.
  **Decided 2026-10-23 (owner): place blocks near the background's
  labelled dates, which are printed on the pack. Checked before writing
  it, on the same 72 blocks, and not applied:** nearness to the dates
  doesn't tell pack from not-pack in these photos. Dates are often
  printed near a pack's edge, a hand or the floor just beyond, while much
  of the pack lies far from them. Of the blocks whose centre is within
  0.2 of the long side of the dates' boxes, 7 of 25 are off the pack (28%,
  about as of all 72); within 0.15, 4 of 15. Three other signals, measured
  the same way, are weak too: distance from the photo's edges (a centre at
  least 0.15 of the short side in would keep 41 of the 51 blocks on the
  pack and 10 of the 21 off it, so about 20% off instead of 29%), colour
  like the pack round the dates (AUC 0.64, against 0.5 for chance) and
  the surface's detail. (The code for nearness, colour and detail wasn't
  kept, and these three numbers can't be rebuilt from the record's
  wording; the experiment's own reading of nearness gives 6 of 22 off
  within 0.2, 27%, the same conclusion.) So the plan's rule stands, and the choice is back
  with the owner: keep it, with a mask of the pack as a Later item, or
  keep blocks off the photo's edges. **Decided 2026-10-23 (owner): keep
  the plan's placement**, and a mask of the pack goes to Later. An edge
  margin would only trim the off-pack share (29% to about 20%), at the
  cost of one on-pack place in five and of every generated date near a
  photo's edge. Off-pack blocks keep their right boxes, so they teach
  nothing wrong; at worst they are easy examples. If synth-val scores
  well above the real hard sets, the generated look is the suspect, and
  the mask is the fix.
- **For the owner (2): faint dates.** The same measure on generated and
  real dates, the contrast inside each date box (Otsu's split of its
  luminance: the bright half's mean minus the dark half's, 0 to 255):

  | Dates | n | median | p10 | under 20 | under 30 |
  |---|---:|---:|---:|---:|---:|
  | generated (gen-sample) | 1,129 | 60 | 21 | 9.2% | 17.4% |
  | real (`real-val`) | 187 | 122 | 68 | 1.1% | 3.7% |

  Low-contrast ink lands where the plan puts it (medians 31 to 36: 8 to
  15% of 255), but stacked with faint dots, uneven density and opacity, a
  third of it falls under 20 (solid 35%, dot-matrix 32%), next to 3% of
  solid and 9% of dot-matrix dates without it. So about 1 generated date
  in 11 is boxed round almost nothing visible, against 1 in 90 real ones.
  **Decided 2026-10-23 (owner): a fresh ink for any boxed token whose ink
  barely changes the photo**, keeping every share: the rule in
  [Placement and blending](#placement-and-blending-synthcomposepy).
  Measured on the same 500 photos in the record after the decisions,
  below.
- <a id="after-the-decisions"></a>**After the decisions: the floor on faint
  ink, on the same 500 photos** (`d4de541`; the same seed, so the same
  backgrounds, and each first ink drawn as before):
  - **What it did.** 41 placed blocks got a fresh ink (35 a second ink,
    6 a third) and 4 were skipped as still too faint (3 dot-matrix, 1
    solid), so 697 blocks are placed, against 701. Every placed block's
    faintest boxed token now changes the photo by at least 0.0406. 45
    JPEGs changed (and 12 label files, where a block was skipped or the
    random draws after a fresh ink placed one differently); the other
    455 photos are byte for byte the same.
  - **The shares still hold:** over every ink drawn, low contrast is
    20.3% and colourful 14.3% (the spec's 20 and 15%; 602 inks). As
    placed, low contrast falls to 14.5% of solid and dot-matrix blocks:
    the floor takes off the faintest of them, as decided. 38 of the 47
    inks replaced were low contrast, 4 colourful.
  - **The look check's measure moved less:**

    | Dates | n | median | p10 | under 20 | under 30 |
    |---|---:|---:|---:|---:|---:|
    | generated, before | 1,129 | 60 | 21 | 9.2% | 17.4% |
    | generated, after | 1,123 | 59 | 22 | 7.9% | 16.8% |
    | real (`real-val`) | 187 | 122 | 68 | 1.1% | 3.7% |

    The floor (0.04, about 10 levels, before the camera) sits below the
    measure's line of 20 levels, and the plan's own low contrast is 8 to
    15%, about 20 to 38 levels, before opacity, density, blur and noise.
    Of the 89 dates still under 20, about half are low-contrast ink and
    a third full-ink dot-matrix, mostly small or blurred. By eye (36 of
    them cropped) nearly all are faint but readable (`30-08-2030`,
    `DEC 2024`, `26 12 2026`, `APR-2028`); a few dark ones show by
    their colour (blue on navy), which a luminance measure can't see. So
    the floor took off what was really invisible, and the rest of the
    gap to real dates is the spec's own: its low-contrast share and gap,
    and dots as faint as S4 drew them. Narrowing that would mean
    changing the plan's shares, which nobody has decided.
  - **Its tests catch what they should:** 5 deliberate bugs, all caught
    (the floor ignored, a faint ink left on the photo, a faint block kept
    as placed, the change not weighted by alpha, the change measured in
    luminance alone).
  - **The sidecar** now records, per placed block, the inks it replaced
    (`faint_inks`) and how much its faintest boxed token shows (`shown`),
    and for a block skipped as too faint its inks, so S6's check can
    measure the ink shares over every ink drawn.
  - **Cost:** 56.6 ms a photo on one CPU (median 47, 95th percentile
    128); blending, now with the check, takes 5.2 ms, against 4.3 before.
- **Not checked:** that the cluster draws the same pixels (Pillow,
  FreeType, libjpeg and OpenCV builds; S6 compares the render sheet, and
  can compare a few generated photos too); the speed on the cluster's
  CPUs (S6's step 1); more than these 50 photos by eye (the rest by the
  tests and the shares only); the held-out fonts and synth-val's strata
  (S6); whether either finding hurts a model (the pilot and the suite
  would show it, at a cost of GPU time).
- **For S6:** `generate.py --task N` can make photos `i` of its range
  with `make.make_one(i, GEN, pool, SET_SEEDS["gen"])` and write one
  sidecar file per task, in photo order: any split gives the same bytes.
  `--check` can rebuild every label file from its sidecar line
  (`make.label_text`), compare them byte for byte, and measure the shares
  with `make.shares`. synth-val's overrides set `fonts="held-out"` and
  `backgrounds=(("val", 1.0),)`; `compose.forbidden` allows validation
  photos in the `val` list only. Loading the background pool takes about
  3 s, once per job.

### S6. Generator, part 3: generate at scale · laptop, then one CPU job · *releases GPU job B*

**Goal:** the 50,000 training photos and the 2,100-photo synth-val on the
cluster, checked, with GPU job B released the moment they're complete.

**(changed in S6) One job, not an array and a check job.** The plan had a
51-task array (4 CPUs each) and a check job waiting on it. Each array
task counts as one job toward the account's caps of 5 submitted and 2
running, which every job of ours shares (S1). On 2026-10-23 jobs A and B
and another project's job took 3 of the 5 and 1 of the 2. So one job does
everything, in order: it draws the render sheet, makes the 51 tasks with
one worker process per CPU, checks them, and only then releases the held
GPU jobs. The tasks keep the plan's photo ranges and each photo its own
random generator, so the photos are the ones the array would have made.
The three notes found earlier are part of it:

- (S1) one job on `short`, the `--task` ranges split across workers inside
  it: 24 CPUs rather than a whole node, which fits beside other jobs on a
  partly used node and still takes minutes at S5's 55 ms a photo;
- (S3) the job releases **every** held M2 job (`squeue --me --name=m2`,
  reason `JobHeldUser`), since the chain may have submitted a held
  replacement, and nothing if the check fails;
- (S4) the job draws the render sheet (seed 0) on the cluster, to compare
  with the laptop's byte for byte, with a few generated photos too.

**Code:**

- `synth/spec.py`: the synth-val strata, each an override of `GenSpec`
  (rules in the details below), and the held-out fonts.
- `synth/make.py`: `make_one(..., stratum)` writes the stratum into the
  sidecar.
- `synth/batch.py` **(new module)**: the tasks, generating them on many
  processes, and the check. `scripts/generate.py` only parses arguments,
  so the tests drive the same code the job runs.
- `scripts/generate.py`:
  - `--tasks 0-50` (any list or range): tasks 0 to 49 write `gen` photos
    `1000·N` to `1000·N + 999`; task 50 writes synth-val. All the tasks
    asked share one pool of `--workers` processes; each photo has its own
    random generator, so any split gives the same photos.
  - `--check`: counts the photos, opens every image, rebuilds every label
    file from its sidecar line and compares them byte for byte, measures
    the shares against the spec, then writes the lists (`gen50k`,
    `gen10k` = photos 0 to 9,999, `synth_val`) and
    `manifests/{gen,synth-val}.json` with `complete: true`, the spec hash,
    the git commit and the font hashes. It saves the same numbers as a
    run record in `results/runs/`, so `pull_cluster_results.sh` brings
    them to the laptop. It exits with an error, saying why, if anything is
    missing or wrong.
  - `--release m2`: after a check that passed, release every held job of
    that name. A failed check releases nothing.
- `derived.load_yolo_set(list_path, sidecar=None)` (moved from S2): with
  a sidecar, `target` dates load as `exp` and the stratum becomes the
  sample's `tag`, so the evaluator's expiry recall is synth-val's target
  recall per stratum. `sets.py`: `gen` and `synth-val`.
- `slurm.py`: `held(name)` and `release(job)`.
- `slurm/m2_generate.sbatch`: partition `short`, 24 CPUs, memory from the
  laptop's measurement (step 1); the render sheet, `--tasks 0-50`,
  `--check --release m2`. It downloads nothing: compute nodes have no
  internet, so the fonts are fetched on the login node first, and the
  check compares each font file's SHA-256 with the pinned one.
- `scripts/contact_sheet.py --per-tag K`: K photos of each tag, one row
  per tag, and the targets' crops one row per tag (synth-val's strata).
- `docs/datasets.md`: a "Generated data (M2)" section: what is generated,
  the spec, counts, sizes, fonts and their licences.
- `tests/test_synth_strata.py`: each stratum changes one thing from
  `clean`; synth-val alone draws held-out fonts on validation photos, and
  the generator asks for fonts by its spec's split; every synth-val photo
  has one target, which loads as `exp` with its stratum as tag.
- `tests/test_synth_batch.py`: two different splits give identical files;
  the check passes a good set and fails a broken one, saying why; held
  jobs are released only after a check that passed; training pools refuse
  validation and test photos and the 14 copies.
- `tests/conftest.py`: a made-up ExpDate (training, synthetic, validation
  and test photos, label files, lists) in a temporary folder, so both
  files load backgrounds through the real guards.
- Details fixed while writing it (nothing looked at the store photos):
  - **One target per synth-val photo:** one block (`two_blocks` 0), a
    single line (`kinds` single), its date's role `target`. A block can be
    skipped (no free place, ink too faint: 1.4% of S5's blocks), which
    would leave a photo with no target, so a skipped synth-val block is
    replaced by a freshly drawn one, up to 10 draws
    (`ComposeSpec.block_tries`; training keeps 1, so its random draws are
    unchanged).
  - **The strata change only what the plan lists.** `clean` is the
    training spec with: one target on a single line, numbers
    (`month_word` 0), the normal band, upright, flat, solid or label.
    Everything the plan doesn't name follows the training spec, as it
    says of camera effects: perspective, ink, ink defects, the expiry
    word before the date. Where a stratum keeps part of a training share,
    the kept names keep their training proportions: solid 40 : label 15,
    cylinder 15 : bend 10. `mixed` is the training spec with one target.
  - **Validation backgrounds: 164, not 165.** One validation photo is
    590 px on its long side, and decision 1's rule (at least 640 px)
    leaves it out, as it does for training. 131 are at least 1,000 px, the
    small stratum's backgrounds.
  - **Shares within 3 points, or 3 standard errors where samples are
    small.** At 50,000 photos 3 standard errors are under 1 point, so this
    is the plan's 3-point rule. A 300-photo stratum's standard error is up
    to 2.9 points, so there a 3-point bound would fail by chance about a
    third of the time. A share the spec fixes at 0 or 1 must match exactly.
  - **Tasks write their own files.** Each task writes its photos, its
    label files, its sidecar lines in photo order
    (`gen/sidecars/tasks/NN.jsonl`) and then a record of how it was made
    (commit, spec hash, code hashes, timing). The check needs every task's
    record, the same spec hash in all of them, and then joins the task
    sidecars into one per set (`gen/sidecars/gen50k.jsonl`,
    `synth_val.jsonl`).
  - **The check also re-checks the guards on what was made:** every
    training photo's background is from `train_real` or
    `train_synth_clean` and is no validation or test photo and none of the
    14 copies, every training block's font is a training family, and
    every synth-val block's a held-out one on a validation background.
  - **Every file's SHA-256** goes into the check's run record, so the
    laptop can compare its own photos with the cluster's.

**Steps:**

1. Laptop trial: `generate.py --tasks 0-4,50 --workers 4` (5,000 `gen`
   photos and all of synth-val), timed, with each worker's peak memory;
   then `generate.py --check`, which must find `gen` incomplete (tasks 5
   to 49 missing) and pass synth-val; then
   `contact_sheet.py --set synth-val --per-tag 8` for the owner.
2. Commit, push. Cluster, login node: `git pull`,
   `python scripts/fetch_fonts.py`.
3. Count our jobs (submitted and running), then the owner submits from
   the login node: `sbatch slurm/m2_generate.sbatch`.
4. After the job: `scripts/pull_cluster_results.sh`; the manifests; job B
   no longer held; the render sheet and the photos made on both machines
   compared byte for byte.

**Check:** the manifests say `complete: true` with 50,000 and 2,100
photos; the measured shares are within 3 points of the spec; job B shows
as eligible (`squeue -j 72915` reason no longer `JobHeldUser`).
**Commits:** `feat: synth-val strata with held-out fonts`,
`feat: generation at scale in one job, with its completeness check`,
`feat: contact sheet with a row per tag`,
`docs: generated data in the dataset notes`

**The laptop's part, 2026-10-23.** Code from `f011487` to `fef1e16`;
461 tests pass (27 new: `test_synth_strata.py` 7, `test_synth_batch.py`
20), and each commit's tests pass in a checkout of that commit alone, with
none skipped. What was found:

- **The trial** (`generate.py --tasks 0-4,50 --workers 4`, run
  `20261023-225552-m2-generate`): 5,000 `gen` photos and all 2,100 of
  synth-val in 143 s. That's 79 ms a photo per worker, with the four
  workers sharing the laptop's mixed cores (S5: 55 ms on one CPU, 78 ms
  each with four). By stage: drawing 24.2 ms, camera 20.3, background
  11.2, JPEG 10.2, blending 6.4, surface 5.5, writing 0.9, placing 0.3.
  synth-val's photos alone took 54.9 ms on average: one block each.
- **Memory, per worker** (to size the job): 773 MB at most in the trial.
  One process making 1,200 photos holds 84 MB once the backgrounds are
  loaded, about 750 MB once its font cache is full (512 faces at their
  sizes), then 420 to 750 MB, and peaked at 1.07 GB on one
  dot-matrix block. So the job asks 48 GB for 24 workers (1.5 GB each, and
  the check).
- **The check on the trial** (`generate.py --check`, run
  `20261023-230007-m2-generate-check`, 8 s on 4 workers, 178 MB): `gen`
  incomplete with exactly one problem, "tasks 5-49 not made (no record)",
  so its lists were not written and its manifest says `complete: false`;
  synth-val complete with no problem, its list, sidecar and manifest
  written. Every one of the 7,100 photos opened whole, and every label
  file equals the one rebuilt from its sidecar line.
- **The shares on 5,000 training photos are all within 3 points** of the
  spec (36 rows). The largest gaps: an ordinal on month words with a day
  48.6% (spec 50%, n = 1,775), a day on month-word dates 38.6% (40%),
  dot-matrix 33.7% (35%), small print 31.3% (30%), perspective 38.8%
  (40%). S5's ordinal of 59.5% (n = 195) was noise, as S5 judged.
- **More blocks find no free place than S5's sample showed:** 142 of
  7,004 drawn (2.0%), against 6 of 707 (0.8%) in S5's 500 photos; 27 more
  (0.4%) were skipped as too faint. Every 1,000 photos give 1.5 to 2.7%,
  so S5's seed simply drew few (about a 2% chance at this rate). All 142
  are normal-size blocks, mostly panels (62) and pairs (38), the largest
  blocks. The text, style and size shares count skipped blocks too, so
  they still match the spec; the placed blocks lean slightly smaller.
- **synth-val, stratum by stratum** (2,100 photos, the sidecar's own
  record): every `clean` target is upright, flat, numeric, normal size,
  solid (226) or label (74); `sideways` all turned, `month-word` all words,
  `small` all small print on backgrounds of at least 1,000 px, `dot-matrix`
  all dot-matrix, `curved` cylinder 185 and bend 115; `mixed` spreads as
  the training spec. 164 validation photos are backgrounds. 4 photos
  needed a fresh block (no free place for the first); none went without
  its target.
- **By eye, the synth-val sheet** (`contact_sheet.py --set synth-val
  --per-tag 8`, `results/runs/20261023-230120-contact-synth-val/`): each
  row changes one thing from `clean`, as designed. Faint print shows up
  again: in the dot-matrix row 5 of 8 targets are hard to read (faint dots,
  some in low-contrast ink), and 2 of 8 in the small row barely show. This
  is S5's second finding (the spec's low-contrast share and S4's faint
  dots), now visible per stratum; nothing new was decided.
- **Training photos didn't change.** S5's 500-photo sample, made again
  with the new code, gives the same 1,000 files byte for byte; its sidecar
  gains `wanted` (the blocks drawn for, 1 or 2), which "photos with 2
  blocks" now counts, as a block replaced by a fresh one would otherwise
  count twice.
- **The render sheet** drawn today (seed 0) is byte-identical to S4's
  (SHA-256 `e1aa1311…`).
- **The tests catch what they should.** 18 deliberate bugs, one at a time,
  all caught: the stratum not written, synth-val's pool from the training
  lists, a stratum in training fonts, the guard re-check without
  `compose.forbidden`, label files not compared, images not decoded (a
  cut-off JPEG passes), no fresh block, results taken out of order, a
  photo seeded by its place in the run instead of its index, a target
  found one label line off, no check for extra files, for the spec hash,
  for a task's record or for the lines' order, shares held to 3 points at
  any sample size, a release after a failed check, any waiting job taken
  for a held one, and `gen10k` taken from the end.
- **The cluster's login node:** `git pull` to `20ac48d`; `fetch_fonts.py`
  fetched the 24 files and checked them all (hashes, the 67 characters,
  axes, licences). The same library versions as the laptop: Pillow
  12.3.0, FreeType 2.14.3, libjpeg-turbo 3.1.4.1, OpenCV 5.0.0, numpy
  2.4.6 (Python 3.11.11 against 3.11.13). The pools load through the
  guards with the counts the plan has: 930 and 7,255 training backgrounds
  (711 and 3,143 for small print), 164 validation ones (131).
- **(changed in S6) Backgrounds are read on 32 threads** (`fef1e16`).
  Loading the pools took **435 s on the login node**, against 3.7 s on
  the laptop: 16,700 small files (each background's JPEG header and label
  file) opened one after another on the shared filesystem, about 25 ms
  each, while the job's other 23 CPUs would wait. Read on 32 threads, in
  the same order, it took 7.8 s there (the files had been read 20 minutes
  before, which may have helped) and 1.2 s on the laptop, and gives the
  same pool (one SHA-256 over every background's path, size and boxes).
  The trial made again at `fef1e16` is byte for byte the first (14,200
  files), and the check exits with code 1 while a set is incomplete, so
  the job stops before releasing anything.

**On the cluster, done 2026-10-23.** Job **`72995`**, submitted from the
login node at `54c6b1d` (clean tree) once the owner said to; before it,
our jobs were 3 of 5 submitted and 1 of 2 running. `short`, `cn2`, 24
CPUs, 48 GB. What was found:

- **It ran 6 min 5 s** (23:35:36 to 23:41:41), 1 h 44 min of CPU time,
  and wrote 9.5 GB. In order: the render sheet; the backgrounds, loaded
  in 2.9 s on 32 threads; the 52,100 photos in 328 s; the check in 25 s;
  the release.
- **Speed:** 150 ms a photo per worker (median 113, 95th percentile 268).
  By stage: writing 41.0 ms, drawing 37.9, camera 35.1, background 16.0,
  JPEG 10.4, blending 5.3, surface 3.4, placing 0.5. With all 24 CPUs busy
  the cluster draws about 1.6 times slower than the laptop's four workers
  (37.9 against 24.2 ms), and writing to the shared filesystem costs 41 ms
  a photo against under 1 ms on the laptop's SSD. 6 photos took over 2 s,
  the slowest 17.3 s: stalls in writing (that task's writes averaged
  430 ms a photo, the fastest task's 15 ms).
- **Memory:** each worker peaked at 900 MB (its own `ru_maxrss`), the main
  process at 197 MB; Slurm's `MaxRSS` for the job, which it samples, says
  4.7 GB. So 48 GB was ample; about 24 GB would have done.
- **The check passed:** `gen` 50,000 photos and synth-val 2,100, both
  `complete: true` with no problem: every image opened whole, every label
  file equals the one rebuilt from its sidecar line, every background and
  font is from its own set's lists and split, and every font file matches
  its pinned SHA-256. The lists hold 50,000 (`gen50k`), 10,000 (`gen10k`,
  the first 10,000 of them) and 2,100 (`synth_val`) photos. The manifests
  name the spec hashes `3fc14178…` (`GenSpec`) and `ba77f1bd…` (the
  strata), the commit and the code hashes.
- **The shares at 50,000 photos are all within 0.73 points of the spec**
  (36 rows): the largest gaps are upright blocks +0.73, a day on
  month-word dates −0.65, sideways −0.62, an ordinal −0.41. In synth-val
  every share a stratum fixes at 0 or 1 is exact, and the rest are within
  3 standard errors (the largest gap 5.4 points, a day on `mixed`'s 143
  month-word dates).
- **What was made:** 68,480 blocks placed of 70,043 drawn: 1,219 (1.7%)
  skipped for want of a free place, 344 (0.5%) as too faint. 3,503 got a
  fresh ink, 2,294 shrank to find a place, 12 were drawn again. 109,628
  new dates (2.19 a photo); boxes with the backgrounds' own: date 174,042,
  due 92,530, prod 48,574, code 38,159.
- **Size:** the photos take 9.24 GB (`gen`, 185 kB each) and 0.39 GB
  (synth-val), the label files 0.2 GB, the sidecars 82 MB and 2.4 MB (each
  twice: per task and joined). About 9.9 GB, under the plan's 13 GB.
- **Job B released.** The job released `72915`, the only held M2 job (the
  chain had made no replacement). Afterwards `72915` waits with reason
  `Priority`, its submit time still 2026-10-22 20:41:43 and eligible from
  23:41:41: it kept its place, behind job A. While `72995` ran, job A's
  reason read `QOSMaxJobsPerUserLimit` (2 of our jobs running); it was
  back to `Resources` after.
- **The chain sees the data.** `m2_chain.py --dry-run` on the cluster (at
  `a53c1a9`): the pilot and every generated arm now wait only for the
  loader decision from stage 1's speed runs, no longer for `gen50k`,
  `gen10k` or synth-val.
- **The cluster draws the same pixels, almost** (S4's note). The render
  sheet's PNG file differs, but all 5,164,800 pixels are the same: only
  the PNG compressor differs (zlib-ng 1.3.1 in the laptop's Pillow, zlib
  1.2.11 in the cluster's). Of the 7,100 photos both machines made, 4,263
  of 5,000 `gen` and 1,977 of 2,100 synth-val JPEGs are byte-identical, as
  are 4,992 of 5,000 and all 2,100 label files; 12 of 7,100 sidecar lines
  differ. The library versions are the same on both (Pillow 12.3.0,
  FreeType 2.14.3, libjpeg-turbo 3.1.4.1, OpenCV 5.0.0, numpy 2.4.6), but
  the laptop is arm64 and the cluster x86-64, and floating-point work
  (OpenCV's and numpy's vector code, each compiler's) differs in its last
  bits. In 80 photos that differ, sampled, the median photo has 0.006% of
  its pixels changed, by at most 2 grey levels (synth-val's worst photo:
  0.03% of pixels, by up to 7). 12 photos
  (0.17%) drew something else: in 8 a block lands elsewhere or a warped
  patch is 1 px other in size (two near-equally plain places swap, or a
  bound rounds the other way), and in 4 the camera's noise used a
  different count of random numbers (numpy's normal sampler rejects some
  draws with the platform's own maths library), so the JPEG quality drawn
  after it differs. **So the laptop's look checks show the exact pixels
  trained on for 85% of photos, and for nearly all the rest pixels within
  2 grey levels.** No box is affected: each comes from the ink drawn on
  the machine that drew it, and the cluster's check rebuilt all 52,100
  label files from its own sidecars. "Same bytes however the work is
  split" holds on one machine (the tests, the laptop's two trials), not
  across the two.
- **Not checked:** the cluster's photos by eye (the laptop's sheet shows
  synth-val as the laptop made it, which differs from the cluster's in
  123 photos by at most 7 grey levels, and in no label); the true peak
  memory of the 24 workers together (Slurm samples; each worker's own
  peak was 900 MB); whether a cold filesystem cache loads the backgrounds
  as fast elsewhere (2.9 s on `cn2`; the login node's 7.8 s came after its
  own first read); when job B starts (the queue's turn).
- **For S7 and S8:** S8's device check re-scores synth-val on the laptop.
  To score the same photos the GPU scored, first copy the cluster's
  `gen/images/synth_val/`, `gen/labels/synth_val/` and
  `gen/sidecars/synth_val.jsonl` over the laptop's, then run
  `generate.py --check` there (its manifest records the files' hashes).
  `pull_cluster_results.sh` already brings the generation runs' JSON
  home; its last line still lists only `-m1-` runs (S7).

### S7. Scoring and report code · laptop · *while the GPUs run*

**Goal:** everything S8 and S9 run, written and tested before the results
exist, against M1's runs and validation only.

**Code:**

- `scripts/eval_detector.py`: knows `m1-` and `m2-` runs. An M2 run uses
  `last.pt` and the threshold in its `suite.json`; an M1 run works as
  before. It still refuses to score a run twice on `store` or `real-test`.
  **(noted in S3)** `suite.json` keeps the threshold unrounded (a full
  float), so test and store photos are cut exactly where validation
  chose. Use it as stored, never rounded. M1's `val.json` kept 4
  decimals, and rounding up can move the cut past the box it was chosen
  at. Its display copies (`conf` in each summary) are rounded; don't
  read the threshold from those.
- `m2.py`: the tables. The suite table per arm (mean and range over
  seeds), synth-val per stratum, store by tag per arm, and **store by
  cause**: month word (full name or abbreviation) and numbers by print
  band, for upright expiries, plus sideways. The cause split reuses the
  logic of `experiments/m1-store-misses/analyse.py`, which stays as it is
  so M1's numbers don't move.
- `scripts/m2_report.py`: writes `results/m2_detector.md` from the run
  records alone, as `m1_report.py` does.
- Experiment folders, each with a README (question, why, method, decision
  rule, results between the markers, what it means) and a `summarise.py`
  that rebuilds the results and re-applies the rule:
  - `experiments/m2-loader-speed/`
  - `experiments/m2-ablation/` (the four main arms, validation and store)
  - `experiments/m2-data-size/` (`gen` vs `gen10k`)
  - `experiments/m2-input-size/` (`gen-rot` vs `gen-rot-1280`)
- `scripts/pull_cluster_results.sh`: also lists `-m2-` runs and pulls
  `suite.json` and the generation check records.
- Tests: the tables on made-up results; `eval_detector` picks the right
  weights and threshold for each milestone.
- Details fixed while writing it:
  - **(changed) The tables have their own module, `m2_results.py`**, not
    `m2.py`. `m2.py` is what the chain imports on the cluster (layout,
    arms, recipe, rules, records); the tables read the frozen store labels
    and the private store predictions, which only the laptop has. The
    rules stay in `m2.py`, and `m2_results.py` only applies them.
  - **The chain's decisions move into `m2.py`, unchanged:** `m2.decisions()`
    (with `suite_of`, `speed_of` and `arm_suites`), which the chain's
    `decide()` now calls. Each `summarise.py` works a decision out again
    with that same function and compares it, field by field, with
    `m2-decisions.json`: it agrees, the chain hasn't recorded it yet, or a
    warning (and exit code 1) when they differ or the chain has decided
    something the laptop's records can't. `m2.eligible()` is split out of
    `decide_detector` (the same rule), so the tables can mark the
    eligible arms. The chain running on the cluster keeps the code it
    loaded; the move takes effect for a job started after a `git pull`, and
    the cluster needs no pull for S8.
  - **`results.csv` comes home** with the other small files: the pull
    script copies each M2 run's `results.csv` from
    `~/bestbefore-data/checkpoints/m2/<run>/` into the run's own folder in
    `results/runs/` (the folder names are the same), and `m2.results_csv()`
    reads it there, else beside the weights. The loader rule and the
    timings need it.
  - **Run names in `eval_detector.py`:** a name starting `m2-` is an M2 run
    (`m2-base-s0`); any other is M1's, as before (`m1-n640` is accepted
    too). The output file, the scored-once guard and the private store
    predictions work the same for both: `results/runs/<run>/<set>.json`,
    refused on `store` and `real-test` without `--again`, per-photo boxes
    in `data/store/runs/<stamp>-detector-store-<name>/`.
  - **M2's private store predictions are kept exact.** M1 rounded each box
    to 5 decimals and its confidence to 4. With M2's unrounded threshold, a
    confidence within 0.00005 of it could land on the wrong side, and the
    causes would then disagree with `store.json`. M1's stay as they were.
  - **The dataset file for M2's mAP on `real-test` or `real-val`** names
    `train_real` as its train entry: validating never reads it, and an
    arm's own lists (turned copies, generated photos) aren't on the laptop.
  - **A cell is the mean over the seeds in, of n, with the range**
    (`178.3/187 (176–181)`; mAP, precision and false boxes the same with
    decimals). A `seeds` column says how many of the 3 are in; `not yet`
    marks none, and `–` a number the record doesn't hold (M1's
    `real-test.json` has no "boxed at any confidence").
  - **Store by cause** uses each run's private predictions and the frozen
    labels, with `analyse.py`'s rules: a month word when the format has
    `MON` in any case, a full name when it has `Month` (otherwise an
    abbreviation), numeric expiries by print height cut at 1.5% and 2.5%.
    Sideways expiries are one group whatever their format; other-face
    photos and derived expiries (no box) are left out. One greedy matching
    at every confidence gives both "found at the threshold" and "boxed at
    any confidence", since a prediction's match depends only on the more
    confident ones (a test checks this against matching at each level, on
    300 random photos). Each run's causes must add up to its `store.json`,
    or the table says so. M1's rows come from M1's existing predictions;
    nothing is scored again.
  - **The side questions as code:** `m2.more_photos_help()` (data size: more
    than 1 point on the hard sets). Input size and rotation have no
    numeric rule in the plan, so their tables come without a verdict;
    whether 1,280 px is used is the M2 detector rule's call.
  - **`m2_report.py --out`** (default `results/m2_detector.md`), so S7 can
    check the report on partial results without writing a half-filled
    deliverable into `results/`. Its runs table gives images per second
    over epochs 2 to the last but one (start-up and the final validation
    left out) and the GPU hours so far.
  - **One command line for every `summarise.py`** (`m2_results.summarise`):
    print; `--write` between the README's markers (M1's
    `replace_results`); `--runs-dir`.
  - `tests/test_m2_results.py` and `tests/test_eval_detector.py`: each new
    module and script has its own test file.

**Commits:** `docs: m2 plan, S7 details fixed while writing it`,
`refactor: the chain's decisions move into m2.py, for the summaries to apply too`,
`feat: pull script brings m2 runs' results.csv and lists m2 runs`,
`feat: eval_detector scores m2 runs with last.pt and the suite's threshold`,
`feat: m2 scoring by arm, tag and cause, and the report script`,
`feat: m2 experiment folders`,
`docs: m2 loader speed test, filled from job A's runs`

**Done 2026-10-24.** Code from `02045bf` to `b8e2148`; 497 tests pass (36
new: `test_m2_results.py` 31, `test_eval_detector.py` 5), and each
commit's tests pass in a checkout of that commit alone, with none skipped.
Nothing was scored on the store photos or ExpDate test. What was found:

- **M1 doesn't change.** `eval_detector.py --set real-val --runs n640`, the
  device check (validation, so allowed): the old script, the new one and
  the record stored on 2026-10-21 agree in every field but `scored` (184
  of 187 dates at 0.728, mAP@0.5 0.991). The stored record was put back
  afterwards, so M1's files are as they were. `scripts/m1_report.py`
  writes `results/m1_detector.md` byte for byte (`git diff` empty), and
  `experiments/m1-store-misses/analyse.py` is untouched.
- **The M2 path on real data, validation only.** `eval_detector.py --set
  real-val --runs m2-smoke-laptop` (S3's laptop smoke run, the only M2
  weights on the laptop) gives exactly what that run's own `suite.json`
  says for real-val: found at IoU 0.5 and 0.3, boxed at any confidence,
  mAP@0.5 and @0.5:0.95, cut at its threshold of 0.99790275… unrounded
  (the record's display copy says 0.9979). The files it wrote were
  removed afterwards.
- **The cause split reproduces M1's analysis.** On M1's three seeds' kept
  store predictions it gives `analyse.py`'s numbers: numeric expiries
  printed 2.5% and up 11.3 of 13 found (87%; boxed 92%), 1.5 to 2.5% 8.7 of
  19 (46%; 91%), under 1.5% 1 of 8 (12%; 54%), month words 0.7 of 26 (3%;
  44%), sideways 0 of 15; and each seed's causes add up to its
  `store.json`. It also splits M1's month words: **full names 0 of 19 on
  every seed** (boxed at any confidence 7.3 of 19, mean), abbreviations
  0.7 of 7 (boxed 4 of 7). This is M1's store result read another way;
  nothing in M2 changes for it.
- **Job A's first results** (pulled at 12:53): job A started 2026-10-24
  at 12:00 on `cn5` (an H100 NVL) at `a53c1a9`. The smoke run trained 1
  epoch on 256 photos in 2.2 minutes and was scored on all four sets,
  synth-val included, in 2.4 minutes (threshold 0.094; after one epoch on
  real photos only, 1 of 187 real-val dates, which means nothing). Then
  the speed test, `experiments/m2-loader-speed/`:

  | Run | Workers | RAM cache | Epoch 2 | Images/s | Train minutes |
  |---|---:|---|---:|---:|---:|
  | `m2-speed-a` | 8 | no | 35.1 s | 364.0 | 4.3 |
  | `m2-speed-b` | 24 | no | 35.1 s | 364.0 | 2.8 |
  | `m2-speed-c` | 24 | filled (11.2 of 57.6 GB allowed) | 34.5 s | 370.3 | 3.0 |

  - **The loader rule was applied correctly:** `c` is the fastest; `a`'s
    364.0 is 98.3% of it, within 10%, and `a` is the simplest, so `a` (8
    workers, no cache). The chain recorded that; the laptop gets the same
    from the pulled `results.csv` files through the moved
    `m2.decisions()`, in `summarise.py` and in the chain's dry run.
  - **The loader doesn't limit a 640 px run here:** the three are within
    1.7%, and 24 workers ran at the 8-worker speed. M1's hint that loading
    set the pace doesn't hold for `yolo11n` at 640 px on this node.
  - **Only the first run read its photos cold:** Ultralytics warned of
    slow image access for `speed-a` (7.6 MB/s) but measured about 2.8
    GB/s for `-b` and `-c` minutes later (the job log), from the node's
    file cache. It cost `speed-a` about 1.5 minutes of setup, not its
    timed epoch.
  - **A RAM cache can make training non-deterministic:** Ultralytics
    warned so when `speed-c` filled one, suggesting `cache='disk'`
    instead (the job log). With `a` chosen no arm uses a RAM cache, so
    the recipe's `deterministic=True` holds; a later run that turns the
    cache on should weigh it.
- **`base-s0`** started at 12:16 and was at epoch 92 of 200 at 13:12; over
  its first 70 epochs it trained 358 images per second, so it should finish
  about 14:15, the plan's 2 hours.
- **Job B waits for the run cap, and job A doesn't need it.** `squeue`
  gives job B reason `QOSMaxJobsPerUserLimit`: our other project's job
  `72982` holds the second run slot until 2026-10-27 03:49 at the latest.
  Stage 2's data is ready, so after stage 1 job A goes on to the pilot and
  stage 2. At the measured speed, every remaining run (about 40
  GPU-hours, the 1,280 px runs at M1's speed) fits in the 71 hours job A
  had left at 13:12.
- **The tables on real records.** Every `summarise.py` and
  `m2_report.py --out` ran on the pulled records without an error or a
  warning: `m2-loader-speed` filled, the others "not yet" except M1's store
  rows.
- **The tests catch what they should.** 19 deliberate bugs, one at a time,
  all caught: M2 scored with `best.pt`, its threshold rounded, the
  scored-once guard for M1 only, M2's store predictions rounded, `m1-`
  names not understood, a median for the mean, full names and
  abbreviations swapped, band edges inclusive, sideways not kept apart,
  the threshold ignored in the causes, other-face photos counted, the
  chain check always agreeing, eligibility marked on partial arms, a
  missing number shown as "not yet", no `all` column, the causes' check
  off, data size decided on exactly 1 point, the pulled `results.csv`
  ignored, and `eligible` needing every candidate.
- **The GPU driver is 560.35.05**, on `cn5` (job A) as on `cn6` (M1's job
  `72789`), not the 570.86 in `CLAUDE.md`; `torch 2.11.0+cu128` trains on
  it. Corrected there.
- **Not checked:** the tables and the report on a real M2 suite (none of
  the 15 candidate runs was scored yet; `base-s0` was training); `eval_detector.py`
  on the store photos and ExpDate test (S8, on purpose), so M2's store
  path only on made-up predictions; the moved decisions on the cluster,
  which runs `a53c1a9` until its next pull (the laptop's dry run gives the
  chain's loader record from the pulled files); whether 8 workers keep up
  on the generated arms and at 1,280 px (the report's runs table will show
  it).
- **After S7, as the owner asked:** S5's on-pack labels, left uncommitted
  by the S6 session, are committed as `experiments/m2-generated-look/`
  with a README and `recount.py`, which checks every block's place against
  today's gen-sample sidecar (all 72 match, on the contact sheet's 50
  photos). They count 21 of 72 blocks off the pack, not the 20 S5
  recorded, so S5's record is corrected, the edge margin's counts with it
  (41 of 51 on, 10 of 21 off). No record says how the 20 was counted, or
  whether on the sample made before the faint-ink decision. S5's nearness,
  colour and detail numbers can't be rebuilt (their code wasn't kept);
  the placement decision stands.

### S8. Score the store photos and ExpDate test · laptop · *after every run is scored*

**Goal:** every arm judged on the store photos, and the M2 detector on
ExpDate test, each exactly once.

1. `scripts/pull_cluster_results.sh`. The chain's `m2-decisions.json`
   and every `summarise.py` must agree; a disagreement stops the slice.
2. Copy the 18 runs' `last.pt` (about 5.5 MB each at `n` size):
   `rsync -a bbhpc:bestbefore-data/checkpoints/m2/<run>/weights/last.pt …`.
3. **Device check:** re-score the M2 detector's suite on the laptop's CPU.
   Its numbers must match the GPU's to within a date or two (M1 D2 saw
   one date move, from half precision). **(noted in S7)** `score_suite.py`
   writes `results/runs/<run>/suite.json` in place. Run as it is on the
   laptop, it would replace the GPU's `suite.json`, and with it the
   threshold that step 4 scores the store photos at and that the chain's
   M2 detector decision recorded: every `summarise.py` would then warn
   that the threshold differs, and the next `pull_cluster_results.sh`
   would copy the cluster's file back without a word. So the device check
   must write its suite elsewhere (an `--out` option for
   `score_suite.py`, say) and compare, leaving the GPU's `suite.json` as
   the run's record. Nothing is changed for it yet: it is S8's to fix,
   before this step.
4. **Store photos**, all 18 runs, once each:
   `python scripts/eval_detector.py --set store --runs <all 18>` (about 30
   minutes on the CPU; the 1280 runs are slowest).
5. **ExpDate test**, the M2 detector's 3 seeds only, once.
6. `python experiments/m2-*/summarise.py --write`, and the store-by-cause
   tables.

Details fixed while writing it (2026-10-28):

- **`score_suite.py --out DIR`** writes `suite.json`, and the dataset files
  in `suite/`, into DIR instead of the run's folder. The default, which the
  chain uses, is unchanged. With `--out` it also prints the run's own
  `suite.json` beside the new one, set by set, so the device check is one
  command: `score_suite.py --run gen-rot-1280-s0 --device cpu --out
  results/runs/<run>/device-check-cpu`. The GPU's `suite.json` stays the
  run's record, and its threshold is the one the store photos and ExpDate
  test are cut at.
- **(found in S8) `score_suite.py` also has to find the laptop's weights.**
  It read them from the path in `run.json`, which for a cluster run is the
  cluster's (`/home/…/bestbefore-data/checkpoints/m2/<run>/weights/last.pt`),
  so on the laptop it would fail. It now uses that path where it exists, as
  on the cluster, and otherwise the copy `eval_detector.py` reads,
  `$CHECKPOINT_DIR/m2/<run>/weights/last.pt`; the suite records which.
- **synth-val as the GPU scored it** (S6's note): the cluster's
  `gen/images/synth_val/`, `gen/labels/synth_val/`, the joined sidecar and
  task 50's sidecar and record are copied over the laptop's, then
  `generate.py --check`, and the photos' SHA-256 compared with the
  cluster's check record. The real sets' photos are compared by SHA-256 on
  both machines too.

**Commits:** `feat: M2 scored on the store photos and ExpDate test` (if
code changed), then `docs: m2 experiment results`

**Done 2026-10-28.** Code `d82dfc5` and `fb5aeaa` (`score_suite.py --out`
and the laptop's weights; 500 tests pass, 3 new in
`tests/test_score_suite.py`, and 7 deliberate bugs in the script are all
caught). Every score below is from `fb5aeaa`, clean tree, on the laptop's
CPU. What was found:

- **The cluster had finished.** `squeue --me` showed no M2 job. Job A
  (`72914`) ran 2026-10-24 12:00 to 2026-10-26 04:59 on `cn5` (40 h 59 min)
  and trained every run; job B (`72915`) started on `cn5` as A ended and
  exited after 4 s with nothing left. Every run has exactly one attempt:
  none was cut off, failed or restarted.
- **The pull** changed nothing it shouldn't: its dry run showed only new
  files, plus `m2-decisions.json` and `base-s0`'s `run.json` and
  `results.csv`, which were mid-training at S7's pull.
- **The decisions agree.** The chain recorded the loader (`a`), the pilot
  gate (passed: 0.972 of synth-val's targets boxed at any confidence,
  against the 0.5 needed) and **the M2 detector, `gen-rot-1280`, seed 0,
  threshold 0.342413991689682**. Every `summarise.py` works all three out
  again and agrees (exit 0, no warning). Every candidate passed the guard
  (`real-val` mAP@0.5 0.990 to 0.995, `base` 0.994); on the hard sets
  `gen-rot-1280` leads at 0.989, then `gen-rot` 0.956, `rot` 0.881, `gen`
  0.817, `base` 0.560.
- **The weights:** the 18 `last.pt` (5.49 to 5.59 MB) took 4 s to copy;
  each one's SHA-256 equals the cluster's, and no two are the same.
- **Before the first store score:** every run finished, its `suite.json`
  scored on the cluster at `a53c1a9` (clean) with a float threshold and no
  set missing; no `store.json` or `real-test.json` anywhere; the store
  test set v1 loads with its hash check (99 photos, 87 with an expiry;
  clean 33, dot-matrix 21, small-print 17, sideways 16, other-face 12).
- **synth-val as the GPU scored it.** Copying the cluster's replaced
  exactly the 123 photos S6 found to differ, and no label file;
  `generate.py --check` then passed synth-val (complete, 0 problems; `gen`
  fails, as the laptop holds only S6's 5,000-photo trial), and all 2,100
  photos and labels match the cluster check record's SHA-256. The real
  sets' 742 files (371 photos and their labels) are identical on both
  machines. One slip: the copy also put a second copy of task 50's
  sidecar into `gen/sidecars/`, removed at once after `cmp` showed it
  identical to `tasks/50.jsonl`.
- **The device check passes** (`score_suite.py --run gen-rot-1280-s0
  --device cpu --out …/device-check-cpu`, 15.8 minutes). The laptop's F2
  threshold is 0.342073, the GPU's 0.342414. On all three real sets every
  count is the same (found at IoU 0.5 and 0.3, boxed at any confidence),
  and mAP@0.5 within 0.0001. On synth-val one date of 4,494 moved: a
  `curved` target found at IoU 0.5 on the GPU is found at IoU 0.3 here,
  and still boxed at IoU 0.5 at some confidence, so only its surest box
  shifted. The GPU's `suite.json` is byte for byte as before (SHA-256
  `354d5cfe…`): it stays the run's record, its threshold the one used.
- **The store photos, all 18 runs, once each: 3.5 minutes** (212.9 s; the
  plan guessed 30). Each `store.json` records `fb5aeaa`, clean, CPU, and
  its threshold from the GPU's `suite.json`, unrounded; the 18 per-photo
  prediction folders are in `data/store/runs/`, none in `results/`. **A
  first try scored nothing:** zsh doesn't split an unquoted variable, so
  the 18 names reached `eval_detector.py` as one, and it stopped at its
  first lookup, before loading a model or a photo. No file was written
  (checked), so the second call is every run's first and only score.
- **ExpDate test, the M2 detector's 3 seeds, once each: 12.9 minutes.**

  | Detector (3 seeds) | Expiry found | Boxed at any confidence | All dates found | Precision | mAP@0.5 date |
  |---|---:|---:|---:|---:|---:|
  | M1 (`n640`) | 646/665 (637–651) | – | 707.3/733 (697–713) | 0.982 | 0.993 |
  | `gen-rot-1280` | 662.7/665 (662–663) | 664.7/665 | 730.7/733 (730–731) | 0.986 | 0.995 |

  Seed 0, the M2 detector, finds 662 of 665 expiry dates (M1's seed 0:
  637). Ultralytics' own recall at the threshold agrees with ours within
  0.0013. M2 got no worse where M1 was already good.
- **The store photos by failure tag**, expiry dates found at each run's
  threshold (mean of 3 seeds, range):

  | Detector | sideways | dot-matrix | small-print | clean | all | boxed at any confidence | precision |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | M1 (`n640`) | 0/15 | 14.7/20 (12–17) | 0/15 | 7/31 (6–8) | 21.7/81 (18–25) | 45/81 | 0.939 |
  | `base` | 0/15 | 17.7/20 (17–19) | 0/15 | 9.3/31 (8–10) | 27/81 (25–29) | 43/81 | 0.763 |
  | `rot` | 1/15 | 17.3/20 (17–18) | 0/15 | 8/31 | 26.3/81 (26–27) | 45.7/81 | 0.728 |
  | `gen` | 0.7/15 (0–1) | 18.7/20 (18–19) | 0.7/15 (0–1) | 18.3/31 (18–19) | 38.3/81 (37–40) | 52.7/81 | 0.682 |
  | `gen-rot` | 0.3/15 (0–1) | 17.3/20 (16–18) | 0/15 | 16/31 (15–17) | 33.7/81 (33–35) | 55/81 | 0.868 |
  | `gen10k` | 0.3/15 (0–1) | 18/20 (17–19) | 0.3/15 (0–1) | 18.3/31 (17–19) | 37/81 (34–39) | 49/81 | 0.777 |
  | `gen-rot-1280` | 2.7/15 (2–3) | 19/20 | 5.3/15 (2–9) | 19/31 (15–23) | 46/81 (39–53) | 70.3/81 | 0.910 |

  (Precision is over all 199 store dates.) **By cause**, the same way:

  | Detector | full month name | abbreviation | numbers under 1.5% | 1.5 to 2.5% | 2.5% and up | sideways |
  |---|---:|---:|---:|---:|---:|---:|
  | M1 (`n640`) | 0/19 | 0.7/7 (0–1) | 1/8 | 8.7/19 (5–11) | 11.3/13 (11–12) | 0/15 |
  | `base` | 1/19 (0–2) | 2/7 | 1/8 | 11/19 (10–13) | 12/13 | 0/15 |
  | `rot` | 0/19 | 2/7 | 1/8 | 10.7/19 (10–12) | 11.7/13 (11–12) | 1/15 |
  | `gen` | 6.7/19 (6–7) | 1.3/7 (1–2) | 1.7/8 (1–2) | 16/19 | 12/13 | 0.7/15 (0–1) |
  | `gen-rot` | 5.7/19 (5–6) | 1/7 | 1/8 | 13.7/19 (13–15) | 12/13 | 0.3/15 (0–1) |
  | `gen10k` | 7.3/19 (7–8) | 1/7 | 1.3/8 (1–2) | 15.3/19 (14–17) | 11.7/13 (11–12) | 0.3/15 (0–1) |
  | `gen-rot-1280` | 10/19 (6–15) | 3/7 (2–4) | 3/8 (2–4) | 15.3/19 (14–16) | 12/13 | 2.7/15 (2–3) |

  For all 21 runs (M1's 3 included) the causes add up to `store.json`.
  The experiments' READMEs hold the rest (boxed at any confidence by tag
  and cause, the suite); `gen10k`'s and `gen-rot-1280`'s cause tables
  appear only in S9's report, which builds the store block over all six
  arms.
- **What the store photos show** (read in full in the READMEs'
  "What it means"):
  - Every M2 arm finds more store expiries than M1, and the M2 detector's
    arm the most: 46 of 81 against 21.7, from 39 to 53 over its seeds.
  - The generated dates are what helps: `gen` against `base` doubles
    clean expiries (18.3 against 9.3 of 31) and lifts full month names
    from 1 to 6.7 of 19. Turned copies add nothing there (`rot` 26.3,
    `base` 27).
  - Only the 1,280 px input moves small print (5.3 of 15, boxed 13 of 15;
    every 640 px arm 0 to 0.7).
- **Where M2 doesn't beat M1, plainly:**
  - **Sideways dates:** at most 1 of 15 for every 640 px arm and 2.7 for
    `gen-rot-1280`, though `rot` finds 98% of `real-val-rot` and `gen`
    296 of 300 synth-val sideways targets. Neither turned ExpDate photos
    nor generated sideways dates look like the store's sideways dates to
    the model: a realism gap of the kind the plan warned of, and one that
    real turned print shows as much as generated print.
  - **Precision:** every arm keeps more false boxes than M1 (0.682 to
    0.910 against 0.939; 0.11 to 0.45 false boxes a photo against 0.03).
    That is the price of the F2 threshold (decision 11), most for `gen`,
    whose thresholds are 0.07 to 0.15.
  - **Large numeric dates** (2.5% and up) stay where M1 was (11.7 to 12
    of 13, M1 11.3), as expected: M1 already found them.
  - `base` boxes no more store expiries at any confidence than M1 (43
    against 45): its gain is all in where the threshold cuts.
- **Expected against measured** (the table written before any run):
  sideways "up a lot" for `rot` holds on `real-val-rot` and fails on the
  store photos; month words "up a lot" for `gen` holds on synth-val (296
  of 300) and partly on the store (full names 0 to 6.7 of 19,
  abbreviations 0.7 to 1.3 of 7), so the generated look carries over in
  part; small print "up" for the generated arms holds only at 1,280 px;
  ExpDate validation "as M1" holds for every arm.
- **The threshold still cuts many store dates.** Every arm boxes far more
  expiries at some confidence than it keeps (the M2 detector's arm 70.3
  against 46). Choosing the threshold for recall on real hard validation
  photos lowered it, but not to where the store's dates are. Cause 4 is
  only partly closed.
- **The side questions, by the rules written before the runs:** data size,
  `gen` leads `gen10k` by 1.63 points on the hard sets (over the rule's
  1), so more distinct photos help and 200,000 is a Later candidate (the
  store photos show 38.3 against 37, within noise). Input size,
  `gen-rot-1280` finds 181.3 of 186 `real-val-small` dates against 160.3,
  for 1.7 times the GPU time (203 against 120 minutes a run).
- **On the cluster**, beyond reading: the file list for the real sets'
  `sha256sum` was put in the login node's `/tmp` and deleted in the same
  command. Nothing else was written there; no job was submitted, changed
  or cancelled.
- **Not checked:**
  - why the store's sideways dates are missed (Later; the owner can look
    at the 15 locally);
  - the store results by eye (the owner, locally);
  - the device check on a 640 px run (only the M2 detector was re-scored;
    every 640 px run's store score on the CPU rests on that one agreement);
  - ExpDate test for any arm but the M2 detector, on purpose (decision 17);
  - the runs table and `results/m2_detector.md` (S9).
- **For S9:** `m2_report.py` builds every table from the records now on the
  laptop; the plan's status, compute budget's measured column, and the
  README's M2 section and month-word line are S9's.

### S9. Report · laptop

**Goal:** M2's deliverable, `results/m2_detector.md`, and the README.

- `python scripts/m2_report.py` → `results/m2_detector.md`: the suite,
  the ablation on the store photos by tag and by cause next to M1, data
  size, input size, ExpDate test for the M2 detector, GPU minutes and
  images per second per run, and the generated data's measured shares.
- `README.md`: M2 marked done, its headline, what it shows (including a
  result that doesn't beat M1, if that's what happens), how to reproduce;
  the month-word line corrected (6% of ExpDate's *real* dates; 48% of its
  synthetic ones, all abbreviations); optionally a figure of generated
  photos (ExpDate backgrounds, credited).
- This plan: status, measured times, decisions as they came out, Later.

Details fixed while writing it (2026-10-28):

- **The report says what it shows, from the records.** As S7 left it,
  `m2_report.py` writes tables only, and its headline has the 3-seed means
  but neither the M2 detector itself (seed 0) nor the store photos'
  precision. A finding typed into the report by hand could drift from the
  records, so the script gains both: a headline with seed 0's own row and
  the store's boxed-at-any-confidence count, precision and false boxes a
  photo; and a section "What it shows", whose every number is read from
  the records, on where M2 beats M1, where it doesn't, and the table
  written before any run ("What we expect") against what was measured.
  The verdicts in that table (held, partly, failed) are judgments,
  written in the script beside the numbers they rest on.
- **The README's numbers come from the report**, never from this plan or
  the experiments' READMEs, and the README says plainly that the M2
  detector, seed 0 by the rule declared in advance, keeps the fewest
  store expiries of its arm's three seeds.
- **The README's store-photo lines follow `CLAUDE.md`'s permission of
  2026-10-28:** test-only through M0 to M2, then allowed for training and
  for AI tools, still never committed or published. Its "test only" label
  in the judging diagram goes too.
- **No figure of generated photos.** It is optional here and would need
  new figure code; the README stays with ExpDate's figures.
- **(changed) Commits, one logical change each** (the slice said one
  commit): this plan's details, the report script, the report, the
  README, then this plan closed.

**Commits:** `docs: m2 plan, S9 details fixed while writing it`,
`feat: m2 report's headline adds seed 0 and the store's precision, and a section on what it shows`,
`docs: m2 results report`, `docs: readme for m2`,
`docs: m2 plan done: S9's record, measured compute, Later`

**Done 2026-10-28.** Code `346a29e`, report `8aff5f3`, README `3bc813a`;
500 tests pass, and every `experiments/m2-*/summarise.py` runs without a
warning. Nothing was scored again: the report reads the records S8 left.
What was found:

- **The report is the records'.** `python scripts/m2_report.py`, run
  twice, wrote the same `results/m2_detector.md` byte for byte (SHA-256
  `94fe1b60…`). Below its two new sections every table is as S8's records
  give it: the only other changes are the store section's note on the
  permission of 2026-10-28 and "GPU time" without "so far" once every run
  is in. It names no store photo (searched for file names).
- **The headline, as the report gives it:** the M2 detector (`m2-gen-rot-1280-s0`)
  finds 662 of 665 ExpDate test expiries (the M1 detector 637) and 39 of
  81 store expiries (the M1 detector 18); its arm's 3 seeds 46 (39 to 53)
  against M1's 21.7 (18 to 25). On the store photos it boxes 69 at some
  confidence, at precision 0.902 (M1's detector 43, 0.950).
- **The M2 detector is its arm's weakest seed on the store photos**: 39
  of 81, against a range up to 53, as `m2-input-size` found (it also has
  the arm's lowest threshold). The seed was declared before any run, so
  nothing changes; the report and the README say it next to the 3-seed
  mean.
- **The predictions, written before any run, against the measurements**
  (the report's table): held for `base`'s sideways, `gen-rot-1280`'s small
  print and ExpDate validation for every arm; partly for month words (up
  on the store photos, far below synth-val); failed on the store photos
  for sideways (`rot`, `gen`, `gen-rot`), for small print at 640 px, and
  for `base`'s small print (the threshold didn't lift it). Better than
  expected: `gen-rot-1280`'s full month names (10 of 19 against
  `gen-rot`'s 5.7).
- **The README** carries M2's headline, what it shows and where it
  doesn't beat M1. Every number in its M2 section (55) appears in the
  report (checked by a script). The month-word line now says 6% of
  ExpDate's real dates and 48% of its synthetic ones, all three-letter,
  from this plan's count in "What M1 tells us" (an M1 fact, not in the
  report). The store photos' lines follow `CLAUDE.md`'s permission of
  2026-10-28, and the judging diagram no longer says "test only".
- **Measured compute**, summed from every run's record: in the [compute
  budget](#compute-budget). Job A (`72914`) did all of stage 1 and stage
  2 alone, 40.5 GPU-hours of training in 40 h 59 min; job B (`72915`)
  started as A ended and found nothing left, so the two jobs never ran
  together. S7 saw B wait on the 2-job cap while another project's job
  held our second run slot; when that slot freed isn't recorded. The
  plan's 21 hours on 2 GPUs assumed the two would run together.
- **(corrected) The generation job's CPU time.** The budget table gave
  2.2 CPU-hours for job `72995`, where S6's record gives 1 h 44 min of
  CPU time. The 2.2 hours is 150 ms a photo per worker × 52,100 photos,
  which counts the workers' waits on writes to the shared filesystem,
  not CPU time. The table now gives both (owner's go-ahead, 2026-10-28).
- **Found after S8:** `scripts/store_gallery.py` (`8dde73b`), written for
  the owner to look at the M2 detector's boxes on every store photo by
  eye. It writes only to `data/store/runs/`, and nothing in this plan's
  numbers comes from it.
- **Not checked:** the README's Mermaid diagrams as GitHub renders them;
  anything beyond the records (no run scored again); the learnings guide
  (written separately). Nothing is pushed.

---

## Order and sessions

```
S1 ─► GPU jobs A and B wait, held
S2 ─► [CPU: derived sets] ──┐
S3 ─────────────────────────┴─► release A ─► [GPU: stage 1: smoke, speed, base ×3, rot ×3]
S4 ─► S5 ─► S6 ─► [CPU job: generate, check, release B] ─► [GPU: stage 2: pilot, 1280 ×3, gen, gen-rot, gen10k ×3]
                                                   S7 (while the GPUs run)
                                                   S8 (once every run is scored) ─► S9
```

| Session | Slices | Ends with |
|---|---|---|
| 1 | S1, S2 | two held GPU jobs; the derive job submitted |
| 2 | S3 | GPU job A released |
| 3 | S4 | the render sheet looked at |
| 4 | S5 | the 500-photo sample looked at |
| 5 | S6 | generation submitted; job B released by the check job |
| 6 | S7 | scoring and report code ready |
| 7 | S8, S9 | M2's results |

If job A finishes stage 1 before the generated data exists, it exits
with stage 2 untouched; submit a replacement at once, held (the chain's
rule). Job B alone can finish stage 2 within its 3 days, even at M1's
speed (about 29 GPU-hours).

## Compute budget

Estimates scaled from M1's measured speed (354 images/s at 640 px, 216
at 1280 px). The speed test may halve the 640 px times. **(S9)** The
measured column is summed from every run's `run.json` and `suite.json`;
the per-run times and speeds are in the runs table of
`results/m2_detector.md`. The 640 px runs trained at 359 to 369 images
a second, the 1,280 px runs at 211: M1's speeds, so the speed test
halved nothing, as it found (`experiments/m2-loader-speed/`).

| Work | Runs | Each | GPU hours at M1's speed | Measured |
|---|---:|---|---:|---|
| smoke + speed test | 4 | 3 to 5 min | 0.3 | 12.3 min training (smoke 2.2, speed 4.3, 2.8, 3.0) and 2.4 min scoring the smoke, job A on 2026-10-24 (S7) |
| `base`, `rot` (stage 1) | 6 | 2.0 h | 12 | 118.8 to 120.1 min each, 11.9 h |
| pilot | 1 | 15 min | 0.25 | 17.5 min |
| `gen`, `gen-rot`, `gen10k` | 9 | 2.0 h | 18 | 117.5 to 120.0 min each, 17.9 h |
| `gen-rot-1280` | 3 | 3.3 h | 10 | 201.8 to 204.3 min each, 10.2 h |
| suite scoring | 19 | about 3 min | 1 | 20 suites (the smoke's and the pilot's too), 0.7 to 2.5 min each, 26 min in all |
| **total** | | | **about 42** (about 21 h on 2 GPUs) | **40.5 h training, 0.44 h scoring**, all in job A (`72914`) on one H100, 40 h 59 min from start to end; job B (`72915`) found nothing left (S8) |

| CPU work | Size | Estimate |
|---|---|---|
| derived sets | 12,987 photos written | about 15 CPU-minutes (minutes on 16 CPUs); **measured:** 2.5 minutes on 16 CPUs, job `72917` (S2) |
| generation | 52,100 photos | about 3 CPU-hours (minutes of wall time as an array); S5 measured 55 ms a photo, so about 48 CPU-minutes, in one 24-CPU job (S6). **Measured:** 1.7 CPU-hours (1 h 44 min, Slurm's CPU time) in 6 minutes of job `72995`; at 150 ms a photo per worker, waits on writes to the shared filesystem included, its 24 workers were busy 2.2 hours (corrected in S9: this cell gave 2.2 CPU-hours) |
| check | reads all of them | under 10 minutes; **measured:** 25 s on 24 CPUs |
| **(S8) on the laptop's CPU** | | **measured:** the device check (the M2 detector's suite) 15.8 min; the store photos, all 18 runs, 3.5 min (the plan guessed 30); ExpDate test, the M2 detector's 3 seeds, 12.9 min |

**Storage** on the cluster: generated photos about 12.5 GB, turned copies
about 1.5 GB, synth-val about 0.5 GB, checkpoints under 1 GB. About
15 GB, against 950 GB of quota (65 GB used). **Measured:** the generated
photos, labels and sidecars 9.9 GB (S6), the derived sets 2.8 GB (S2);
the checkpoint folders weren't measured (each `last.pt` is 5.5 MB, S8).

## Files at the end of M2

As built (checked with `git diff --name-status` over M2's commits in S9;
the plan's list lacked `m2-generated-look/`, `store_gallery.py`,
`test_score_suite.py`, `conftest.py`, and the changed `contact_sheet.py`
and `test_config_and_runs.py`):

```
docs/              m2-synthetic-generator.md; datasets.md gains "Generated data (M2)"
src/bestbefore/    m2.py, m2_results.py, derived.py, slurm.py, synth/{spec,fonts,text,render,warp,compose,camera,make,batch}.py;
                   changed: config.py, detector.py, detection_eval.py, sets.py, runs.py, yolo.py
scripts/           derive_sets.py, score_suite.py, m2_chain.py, fetch_fonts.py, render_sheet.py,
                   generate.py, m2_report.py, store_gallery.py; changed: train_detector.py,
                   eval_detector.py, contact_sheet.py, pull_cluster_results.sh
slurm/             m2_gpu.sbatch, m2_chain.sh, m2_derive.sbatch, m2_generate.sbatch
experiments/       m2-loader-speed/, m2-ablation/, m2-data-size/, m2-input-size/, m2-dot-rows/,
                   m2-generated-look/
tests/             conftest.py, test_derived.py, test_m2_rules.py, test_slurm.py, test_synth_text.py,
                   test_synth_fonts.py, test_synth_render.py, test_synth_warp.py, test_synth_compose.py,
                   test_synth_camera.py, test_synth_strata.py, test_synth_batch.py, test_m2_results.py,
                   test_eval_detector.py, test_score_suite.py;
                   changed: test_detection_eval.py, test_detector.py, test_config_and_runs.py
results/           m2_detector.md   (committed; runs/ is not)
```

## Risks

- **The model learns the synthetic look instead of dates.** The realism
  rules make that harder; the decision rule leans on real pixels
  (`real-val-rot`, `real-val-small`); the store photos judge. If
  synth-val is high and the real sets stay low, that's the finding.
- **Wrong generated labels.** Boxes come from the ink, the tests check
  them, the sample is looked at by eye, and the pilot gate stops the
  generated arms before most of their GPU time is spent.
- **New text pasted over unlabelled text in a background.** Placement
  avoids every labelled box and prefers plain surfaces; ExpDate labels
  every date, so no date is hidden under a new block.
- **A released hold may not keep its place** on this cluster. S1's test
  says it does (the queue is ordered by submit time, and a release keeps
  it), but check `squeue --start` after releasing job A. If it doesn't,
  the next milestone goes back to M1's unheld placeholder.
- **The GPU queue is long** (S1: all four H100s in jobs of up to 7 days,
  10 GPU jobs ahead of ours on 2026-10-22). Job A may wait a week or
  more. The two jobs keep their place; nothing else is changed for it.
- **RAM cache bigger than the job's memory.** Ultralytics checks the
  node's free memory, not the job's limit, so the job would be killed
  mid-run. Our own check keeps the cache under 60% of
  `SLURM_MEM_PER_NODE`.
- **A GPU job ends with work left.** The chain is resumable, and a
  replacement is submitted at once.
- **38 epochs may be too few for 50,000 new photos.** The pilot, the
  data-size arm and the training loss curves show it; a longer budget is
  a Later item, not a change after seeing the store photos.
- **The store set is small and now less independent.** Counts with `k/n`,
  ranges over seeds, and the caveat in the report.
- **Font licences.** Only OFL or Apache 2.0 fonts, recorded with their
  hashes; the font files are fetched, never committed.
- **Rendering can differ between machines** (Pillow and FreeType
  builds). All training data is generated on the cluster; the tests
  check boxes and geometry, not exact pixels across machines.
- **Ultralytics is AGPL-3.0**, as in M1. Fine for this open repo.

## Later

- **Tiled inference** for very small dates, if 1280 px isn't enough.
  **(S9)** At 1,280 px the M2 detector's arm boxes 13 of 15 store
  small-print expiries at some confidence but keeps 5.3: resolution now
  mostly sees them, and the threshold cuts them (next item). Tiles are
  worth trying only if a better threshold doesn't close that.
- **A threshold set on store-like photos** (from S8 and S9). The F2
  threshold, chosen on real hard validation photos, still cuts many store
  dates: the M2 detector's arm boxes 70.3 of 81 store expiries at some
  confidence and keeps 46, and its seeds keep 39 to 53 while boxing 69 to
  72, so they differ mostly in how sure they are on store photos. Once
  store set v1 is training data (allowed since 2026-10-28), part of it
  could be a validation split to choose the threshold on; never the new
  frozen test set.
- **Precision against M1's** (from S8): every arm keeps more false boxes
  (the M2 detector's arm 0.910 against 0.939; 0.11 false boxes a photo
  against 0.03). Whether that costs anything depends on the reader: if
  M3's reader can say "no date here" for a box, false boxes cost only
  time. Worth measuring in M3 before trading recall back for precision.
- **A fresh set of store photos** (a new store visit, labelled and frozen
  as v2) for a test that M2's design never saw. **(S9)** Now needed in
  any case: `CLAUDE.md` makes a new store set, labelled and frozen before
  any training on store photos, the test set from the first milestone
  that trains on v1. Scored with the M2 detector too, it would give M2's
  clean store estimate.
- **200,000 generated photos**, if `gen` clearly beats `gen10k`. **(S8)**
  By the rule it does, by 1.63 points of mAP on the hard sets, mostly on
  `real-val-rot`; the store photos show no difference (38.3 against 37
  of 81).
- **Why the store's sideways dates are missed** (from S8): every 640 px
  arm finds at most 1 of the 15 and `gen-rot-1280` 2.7, though `rot` finds
  98% of `real-val-rot`. An analysis like `experiments/m1-store-misses/`
  for those 15 (size, print style, format, whether the pack or only its
  print is turned, what else is in the photo), from the labels and, for
  the look, by the owner on the laptop; then generated or turned data
  built from the causes it finds (never copied from a store photo, as in
  M2), judged on a fresh store set.
- **Superscript ordinals** (`19ᵗʰ`), **upside-down packs** (180°), and
  **Hindi** label words.
- **A time or lot code on the date's own line** (`EXP 11/2027 14:32`,
  `21/05/26 L2307`), so generated photos also teach a date box to stop
  before it (S4 prints codes and times on lines of their own).
- **More date variants, for M3's reader** (found in S4, not in the plan's
  format table): a day without its leading zero outside ordinals
  (`4 Dec 2026`), the four-letter `Sept`, `DDMONYYYY` (`19DEC2026`),
  ranges with month words (`JUN 2025-DEC 2026`), and CLAUDE.md's shelf-life
  wording (`Best Before 1 Year from Mfg. Dt.`; S4 prints `Best Before 12
  months from Mfg.`). To a detector they look almost like formats it
  already has, so M2 goes without them; a reader has to read each one.
- **A crop mode for M3:** the generator already records each date's text,
  role and day / month / year, so it can write reader training crops.
- **A realism check:** a small classifier trained to tell generated date
  crops from real ones; the less it can, the better the generator.
- **A diffusion realism pass** (owner's idea, 2026-12-09): run generated
  photos through a diffusion model image to image at low strength (or a
  CycleGAN-style synthetic-to-real model), so they pick up real texture,
  light and camera noise while keeping the generator's layout and exact
  labels. Not a replacement for the generator: diffusion models still
  draw printed text wrongly, and one changed digit is a wrong label. So
  keep a photo only if a reader still reads its date as written, and
  check its box still holds it. Judge it the M2 way: retrain with and
  without the pass and compare on store photos by tag. A few thousand
  photos, not millions: GPU time on the cluster is scarce. M4's damage
  (blur, glare, low light) stays in code, where its amount is exact and
  cheap at that scale.
- **More backgrounds** from public pack photos, licences checked.
- **A mask of the pack, so generated blocks land on it** (from S5's look
  check). The plainest free place is often not the pack: 21 of 72 blocks
  on the 50 photos looked at lay mostly on hands, floors, tables, shelves
  or walls, often as sharp text on a blurred surface. Nearness to the
  background's dates, distance from the photo's edges, colour and detail
  all failed to tell pack from not-pack (S5's record), so the mask needs
  a model: a segmentation model's object masks, say, made once per
  background and kept beside it, with candidate places drawn inside the
  mask. Worth it if the M2 results point at the generated look
  (synth-val well above the real hard sets). **(S9)** On validation they
  don't for the M2 detector's arm (mAP@0.5 0.994 on synth-val, 0.988 and
  0.986 on the real hard sets), but they do on the store photos: `gen`
  finds 296.3 of 300 synth-val month-word targets and 6.7 of 19 store
  full month names, and 296 of 300 synth-val sideways targets against
  0.7 of 15 store sideways expiries. Why the store's dates differ is the
  question to answer first (the sideways item above).
- **The device check on a 640 px run** (S8's "not checked"): only the
  M2 detector was re-scored on the laptop's CPU, so the 640 px runs'
  store scores rest on that one agreement. One 640 px suite on the CPU
  would close it.
- **Oriented boxes** (YOLO-OBB) for tilted dates.
- **A longer budget** if the loss curves are still falling at the end.
- From M1, still open: YOLO26 or a permissively licensed detector
  (RT-DETR); RapidOCR's own text boxes as a no-training detection
  baseline; retraining on train + validation once settings are fixed;
  ONNX export for Scanify.
