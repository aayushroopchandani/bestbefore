# M3 / S10: the CRNN's data arms

## Question

Trained from nothing on the same budget, what does each pile of crops add
to a CRNN that reads dates: ExpDate alone (`exp`), plus the generator's
crops (`exp+gen`), plus the store's own (`all`)? And which arm does M3
keep for the CRNN (R2)?

## Why it matters

The CRNN is M3's reader built from scratch (decision 1). Its three arms
are the cleanest test in M3 of what each data source is worth: the same
model, budget and seeds, only the piles change, and each arm starts from
nothing (decision 7). So `exp+gen` minus `exp` is what the generator adds,
and `all` minus `exp+gen` is what 178 store crops add. Store crops are few
and could be remembered rather than learned from, so the very crops `all`
trains on (`store-train`) are scored beside store-val, whose 16 pack
designs are none of training's 31 (M2b's split).

## Method

[`docs/m3-date-reader.md`](../../docs/m3-date-reader.md), "CRNN + CTC",
"The mix", decisions 7, 14, 16 and 17.

- **The model:** 7 convolutions and a 2-layer bidirectional LSTM, 4.55M
  parameters, 48 classes; CTC loss.
- **The recipe:** AdamW, lr 1e-3, weight decay 1e-4, cosine with 2%
  warmup, gradients clipped at 5, batch 256, bf16 on the convolutions,
  **10,000,000 crops a run** (39,062 steps), 16 loader workers; the
  augmentation fixed before any run (the plan's list).
- **The arms**, by the piles' weights (10, 20, 69.5, 0.5) over the piles
  each holds: `exp`, ExpDate's real training dates a third of the draws
  and its synthetic ones two thirds; `exp+gen`, real 10%, synthetic 20%,
  gen-v2's crops 70%; `all`, the same with the store's 178 crops at 0.5%
  (about 300 views of each), drawn design by design (31 designs). Crops
  whose print can't be seen (S5's cut-off, 3.0) are never drawn.
- **Checkpoints:** scored every 5% of the budget and at the end; a run
  keeps the one with the best exact text on real-val's and synth-val-v2's
  crops pooled (decision 17). No run ever sees store-val.
- **Export:** each kept checkpoint to ONNX, which must read real-val's 374
  reads as PyTorch did (99.5%).
- **Scoring** (`scripts/score_reader.py`, the chain's): every crop suite
  through ONNX Runtime on the job's CPUs, each crop read both ways
  (decision 14: a wide crop at 0° and 180°, a tall one at 90° and 270°;
  the read that holds a date wins, then the more confident), R1's padding
  (0), the frozen parser, **no threshold** (R4's comes in S12). Exact text
  folds case and spaces; right / wrong / none is the parser's date against
  the crop's own date.
- **The suites:** real-val (ExpDate's 187 validation date boxes), turned a
  quarter (`real-val-rot`, tall) and upside down (`real-val-rot180`);
  synth-val (M2's, 7 strata of 300) and synth-val-v2 (M2b's, 8 strata of
  300); store-val (63 crops: 29 expiries, 31 mfg dates, 3 other dates;
  v1-val and v3-val) and store-train (the store pile's 169 dates, cut as
  they lie).
- **Runs:** 3 seeds an arm, all 9 in GPU job `74592` (one H100 NVL of
  `cn6`) at `4697863` with a clean tree, 2026-12-02.

**The rules, written in `m3.py` before any run:**

- **The band:** the spread of CRNN `all`'s right reads on store-val over
  its 3 seeds, at least 3 (`NOISE_STORE_MIN`: one crop of 60 is 1.7
  points). Fixed once those three are scored.
- **The guard** (no forgetting ExpDate): an arm's mean exact text on
  real-val at most 1 point (`GUARD` 0.01) under `exp`'s mean.
- **R2:** of the arms that pass the guard, the highest mean right reads on
  store-val; any arm within the band of it goes to `all` (it has seen
  store print), then `exp+gen`.

**What we expected, written before any run** (the plan's table; the
store columns are store-val's tags):

| Arm | real-val crops | store-val crops | store sideways | store dot-matrix |
|---|---|---|---|---|
| CRNN `exp` | high | low (formats, month words) | middling | middling |
| CRNN `exp+gen` | high | clearly up | up | up |
| CRNN `all` | high | a little up (within the band, likely) | up | up |

## Result

Rebuild with:

```bash
scripts/pull_cluster_results.sh
python experiments/m3-crnn-data/summarise.py --write
```

and, on the cluster (the store suites' per-crop rows stay there,
owner-only), the characters each arm misses on store crops:

```bash
nice python experiments/m3-crnn-data/store_chars.py
```

<!-- results:start -->
**The rules**, applied by the chain as their inputs came in, and worked out again here:

**The band: 3 right reads on store-val** (60 crops with a date). CRNN `all`'s three seeds read 59, 60, 60: a spread of 1, so the band is the floor, `NOISE_STORE_MIN` = 3.

**R2: `all`.** The guard (real-val exact text, the arm's mean at most 0.01 under `exp`'s 0.9697), then the highest mean right reads on store-val; within the band, `all`, then `exp+gen`:

| Arm | store-val right, seeds 0 to 2 | mean | real-val exact, seeds | mean (share) | guard | margin, crops over 3 seeds |
|---|---:|---:|---:|---:|---:|---:|
| `exp` | 54, 56, 58 | 56.00 | 184, 180, 180 | 0.9697 | yes | +5.6 |
| `exp+gen` | 58, 57, 58 | 57.67 | 181, 180, 179 | 0.9626 | yes | +1.6 |
| `all` | 59, 60, 60 | 59.67 | 180, 179, 180 | 0.9608 | yes | +0.6 |

The chain's own record (`results/runs/m3-decisions.json`) agrees on both.

**The runs** (each kept the checkpoint with the best exact text on real-val and synth-val-v2 pooled, decision 17):

| Run | Commit | Precision | Kept step | Its pooled exact | Minutes | Crops a second | Waiting for the loader | Infeasible crops | ONNX parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261202-215839-m3-crnn-exp-s0 | 4697863 | bf16 | 25,389 of 39,062 | 0.637 | 28 | 6,055 | 1% | 0.08% | 1.0000 |
| 20261202-222705-m3-crnn-exp-s1 | 4697863 | bf16 | 21,483 of 39,062 | 0.629 | 28 | 6,040 | 1% | 0.08% | 1.0000 |
| 20261202-225535-m3-crnn-exp-s2 | 4697863 | bf16 | 3,906 of 39,062 | 0.627 | 28 | 6,052 | 1% | 0.08% | 1.0000 |
| 20261202-204019-m3-crnn-exp+gen-s0 | 4697863 | bf16 | 37,107 of 39,062 | 0.886 | 26 | 6,620 | 0% | 0.24% | 1.0000 |
| 20261202-210624-m3-crnn-exp+gen-s1 | 4697863 | bf16 | 37,107 of 39,062 | 0.889 | 26 | 6,614 | 0% | 0.23% | 1.0000 |
| 20261202-213231-m3-crnn-exp+gen-s2 | 4697863 | bf16 | 39,060 of 39,062 | 0.871 | 26 | 6,607 | 0% | 0.23% | 1.0000 |
| 20261202-161225-m3-crnn-all-s0 | 4697863 | bf16 | 37,107 of 39,062 | 0.878 | 33 | 5,088 | 24% | 0.23% | 1.0000 |
| 20261202-194741-m3-crnn-all-s1 | 4697863 | bf16 | 39,060 of 39,062 | 0.879 | 26 | 6,531 | 2% | 0.23% | 1.0000 |
| 20261202-201413-m3-crnn-all-s2 | 4697863 | bf16 | 39,060 of 39,062 | 0.877 | 26 | 6,613 | 0% | 0.23% | 1.0000 |

Over these 9 runs: 4.11 h of training, from their records (setup and the export's parity included).

**The crop suites by arm**, mean of 3 seeds:

| Suite | Arm | Crops | Exact text, mean (range) | CER | Right / wrong / none | No date to score |
|---|---|---:|---:|---:|---:|---:|
| real-val | `exp` | 187 | 181.3 (180 to 184) | 0.0054 | 179 / 2.7 / 1.3 | 4 |
|  | `exp+gen` | 187 | 180 (179 to 181) | 0.0070 | 177.7 / 3.3 / 2 | 4 |
|  | `all` | 187 | 179.7 (179 to 180) | 0.0120 | 177.3 / 4 / 1.7 | 4 |
| real-val-rot | `exp` | 187 | 181 (179 to 184) | 0.0058 | 179 / 2.7 / 1.3 | 4 |
|  | `exp+gen` | 187 | 179.7 (179 to 181) | 0.0070 | 177.7 / 4 / 1.3 | 4 |
|  | `all` | 187 | 180 (180 to 180) | 0.0086 | 178 / 3.3 / 1.7 | 4 |
| real-val-rot180 | `exp` | 187 | 181.3 (180 to 183) | 0.0069 | 179.3 / 2.3 / 1.3 | 4 |
|  | `exp+gen` | 187 | 180 (179 to 181) | 0.0067 | 178 / 3.3 / 1.7 | 4 |
|  | `all` | 187 | 179.3 (179 to 180) | 0.0115 | 177.3 / 3.7 / 2 | 4 |
| synth-val | `exp` | 2,100 | 1,129.3 (1,114 to 1,141) | 0.1922 | 1,235 / 430.3 / 434.7 | 0 |
|  | `exp+gen` | 2,100 | 1,843.3 (1,834 to 1,857) | 0.0339 | 1,832.7 / 211 / 56.3 | 0 |
|  | `all` | 2,100 | 1,846.7 (1,838 to 1,856) | 0.0340 | 1,838 / 205.7 / 56.3 | 0 |
| synth-val-v2 | `exp` | 2,400 | 1,449.3 (1,439 to 1,464) | 0.1572 | 1,485.3 / 480 / 434.7 | 0 |
|  | `exp+gen` | 2,400 | 2,102.7 (2,076 to 2,120) | 0.0340 | 2,077.3 / 276 / 46.7 | 0 |
|  | `all` | 2,400 | 2,090.3 (2,089 to 2,093) | 0.0358 | 2,070.7 / 278 / 51.3 | 0 |
| store-val | `exp` | 63 | 37.7 (37 to 38) | 0.0924 | 56 / 2.3 / 1.7 | 3 |
|  | `exp+gen` | 63 | 60.7 (60 to 61) | 0.0062 | 57.7 / 0 / 2.3 | 3 |
|  | `all` | 63 | 62.3 (61 to 63) | 0.0016 | 59.7 / 0 / 0.3 | 3 |
| store-train | `exp` | 169 | 123.3 (120 to 126) | 0.0754 | 113.7 / 15 / 9.3 | 31 |
|  | `exp+gen` | 169 | 148 (146 to 151) | 0.0354 | 126 / 7.7 / 4.3 | 31 |
|  | `all` | 169 | 159 (158 to 160) | 0.0127 | 133 / 2 / 3 | 31 |

**What each pile adds**, in mean counts: the generator's crops (`exp+gen` minus `exp`) and the store's (`all` minus `exp+gen`):

| Suite | gen: exact | right | wrong | store: exact | right | wrong |
|---|---:|---:|---:|---:|---:|---:|
| real-val | -1.3 | -1.3 | +0.7 | -0.3 | -0.3 | +0.7 |
| real-val-rot | -1.3 | -1.3 | +1.3 | +0.3 | +0.3 | -0.7 |
| real-val-rot180 | -1.3 | -1.3 | +1.0 | -0.7 | -0.7 | +0.3 |
| synth-val | +714.0 | +597.7 | -219.3 | +3.3 | +5.3 | -5.3 |
| synth-val-v2 | +653.3 | +592.0 | -204.0 | -12.3 | -6.7 | +2.0 |
| store-val | +23.0 | +1.7 | -2.3 | +1.7 | +2.0 | +0.0 |
| store-train | +24.7 | +12.3 | -7.3 | +11.0 | +7.0 | -5.7 |

**synth-val** (300 crops a stratum): exact text, and wrong reads in brackets, mean of 3 seeds

| Stratum | `exp` | `exp+gen` | `all` |
|---|---:|---:|---:|
| clean | 219.3 (37.7) | 284.3 (12.7) | 282.7 (13.3) |
| curved | 180 (47.7) | 270.3 (30.7) | 270 (31.7) |
| dot-matrix | 99.7 (104) | 208 (82.7) | 211.7 (77.3) |
| mixed | 94.7 (80.3) | 235.7 (46) | 235.7 (44) |
| month-word | 97 (85.7) | 284.7 (4.3) | 284.3 (4.3) |
| sideways | 230.3 (34) | 289 (10) | 289 (11.3) |
| small | 208.3 (41) | 271.3 (24.7) | 273.3 (23.7) |

**synth-val-v2** (300 crops a stratum): exact text, and wrong reads in brackets, mean of 3 seeds

| Stratum | `exp` | `exp+gen` | `all` |
|---|---:|---:|---:|
| dense-panel | 204.3 (36.7) | 274.3 (21.7) | 275.3 (22) |
| embossed | 122.3 (108) | 274 (25) | 273.7 (25.7) |
| glued | 226.7 (31.3) | 288.3 (15.7) | 285.7 (16) |
| line-pair | 232.7 (35.3) | 287 (14.7) | 286 (14.7) |
| nozzle-rows | 48 (133.3) | 152.7 (125.3) | 146 (124.7) |
| upside-down | 212 (40) | 287.7 (15) | 286 (15.3) |
| window | 249 (23.3) | 297.3 (6.3) | 296.3 (7.3) |
| worn | 154.3 (72) | 241.3 (52.3) | 241.3 (52.3) |

**The store by tag**, mean of 3 seeds (store-val: v1-val and v3-val, designs none of training's; store-train: the training crops `all` saw):

| Suite | Tag | Crops (with a date) | `exp`: exact; right / wrong / none | `exp+gen`: exact; right / wrong / none | `all`: exact; right / wrong / none |
|---|---|---:|---:|---:|---:|
| store-val | all | 63 (60) | 37.7; 56 / 2.3 / 1.7 | 60.7; 57.7 / 0 / 2.3 | 62.3; 59.7 / 0 / 0.3 |
|  | clean | 27 (26) | 18.7; 22.3 / 2.3 / 1.3 | 27; 26 / 0 / 0 | 27; 26 / 0 / 0 |
|  | dot-matrix | 7 (6) | 7; 6 / 0 / 0 | 7; 6 / 0 / 0 | 7; 6 / 0 / 0 |
|  | sideways | 13 (13) | 6.3; 13 / 0 / 0 | 12; 12 / 0 / 1 | 12.7; 12.7 / 0 / 0.3 |
|  | small-print | 14 (14) | 4; 14 / 0 / 0 | 13.7; 13.7 / 0 / 0.3 | 13.7; 14 / 0 / 0 |
|  | other-face | 2 (1) | 1.7; 0.7 / 0 / 0.3 | 1; 0 / 0 / 1 | 2; 1 / 0 / 0 |
| store-train | all | 169 (138) | 123.3; 113.7 / 15 / 9.3 | 148; 126 / 7.7 / 4.3 | 159; 133 / 2 / 3 |
|  | clean | 54 (48) | 30; 34.3 / 9 / 4.7 | 46; 43 / 1.3 / 3.7 | 48; 44.7 / 0.7 / 2.7 |
|  | dot-matrix | 40 (34) | 33.3; 28.3 / 3.7 / 2 | 32.7; 28.3 / 5.7 / 0 | 38.7; 32.7 / 1.3 / 0 |
|  | sideways | 43 (32) | 35; 29 / 0.7 / 2.3 | 37.3; 30.7 / 0.7 / 0.7 | 40.3; 31.7 / 0 / 0.3 |
|  | small-print | 26 (20) | 20; 18 / 1.7 / 0.3 | 26; 20 / 0 / 0 | 26; 20 / 0 / 0 |
|  | other-face | 6 (4) | 5; 4 / 0 / 0 | 6; 4 / 0 / 0 | 6; 4 / 0 / 0 |

**The store-train gap** (memorisation): `all`'s gain over `exp+gen` on its own training crops and on store-val:

| Suite | Crops | Exact, `exp+gen` → `all` | Gain, points | Exact left to gain for `exp+gen` | Right | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| store-train | 169 | 148 → 159 | +6.5 | 21 | 126 → 133 of 138 | 7.7 → 2 |
| store-val | 63 | 60.7 → 62.3 | +2.6 | 2.3 | 57.7 → 59.7 of 60 | 0 → 0 |

**Speed on the cluster** (the scoring job's own timing):

| Arm | ms a crop, real-val, both reads, 24 threads of `cn6` |
|---|---:|
| `exp` | 2.89 to 2.90 |
| `exp+gen` | 2.90 to 3.01 |
| `all` | 2.89 to 2.90 |
<!-- results:end -->

## What it means

Trained and scored by GPU job `74592` on `cn6` at `4697863` with a clean
tree, 2026-12-02 (16:12 to 23:24 for these 9 runs); pulled and summarised
on the laptop on 2026-12-09 (S10). Every run trained in bf16 to its end:
no non-finite step, so the float32 retry never ran. Store-val is small:
one crop of its 60 with a date is 1.7 points, so counts stand beside
every share.

- **R2, by the rule: `all`.** It has the highest mean right reads on
  store-val, 59.7 of 60 against `exp+gen`'s 57.7 and `exp`'s 56.0, and
  all three arms pass the guard. The band is its floor, 3 (the seeds of
  `all` read 59, 60, 60), so `exp+gen` is inside it too and the tie order
  would have named `all` anyway. `all` is the CRNN for R3 and S12.
- **The guard passed `all` by 0.6 of a crop**, summed over its three
  seeds (`exp`'s mean real-val exact text 0.9697, `all`'s 0.9608, the
  line at 0.9597). One real-val crop is 0.53 points, and pixel changes
  nobody can see move about 3 crops (PP-OCRv6 off the shelf read 172 or
  169 of the same boxes cut twice: [`m3-ppocrv6`](../m3-ppocrv6/README.md)).
  So the guard sits at the edge of what real-val can measure. Nothing was
  changed: the rule's numbers stay as written. `exp` drew ExpDate's real
  crops three times as often as the other arms and is 1.3 to 1.7 crops
  ahead on real-val; the seeds' ranges overlap (`exp` 180 to 184, `all`
  179 to 180), so this isn't clear forgetting.
- **The generator teaches the CRNN print that ExpDate doesn't have.** From
  `exp` to `exp+gen`: synth-val's exact texts 1,129 → 1,843 of 2,100 and
  its wrong reads 430 → 211; synth-val-v2 1,449 → 2,103 of 2,400, wrong
  480 → 276; month words (synth-val) 97 → 285 of 300, embossed
  (synth-val-v2) 122 → 274. On the store, exact text 37.7 → 60.7 of 63 on
  store-val and wrong reads 2.3 → 0; on store-train wrong 15 → 7.7.
- **`exp` reads store dates, not store text.** It gets 56 of store-val's
  60 dates right but only 37.7 of 63 texts exact. Over its three seeds
  (store-val's 164 typed letters and 358 digits, read three times) it
  dropped 158 letters, changed 42 and added 11, against 10 slips in its
  1,074 digits (`store_chars.py`); 64 of its 76 inexact reads still hold
  the right date. ExpDate's dates are
  nearly all digits (real-val's manifest: 36 letters in 1,770 characters);
  store dates carry letters (27% of store-val's characters). The plan's
  "low (formats, month words)" was right about the text, wrong about the
  dates: the parser reads digits through dropped letters.
- **The store crops add little on store-val, because it leaves little to
  add.** `all` over `exp+gen`: +1.7 exact texts of the 2.3 that `exp+gen`
  misses, +2.0 right reads, wrong reads 0 both. On the public suites they
  change nothing past noise (synth-val +3.3 exact, synth-val-v2 −12.3,
  real-val −0.3, inside the seeds' ranges).
- **The store-train gap: the store crops are partly remembered.** On the
  crops it trained on, `all` gains 11 exact texts over `exp+gen` (148 →
  159 of 169, +6.5 points; dot-matrix 32.7 → 38.7 of 40) and its wrong
  reads fall 7.7 → 2.0; on store-val +1.7 (+2.6 points). Per text left to
  gain, store-val's gain is as large (1.7 of 2.3 against 11 of 21), so
  nothing here says the store crops hurt unseen designs; but 2.3 texts
  can't tell remembering from learning. Store set v2's unseen designs
  (S13) are the test that can.
- **Where every arm reads wrong:** dot rows. On synth-val-v2's
  nozzle-rows stratum `all` reads 146 of 300 exactly and **124.7 wrong**,
  42% of the stratum read as another date; worn print 52.3 wrong, synth-val's
  dot-matrix 77.3. The CRNN rarely answers none (51 nones against 278
  wrong reads on synth-val-v2): when unsure it still writes a date. R4's
  threshold (S12) has to remove these; store-val's 7 dot-matrix crops are
  read right by every arm, so it can't show this.
- **Against the expected table:** `exp` high on real-val, as expected
  (181.3 of 187, the highest arm); low on store-val's text, not its dates;
  sideways and dot-matrix not middling but full (13 of 13 and 6 of 6
  dates: store-val's few crops of each can't separate the arms).
  `exp+gen`: "clearly up" in text (+23 exact), +1.7 dates. `all`: "a
  little up, within the band" exactly (+2.0, band 3).
- **Training:** 26 to 33 minutes a run on the H100 (the plan said about
  0.6 h), about 6,600 crops a second once the loader kept up. The first
  run (`all-s0`) waited for the loader 24% of its time while `cn6`'s file
  cache was cold (up to 71% early on), the later ones 0 to 2%. `exp` runs
  at 6,050, about 8% slower; why wasn't looked into. 0.23% of the drawn crops
  were too long for their frames (CTC can't place them; `zero_infinity`
  drops them), 0.08% in `exp`. `exp`'s kept checkpoints spread from step
  3,906 to 25,389 of 39,062: decision 17's pooled score is mostly
  synth-val-v2 (2,400 of 2,587 crops), on which `exp` sits at 0.56 to 0.61
  from its first evaluation on, so its checkpoints differ by noise.
  `exp-s2` kept 10% of its budget; its real-val was 0.963 there and 0.984
  at its end, so `exp`'s mean, the guard's reference, is a little low.
- **Speed:** 2.9 ms a crop (both reads) on the job's 24 threads for every
  arm: the arms share one network. On the laptop the CRNN is the slower
  of the two phone readers ([`m3-ppocrv6`](../m3-ppocrv6/README.md)).

**Decision:** R2 is `all` (the chain's record and this script agree). It
is the CRNN that R3 weighs against PP-OCRv6 and that S12 runs end to end.

**S12 since** ([`m3-pipeline`](../m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation)): every CRNN run's R4 and its
reads end to end. With M2b's detector at R6 (0.5), the nine runs read
real-val 146 to 151 right with 3 to 7 wrong, and store-val 19 to 24 right
with 1 to 3 wrong.

**Not checked here:** the crops'
confidence beyond what `suites.json` keeps; why `exp` trains 8% slower;
store set v2 (S13, once).
