# M3 / S10: PP-OCRv6 small, off the shelf and fine-tuned, and the phone's reader (R3)

## Question

Does fine-tuning PP-OCRv6 small on M3's crops read dates better than the
pretrained model? And which reader goes on the phone, the CRNN or
PP-OCRv6 (R3)?

## Why it matters

PP-OCRv6 small is M3's phone candidate (decision 1): the same family as
the baselines' reader, four generations on, pretrained on real text. Off
the shelf it is baseline C's reader (decision 19); fine-tuned, the
difference is what training adds. R3 picks the reader the app ships (M5):
a CTC reader only, never the VLM (decision 26), chosen on store-val first
and then on its speed on a small CPU, as a phone's is.

## Method

[`docs/m3-date-reader.md`](../../docs/m3-date-reader.md), "PP-OCRv6
small", decisions 16, 17 and 26, slices S6, S9 and S10.

- **The route: PyTorch** (S6, by its three checks): the recogniser's
  `transformers` port trains in the CRNN's own loop, with the same loader,
  augmentation and CTC loss; only the model differs.
- **The recipe:** from the pretrained weights, the whole network, lr 5e-5
  (a tenth of PaddleOCR's), cosine with 3% warmup, batch 128,
  **2,000,000 crops a run** (15,625 steps), the `all` mix (as CRNN `all`'s:
  ExpDate real and synthetic, gen-v2, the store's 178 crops at 0.5%), its
  own dictionary (18,710 classes) and case, bf16; seeds 0, 1, 2.
- **Checkpoints, export and scoring** as the CRNN's
  ([`m3-crnn-data`](../m3-crnn-data/README.md)): the best pooled exact
  text on real-val and synth-val-v2 (decision 17), ONNX with its parity on
  real-val, every crop suite through `scripts/score_reader.py` (both reads,
  pad 0, the frozen parser, no threshold), in PP-OCRv6's own layout
  (`ppocr.spec()`: BGR, batches at least 320 px wide and of one padded
  width, so a read depends on its own crop only).
- **Off the shelf:** the official ONNX file, scored the same way by the
  same job (a record, `m3-ppocrv6-off`, no training).
- **All runs** in GPU job `74592` on `cn6` at `4697863`, 2026-12-02.

**R3, written in `m3.py` before any run:** eligible are CRNN R2's arm
(its 3 seeds) and PP-OCRv6 fine-tuned (its 3 seeds) when each passes the
guard (its mean real-val exact text at most 1 point under CRNN `exp`'s,
R2's reference); then the highest mean right reads on store-val; within
the band (3), **the fewer milliseconds a crop on the laptop's CPU**. The
cluster never has that number, so the chain left R3 for S10.

**The laptop's milliseconds** (`laptop_ms.py`, its method fixed in its
docstring before the first measure): each reader's exported file, copied
from the cluster and checked by its SHA-256, on real-val's 187 crops
(byte-identical to the cluster's records), timed with `score_reader.py`'s
own call (both reads of each crop, batches of 64, the views cut before the
clock starts); 4 threads, the Apple M2's performance cores, as every
earlier laptop measure; a warm-up, then 5 passes with the readers taking
turns, so heat and background load fall on each alike; the median kept.
One pass set at 1 thread beside it, as a phone's browser may give one. The
CRNN is timed at seed 0 of R2's arm and PP-OCRv6 at the fine-tune's seed
0 (seeds share one network); off the shelf for the record. It writes
`results/runs/m3-laptop-ms.json`, `{"crnn": ms, "ppocrv6": ms}` at 4
threads, which `m3.decisions()` reads.

**Two checks beside it:** `count_macs.py` counts each file's multiply-adds
a read at 48 × 320 px from ONNX's shape inference (no inference run);
`s2_crops.py` (on the cluster) explains why off the shelf reads 172
real-val texts exactly here where S2 read 169.

**What we expected, written before any run** (the plan's table):

| Reader | real-val crops | store-val crops | store sideways | store dot-matrix |
|---|---|---|---|---|
| PP-OCRv6 small alone, untrained | high | above v3 | up with turning | low |
| PP-OCRv6 small, fine-tuned | the highest | the highest | up | up |

## Result

Rebuild with:

```bash
scripts/pull_cluster_results.sh
python experiments/m3-ppocrv6/laptop_ms.py          # once: R3's input (light, about 4 minutes on the laptop)
python experiments/m3-ppocrv6/count_macs.py
python experiments/m3-ppocrv6/summarise.py --write
```

and, on the cluster's login node (S2's crop files are there):

```bash
OMP_WAIT_POLICY=PASSIVE nice python experiments/m3-ppocrv6/s2_crops.py
```

<!-- results:start -->
**The rule**, worked out again here:

**R3: PP-OCRv6 fine-tuned.** Eligible: CRNN `all` (R2's arm) and PP-OCRv6 fine-tuned that pass the guard against CRNN `exp`'s mean real-val exact text (0.9697, at most 0.01 under it); then the highest mean right reads on store-val; within the band (3), the fewer milliseconds a crop on the laptop's CPU:

| Reader | store-val right, seeds 0 to 2 | mean | real-val exact, seeds | mean (share) | guard | ms a crop, laptop |
|---|---:|---:|---:|---:|---:|---:|
| CRNN `all` | 59, 60, 60 | 59.67 | 180, 179, 180 | 0.9608 | yes | 28.2 |
| PP-OCRv6 fine-tuned | 60, 60, 60 | 60.00 | 181, 182, 181 | 0.9697 | yes | 20.9 |

The decisions record (`results/runs/m3-decisions.json`) agrees.

**The fine-tunes** (each kept the checkpoint with the best exact text on real-val and synth-val-v2 pooled, decision 17):

| Run | Commit | Precision | Kept step | Its pooled exact | Minutes | Crops a second | Waiting for the loader | Infeasible crops | ONNX parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261202-164612-m3-ppocrv6-ft-s0 | 4697863 | bf16 | 14,058 of 15,625 | 0.887 | 17 | 2,362 | 0% | 2.7% | 1.0000 |
| 20261202-232402-m3-ppocrv6-ft-s1 | 4697863 | bf16 | 14,058 of 15,625 | 0.889 | 16 | 2,364 | 1% | 2.7% | 1.0000 |
| 20261202-234100-m3-ppocrv6-ft-s2 | 4697863 | bf16 | 14,839 of 15,625 | 0.888 | 16 | 2,367 | 0% | 2.7% | 1.0000 |

Off the shelf: `20261202-235749-m3-ppocrv6-off`, a record, no training, at 4697863: the official ONNX file (SHA-256 5435fd747c9e…).

**The crop suites**, mean of 3 seeds for the fine-tune and the CRNN:

| Suite | Reader | Crops | Exact text | CER | Right / wrong / none | No date to score |
|---|---|---:|---:|---:|---:|---:|
| real-val | off the shelf | 187 | 172 | 0.0216 | 175 / 5 / 3 | 4 |
|  | fine-tuned | 187 | 181.3 | 0.0058 | 179 / 2.3 / 1.7 | 4 |
|  | CRNN `all` | 187 | 179.7 | 0.0120 | 177.3 / 4 / 1.7 | 4 |
| real-val-rot | off the shelf | 187 | 172 | 0.0171 | 176 / 4 / 3 | 4 |
|  | fine-tuned | 187 | 181.7 | 0.0054 | 179.3 / 2 / 1.7 | 4 |
|  | CRNN `all` | 187 | 180 | 0.0086 | 178 / 3.3 / 1.7 | 4 |
| real-val-rot180 | off the shelf | 187 | 173 | 0.0179 | 175 / 4 / 4 | 4 |
|  | fine-tuned | 187 | 181.7 | 0.0045 | 179 / 2 / 2 | 4 |
|  | CRNN `all` | 187 | 179.3 | 0.0115 | 177.3 / 3.7 / 2 | 4 |
| synth-val | off the shelf | 2,100 | 1,591 | 0.1046 | 1,622 / 106 / 372 | 0 |
|  | fine-tuned | 2,100 | 1,894 | 0.0292 | 1,877 / 135.3 / 87.7 | 0 |
|  | CRNN `all` | 2,100 | 1,846.7 | 0.0340 | 1,838 / 205.7 / 56.3 | 0 |
| synth-val-v2 | off the shelf | 2,400 | 1,732 | 0.1184 | 1,759 / 123 / 518 | 0 |
|  | fine-tuned | 2,400 | 2,115.7 | 0.0341 | 2,088.7 / 184 / 127.3 | 0 |
|  | CRNN `all` | 2,400 | 2,090.3 | 0.0358 | 2,070.7 / 278 / 51.3 | 0 |
| store-val | off the shelf | 63 | 58 | 0.0154 | 58 / 0 / 2 | 3 |
|  | fine-tuned | 63 | 63 | 0.0000 | 60 / 0 / 0 | 3 |
|  | CRNN `all` | 63 | 62.3 | 0.0016 | 59.7 / 0 / 0.3 | 3 |
| store-train | off the shelf | 169 | 145 | 0.0403 | 122 / 4 / 12 | 31 |
|  | fine-tuned | 169 | 161.7 | 0.0071 | 135.3 / 1.3 / 1.3 | 31 |
|  | CRNN `all` | 169 | 159 | 0.0127 | 133 / 2 / 3 | 31 |

**synth-val** (300 crops a stratum): exact text (wrong reads, none)

| Stratum | off the shelf | fine-tuned | CRNN `all` |
|---|---:|---:|---:|
| clean | 262 (10, 23) | 290.7 (7.7, 3.3) | 282.7 (13.3, 3.7) |
| curved | 257 (10, 33) | 283.3 (19.7, 2.3) | 270 (31.7, 2) |
| dot-matrix | 135 (36, 124) | 229.7 (52.3, 20.7) | 211.7 (77.3, 12.3) |
| mixed | 172 (24, 97) | 238.7 (27, 37) | 235.7 (44, 21) |
| month-word | 250 (4, 35) | 289.3 (2, 7.7) | 284.3 (4.3, 8.3) |
| sideways | 268 (11, 17) | 292.3 (6.3, 4) | 289 (11.3, 2.3) |
| small | 247 (11, 43) | 270 (20.3, 12.7) | 273.3 (23.7, 6.7) |

**synth-val-v2** (300 crops a stratum): exact text (wrong reads, none)

| Stratum | off the shelf | fine-tuned | CRNN `all` |
|---|---:|---:|---:|
| dense-panel | 239 (9, 48) | 279.7 (12.7, 9) | 275.3 (22, 5.7) |
| embossed | 203 (13, 75) | 271.3 (18.7, 13.3) | 273.7 (25.7, 4) |
| glued | 264 (12, 25) | 290 (10.7, 5.3) | 285.7 (16, 3) |
| line-pair | 268 (12, 24) | 292 (8.3, 5.7) | 286 (14.7, 4) |
| nozzle-rows | 73 (37, 190) | 169.3 (81, 51) | 146 (124.7, 26.3) |
| upside-down | 262 (9, 23) | 289.3 (10.3, 2.3) | 286 (15.3, 0.7) |
| window | 283 (7, 12) | 299 (5, 0) | 296.3 (7.3, 0.3) |
| worn | 140 (24, 121) | 225 (37.3, 40.7) | 241.3 (52.3, 7.3) |

**The store by tag** (store-val: designs none of training's; store-train: the training crops the fine-tune and the CRNN saw):

| Suite | Tag | Crops (with a date) | off the shelf: exact; right / wrong / none | fine-tuned | CRNN `all` |
|---|---|---:|---:|---:|---:|
| store-val | all | 63 (60) | 58; 58 / 0 / 2 | 63; 60 / 0 / 0 | 62.3; 59.7 / 0 / 0.3 |
|  | clean | 27 (26) | 27; 26 / 0 / 0 | 27; 26 / 0 / 0 | 27; 26 / 0 / 0 |
|  | dot-matrix | 7 (6) | 6; 6 / 0 / 0 | 7; 6 / 0 / 0 | 7; 6 / 0 / 0 |
|  | sideways | 13 (13) | 10; 12 / 0 / 1 | 13; 13 / 0 / 0 | 12.7; 12.7 / 0 / 0.3 |
|  | small-print | 14 (14) | 13; 13 / 0 / 1 | 14; 14 / 0 / 0 | 13.7; 14 / 0 / 0 |
|  | other-face | 2 (1) | 2; 1 / 0 / 0 | 2; 1 / 0 / 0 | 2; 1 / 0 / 0 |
| store-train | all | 169 (138) | 145; 122 / 4 / 12 | 161.7; 135.3 / 1.3 / 1.3 | 159; 133 / 2 / 3 |
|  | clean | 54 (48) | 48; 44 / 0 / 4 | 52.3; 48 / 0 / 0 | 48; 44.7 / 0.7 / 2.7 |
|  | dot-matrix | 40 (34) | 29; 25 / 2 / 7 | 37.3; 31.3 / 1.3 / 1.3 | 38.7; 32.7 / 1.3 / 0 |
|  | sideways | 43 (32) | 36; 29 / 2 / 1 | 40; 32 / 0 / 0 | 40.3; 31.7 / 0 / 0.3 |
|  | small-print | 26 (20) | 26; 20 / 0 / 0 | 26; 20 / 0 / 0 | 26; 20 / 0 / 0 |
|  | other-face | 6 (4) | 6; 4 / 0 / 0 | 6; 4 / 0 / 0 | 6; 4 / 0 / 0 |

**Size and speed**:

| Reader | Parameters | ONNX file | Laptop, 4 threads: ms a crop, median (passes) | Laptop, 1 thread | Cluster, 24 threads of `cn6` | Reads as the cluster's |
|---|---:|---:|---:|---:|---:|---:|
| CRNN `all` (seed 0) | 4.55M | 18.2 MB | 28.2 (26.5 to 28.5) | 92.4 | 2.89 | 187 of 187 |
| PP-OCRv6 fine-tuned (seed 0) | 5.28M | 21.2 MB | 20.9 (20.1 to 21.5) | 60.4 | 4.17 | 187 of 187 |
| PP-OCRv6 off the shelf | the same network | 21.2 MB | 20.6 (19.9 to 21.1) | 59.8 | 4.33 | 187 of 187 |

The laptop: Apple M2, 4 performance cores, 8 GB, on battery, load average 1.8 before and 2.2 after; real-val's 187 crops, both reads each, batches of 64, 5 passes at 4 threads and 3 at 1 after a warm-up, the readers taking turns (2026-12-09T17:18:34, `f8020b9` with the script not yet committed).
<!-- results:end -->

## What it means

Trained and scored by GPU job `74592` on `cn6` at `4697863`, 2026-12-02;
timed on the laptop and summarised on 2026-12-09 (S10). Every fine-tune
trained in bf16 to its end, none stopped.

- **R3, by the rule: PP-OCRv6 fine-tuned.** Both readers pass the guard.
  On store-val they are level inside the band: PP-OCRv6 60 of 60 in every
  seed, CRNN `all` 59.7. The tie-break, the laptop's milliseconds, gives
  PP-OCRv6: **20.9 ms a crop against the CRNN's 28.2** at 4 threads (60.4
  against 92.4 at 1 thread), every pass apart. It also has the higher
  store-val mean, so both steps of the rule point the same way.
- **On the cluster the order is the other way.** On 24 threads of `cn6`
  the CRNN takes 2.9 ms a crop and PP-OCRv6 4.2; with the cluster's
  numbers the tie-break would have named the CRNN. The CRNN does about
  2.26 billion multiply-adds a read at 48 × 320 px (7 convolutions at
  full height, 64 to 384 channels), PP-OCRv6's convolutions about 1.0
  billion (`count_macs.py` on the official file; 13 of its nodes, in its
  attention, couldn't be sized, so its count is a floor). Many threads
  split the CRNN's large convolutions well; on 4 or 1 threads the amount
  of work decides. A phone has few cores, which is why R3 times on the
  laptop. Speed on the cluster doesn't carry to a small CPU.
- **Fine-tuning lifts PP-OCRv6 on every suite.** Real-val exact text 172 →
  181.3 of 187 and wrong reads 5 → 2.3; synth-val 1,591 → 1,894 of 2,100;
  synth-val-v2 1,732 → 2,116 of 2,400; store-val 58 → 63 of 63 texts and
  58 → 60 of 60 dates; store-train 145 → 161.7 of 169. Most of it comes
  early: the pooled exact text was 0.80 at 5% of the budget, 0.89 at the
  kept checkpoint.
- **Fine-tuning turns nones into reads: mostly right, some wrong.** On
  synth-val-v2 nones fall 518 → 127 while right reads rise 330 and wrong
  ones 123 → 184; on its nozzle-rows stratum exact text 73 → 169 and
  wrong 37 → 81. Off the shelf is the most cautious reader in M3: when it
  can't read print it writes something with no date in it.
- **Against CRNN `all`**, PP-OCRv6 fine-tuned reads more texts exactly on
  every suite (synth-val-v2 2,116 against 2,090, store-train 161.7 against
  159), though fewer on three strata: worn print (225 against 241.3),
  small print (270 against 273.3) and embossed (271.3 against 273.7).
  It makes **fewer wrong reads everywhere** (synth-val-v2 184 against
  278, synth-val 135 against 206, real-val 2.3 against 4) and answers none
  more (127 against 51). A wrong date is worse than none (CLAUDE.md), so this is the better
  trade even before R4's thresholds (S12). Store-val can't tell the two
  apart; store-train, which both trained on, barely (135.3 against 133
  dates right, 1.3 against 2 wrong).
- **Real-val's 172 here against S2's 169 is the crop files.** S2 cut its
  own crops (PNG, straight from the photo) and read them with PaddleOCR;
  S9 and the GPU job read S3's suite crops (the same boxes, stored as JPEG
  95 in LMDB) through the official ONNX file. The texts agree on 179 of
  187 crops, and the 4 whose score differs all move S3's way (3 more exact
  texts, 3 nones become right; wrong 5 in both). The job's own ONNX path
  reads S2's files 169 and S3's 172, the same 3 crops apart, so the reader
  and its runtime aren't the cause; the 4 crops are the same size in both
  (one is a pixel shorter). A borderline read flips on JPEG's small
  changes. So real-val's exact text moves by about 3 crops (1.6 points) on
  pixels nobody can see: the noise under the guard's 1 point.
- **The GPU node scores as the CPU nodes do:** off the shelf, the job on
  `cn6` and S9's check on `cn2` (job `74581`) read all 5,293 suite crops
  alike, confidences within 1.4e-6.
- **Against the expected table:** off the shelf "high" on real-val (175
  of 183 dates right, 172 exact); sideways "up with turning" (12 of 13
  right on store-val); dot-matrix "low" only where there are enough to
  see it (store-train 25 of 34; store-val's 6 all right). Fine-tuned "the
  highest" on real-val (179 dates right, level with CRNN `exp`'s 179) and
  on store-val (60 of 60).
- **Training:** 16 to 17 minutes a run (the plan said about 0.5 h), 2,365
  crops a second, never waiting for the loader: the GPU is the limit.
  2.7% of the drawn crops were too long for its 8 px frames (CLAUDE.md
  measured 2.5% of training crops). The kept checkpoints are at 90 to 95%
  of the budget. 5.28M parameters, a 21.2 MB ONNX file (the CRNN 4.55M and
  18.2 MB).

**Decision:** R3 is **PP-OCRv6 small, fine-tuned** (`m3-decisions.json`,
worked out on the laptop: the cluster never had the laptop's
milliseconds; a pull replaces that file with the cluster's, without R3,
and `m3.decisions()` gives it back). It is M3's reader for S12's pipeline
and the phone (M5). Which of its three seeds ships isn't a rule yet: S12
scores every run end to end. **S12 since** ([`m3-pipeline`](../m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation)): at
the owner's word seed 0 sets R5 and R6. Every seed's R4 is 0 (every read
kept). With M2b's detector at R6 (0.5) the fine-tuned runs read store-val
24 / 1 / 4 each and real-val 153 / 2 / 2 (seeds 0 and 1) and
151 / 4 / 2.

**Not checked here:** the speed in a phone's
browser (M5); the readers on the laptop's CPU at other widths than
real-val's; PP-OCRv6's attention in the multiply-add count; the laptop
measure on mains power (it ran on battery, low-power mode off).
