# M3: The date reader

Planned 2026-11-11, after a discussion with the owner the same day (the
three readers, the data, the baselines, the crop experiment). Status:
**in progress**; S1 done on the cluster 2026-11-12 (GPU jobs `73946` and
`73947` held; the main venv extended with M2b unchanged; `ocr-cpu`; the
models fetched and hashed; llama.cpp built; the CPU check passed on
`cn1`, its AMX variant set aside); S2 done 2026-11-13 (the crop
experiment, job `73956`: pad 0, turning kept by the owner's departure from
R1); S3 done 2026-11-13 (the crop shards, job `73958`: 698,988 crops in
8 piles, 4.7 GiB, every record checked); S4 done 2026-11-16 (the store
text frozen: 232 date boxes and 10 shelf-life phrases; the store's
piles, job `73965`: 410 crops, owner-only); S5 done 2026-11-16 (the
CTC decoder and CER, ONNX parity 1.0, the visibility cut-off 3.0 set by
eye on job `73966`'s sheets, the CRNN smoke passed in float32, job
`73971`; bf16 training on the CPU gives NaN, oneDNN's). **Paused
2026-11-22 for M2c** (`docs/m2c-live-boxes.md`: live date boxes on the
phone, time-boxed to three sessions); its GPU jobs stay held. **Resumed
2026-11-23, alternating with M2c** (M2c's S1 done; its Decision 1):
campus days, when the cluster is reachable, go to M3, home days to M2c's
laptop and phone slices. S6 done 2026-11-23 (PP-OCRv6's route is PyTorch,
all three conditions held, job `74157`; its ONNX path reads S2's crops as
PaddleOCR did on 96.6%, PaddleX's own processing on 100%: M3's rules kept
by the owner). S7 done 2026-11-30 (the VLM set, 23,685 examples, job
`74160`; the loop's CPU smoke and its adapter through llama.cpp, job
`74164`; our GGUF byte-identical to the official one and, in bf16, reading
50 of 50 real-val photos as the HF model, job `74163`; the untrained rows,
job `74165`: expiry right / wrong / none 124 / 9 / 24 on real-val, 10 / 9 /
11 on store-val, the mfg named as the expiry). **Changed 2026-11-30**,
agreed with the owner after S7: the VLM gains a crop arm beside its photo
arm, and the photo arm's answers a grammar (decisions 23 to 26, slice
S7b). S7b done 2026-12-01 (the crop arm's code and its untrained rows:
S2's store crops 189 / 4 / 5, the most of the three readers, real-val's
165 / 9 / 9; the photo arm held to the grammar names an expiry on every
photo that has one, right or wrong: real-val 140 / 17 / 0, store-val
13 / 17 / 0; jobs `74537` to `74541`). S8 done 2026-12-01, laptop only
(roles, the strip and the pipeline: the plan's role measure reproduced;
with true reads the rules answer 62 / 0 / 2 on the 64 training photos
that print an expiry and claim nothing on the 8 that show none; the strip
at decision 12's 12 heights held an estimated 4 of the 8 derived phrases,
so the owner lengthened it to 24, which holds 7, none wrong;
`score_pipeline.py` ready for S12). S9 done 2026-12-02 (the chain and
the rules in `e3d6189`, committed before any M3 run trains; the cluster's
dry run shows the CRNN smoke ready; **the held GPU jobs `73946` and
`73947` were cancelled by the cluster's root on 2026-12-01**, so none was
released: at the owner's word **GPU job `74592` was submitted that day,
not held**; it waits behind older jobs. A CPU rehearsal of the chain's
CRNN smoke and scoring passed (job `74600`), and the CRNN's other runs now
wait until seed 0 reads (`4697863`, the commit the job runs). Next: its
runs, then S10. **S10 done 2026-12-09** (job `74592` ran all 18 training
and 13 scoring tasks at `4697863`, none failed or retried, bf16 throughout;
band 3, **R2 `all`**, **R3 PP-OCRv6 fine-tuned**, on the laptop's
milliseconds, where the CRNN is the slower reader: 28.2 ms a crop against
20.9; the tables in `m3-crnn-data` and `m3-ppocrv6`). **S11 done
2026-12-09** (CPU jobs `74823` to `74827` at `420d748`: both adapters
merged and converted, the projector byte-identical, Q8_0 reading as the HF
model on 49 of 50 photos and 367 of 374 crop reads; **the photo arm
fine-tuned** real-val 151 / 5 / 1, store-val 27 / 3 / 0, the grammar
changing none of its answers, R4 0.621; **the crop arm fine-tuned** reads
less well than both small readers on every public suite, with far more
wrong reads (synth-val-v2 514 against PP-OCRv6's 184), and ties them on
the store, R4 0.6537; the table in `m3-vlm`). **R6's reading settled
2026-12-11** by the owner: the most right reads on store-val alone,
real-val keeping its cap on wrong reads. **S12 done 2026-12-14** (CPU jobs
`74901` at `2cd9a6e` and `74907` at `20d812c`, both detectors at once at the owner's word: R4 for
all 17 reader configurations from the crop suites; with M2's stand-in no
threshold keeps store-val's wrong reads within B's 2, so R5 and R6 are
undecided; with M2b's `n1280-ft-s0` **R6 0.4 and the strip goes** (0.5,
then 0.7 when the sweep went on to 0.9, then 0.4 under the owner's tie
rule of 2026-12-14: fewer wrong reads first), R3's reader reading
store-val 24 / 0 / 6 against B's 24 / 2 / 4; the tables in
`m3-pipeline`). Next: S13, the final test.
M2b is done
(2026-11-21): the M2b detector is
`n1280-ft-s0` at `threshold_store` 0.1641; every slice here that needs
one of M2b's outputs says so. The learnings
guide (`learnings/m3.md`) is written separately, later, as for M2.

**Goal.** Read the expiry date on a photo: find every date (M2b's
detector), read each one (a reader trained on cropped dates), tell the
expiry from the other dates (rules on the detector's keyword boxes), and
do it with **no more wrong reads than baseline B**, the reader this project
grew out of. Three readers, each with its own job:

| Reader | Its job | Why |
|---|---|---|
| **CRNN + CTC**, written here, walked through with the owner | learn how text reading works; the reader built from nothing | a fair "from scratch" arm, and the code the others reuse |
| **PP-OCRv6 small**, fine-tuned | the reader for the phone | the same family as the baselines' own reader, four generations on, pretrained on real text |
| **Qwen3-VL-2B** in two arms, each untrained and LoRA fine-tuned: on whole photos, and on the CTC readers' crops (decision 23) | the heavy comparison for the portfolio, and the question of reading against understanding | on photos it needs no detector and can work out a shelf-life expiry; on crops it reads what the CTC readers read, so the two arms tell its reading from its understanding of the pack |

**Done when.** `results/m3_reader.md` reports, from the run records
alone:

- **the crop experiment** (S2): the untrained readers on hand-drawn date
  boxes, the full pipeline against the recogniser alone, and the padding
  and orientation chosen;
- **the readers on the crop suites**: the CRNN's three data arms (3 seeds
  each), PP-OCRv6 off the shelf and fine-tuned, by stratum and tag, with
  size and milliseconds a crop;
- **the VLM in two arms** (decision 23): on whole photos, untrained and
  fine-tuned, its answers free and held to a grammar (decision 25), on the
  validation photos; on crops, untrained and fine-tuned, on every crop
  suite beside the CTC readers, with size and seconds a read;
- **reading against understanding** (decision 23): on the same photos, the
  pipeline with the VLM reading its crops against the VLM on whole photos,
  photo by photo, by tag;
- **the M3 reader end to end on store set v2, scored once**: right, wrong
  and none by tag, with derived expiries and `other-face` photos apart,
  by pack design seen or unseen, next to baselines A, B and C (C: the
  detector plus the untrained PP-OCRv6) and both VLM arms, with a table of
  where each photo was lost; and once on ExpDate test.

---

## What earlier milestones tell us

### The bar: baselines A and B

From M0 (`results/m0_baselines.md`): **right** is the exact date, **wrong**
any other date, **none** no date.

| | n | A right | A wrong | A none | B right | B wrong | B none |
|---|---:|---:|---:|---:|---:|---:|---:|
| ExpDate test (marked expiry) | 655 | 502 | 28 | 125 | 57 | 6 | 592 |
| Store v1, readable expiry | 87 | 49 | 12 | 26 | 60 | 2 | 25 |

M0's per-photo records, split by M2b's v1 split (read 2026-11-11,
`data/store/runs/`, nothing re-run):

| v1 part | scored | A right / wrong / none | B right / wrong / none |
|---|---:|---|---|
| v1-train | 62 | 28 / 10 / 24 | 40 / 0 / 22 |
| v1-val | 25 | 21 / 2 / 2 | 20 / 2 / 3 |

- **B is careful.** Two wrong reads in 87, none on v1-train. A wrong date
  is worse than none, so M3's bar is B's wrong-read rate first and its
  right reads second.
- **v1-val is small and easy.** A reads 21 of its 25 expiries. One photo
  moves it by 4 points, so it can't separate readers by itself; the crop
  suites below carry those choices, and v1-val sets operating points.
- On `other-face` photos (no expiry in frame) A returned a date for 4 of 12
  on v1, B for none: any date there is a wrong read.

### What the detector hands the reader

On v1's 81 expiry dates in frame (M2, `results/m2_detector.md`), M2's
detector (`gen-rot-1280`, mean of 3 seeds) keeps **46** (39–53) at its
threshold and boxes **70.3** at some confidence; by tag, dot-matrix 19 of
20, clean 19 of 31, small print 5.3 of 15, sideways 2.7 of 15. A reader
can only read what it is handed: behind M2's threshold even a perfect
reader gets about 57%, under B's 69%. M2b is lifting this (store photos in
training, gen-v2, a store-chosen threshold). M3 takes M2b's detector as it
comes, and gives itself the best chance of using it:

- **M3 chooses its own detector threshold, end to end** (R6): low enough to
  pass the doubted boxes, with the reader and the parser rejecting what
  isn't a date. M2b's F2 threshold was chosen for finding boxes, not for
  reading them.
- **The reader is scored twice:** alone, on the hand-drawn boxes, and end
  to end, on the detector's boxes, so a miss is put on the right stage.

### Why off-the-shelf OCR failed on crops

CLAUDE.md's lesson: RapidOCR read **25 of 44** dates from hand-drawn
crops against **31 of 44** from the whole photo. Scanify's own test
(`backend/tests/ocr_expiry/test_03_crop_strategies.py`, read 2026-11-11)
shows what was measured:

- the crops were **loose date panels** (the whole batch, MFG and expiry
  block), fed to **RapidOCR's full pipeline**: its own text detector, its
  angle classifier, then its recogniser;
- Scanify's notes give two causes: the **text detector collapsed** on the
  crops (one photo: 56 text boxes on the whole image, 7 on the crop, the
  MFG and EXP lines missed though fully inside), and **over-magnified
  text was misread** (`:23/07/2027` from the photo, `X : 23.0712027` from
  the crop).

RapidOCR 1.2.3's own config (in the laptop's venv, read 2026-11-11) shows
why:

- its models are **PP-OCRv3** detection and recognition, with the
  mobile v2.0 angle classifier;
- the detector resizes with `limit_type: min`, `limit_side_len: 736`:
  **any image whose short side is under 736 px is enlarged until it is
  736 px**. A 400 × 150 px panel is blown up about five times, far beyond
  the text sizes the detector was trained on;
- an image **30 px high or less, or wider than 8:1, skips the detector**
  and is read whole (`min_height: 30`, `width_height_ratio: 8`);
- the recogniser resizes every line to **48 px high**, keeping its aspect,
  normalises to `(x/255 − 0.5)/0.5`, and sorts a batch by aspect first.

So the lesson holds for the full pipeline on loose panels. **Nobody has
tried a tight date box given straight to the recogniser.** S2 does, before
anything is trained, because the answer decides how every crop in M3 is
cut and gives the untrained readers' honest numbers.

### What the store photos hold

Measured 2026-11-11 on the frozen labels with M2b's splits (scratch
scripts; S8 made the role numbers reproducible:
`experiments/m3-pipeline/measure_roles.py`, and S8's record). Design facts
come from the training parts only; validation is counted, not looked into.

| | Photos | Date boxes | expiry | mfg | other |
|---|---:|---:|---:|---:|---:|
| v1-train | 70 | 146 | 56 | 65 | 25 |
| v3-train | 10 | 21 | 8 | 10 | 3 |
| **training** | **80** | **167** | 64 | 75 | 28 |
| v1-val | 29 | 53 | 25 | 26 | 2 |
| v3-val | 5 | 9 | 4 | 5 | 0 |
| **validation** (`store-val`) | **34** | **62** | 29 | 31 | 2 |

The 4 dates M2b's keyword review found unboxed (`added_dates`, labelled
`other`) come on top. Keyword boxes: 340 in `v1_keywords.json` (M2b's plan
says 341; not looked into) and 61 in v3's. In the training part: 92 `due`,
137 `prod`, 82 `code`.

**Expiry formats** in training (72 photos with an expiry): `DD/MM/YYYY`
27, `MON YYYY` 13, `Month YYYY` 9, relative 8 (24 months from mfg 4, one
year 2, 18 months 2), `DDMMYYYY` 4, `DD/MM/YY` 3, `YYYYMMDD` 2, and one
each of `MM/YYYY-MM/YYYY`, `DD-MM-YYYY`, `DD Month YYYY`, `YYYY.MON.DD`,
`MON-YYYY`, `MM/YYYY`. Expiry years: 2025 2, 2026 12, 2027 43, 2028 12,
2029 2, 2031 1 (2025-06-18 to 2031-04); mfg dates 2023-06-19 to
2026-08-04. A derived expiry is the mfg date plus the shelf life, the day
kept when printed (`2025-01-10` + 24 months = `2027-01-10`; `2024-12` + 18
months = `2026-06`).

**Which dates a training photo shows:**

| Shows | Photos |
|---|---:|
| the expiry and the mfg date (some with other dates) | 62 |
| the expiry only | 2 |
| an mfg date (some with other dates), no expiry: 8 derived, 4 `other-face` | 12 |
| no date (`other-face`) | 4 |

So **"the latest date is the expiry" is right on the 62 and wrong on the
12**: on 15% of photos it would report a manufacture date as the expiry.
Something must veto it there.

**A keyword-role rule, as a first measure** (each upright expiry or mfg
box takes the class of the nearest `due` or `prod` box to its left on its
line, or else just above it):

| True label | Rule says right | wrong | nothing found |
|---|---:|---:|---:|
| expiry (50 upright boxes) | 39 | 3 | 8 |
| mfg (58 upright boxes) | 40 | 8 | 10 |

31 tall boxes (14 expiry, 17 mfg) were left out: a sideways date's line
runs up or down the photo, and which way is only known once S4 records
each box's turn. A keyword role decides badly (8 mfg dates sit beside a
`due` word), but **vetoes well**: the expiry is always the latest printed
date, so roles are only needed to say "this latest date is a manufacture
date" (decision 11).

### What ExpDate and the generator hold

- **ExpDate's Products sets carry the text of every date**: in real-train
  without real-val, 1,057 dates on 937 photos (819 with one date, 116 with
  two, 2 with three); in Products-Synth, 16,674 dates on 11,858 photos.
  **ASCII only** in both (0 of 17,731 texts has another character). Real
  texts are 8 to 11 characters (median 10); their boxes are 20, 29 and
  43 px high (10th, 50th, 90th percentile), about 5.5 times as wide. 28
  real texts are a month and day with no year (`02.18`); 4,880 synthetic
  ones fall outside `dates.YEARS` (2010–2014) or are month and day.
- **The test split marks the expiry** (`exp`, with its day, month and year
  parts); train and synth don't. Training targets that need a role (the
  VLM's) get it from the keyword rule, and ExpDate test, once, shows how
  far that rule agrees with ExpDate's own marks.
- **real-val**: the 165 validation photos (187 dates), taken out of
  real-train by the YOLO conversion.
- **gen-v2-sample** (500 photos, set seed 6): 1,183 dates (2.4 a photo:
  623 expiry, 498 mfg, 62 import), 580 `due`, 526 `prod`, 265 `code` and
  360 class-less tokens (shelf-life phrases, prices, unit prices, phone
  numbers, barcode digits, separators), each with its text and pixel box;
  39 date formats (the commonest `Month YYYY` 114, `MM/YY` 72, `MM/YYYY`
  66, `DDth Month YYYY` 59); blocks upright 312, sideways 201, tilted 105,
  upside down 69, each with its quarter turn. Its characters: space,
  `& ( ) , - . / :`, digits, letters, `|`. At 200,000 photos that is about
  473,000 date crops and 144,000 class-less ones, every one with exact
  text.

### Checked and refuted (don't re-learn them)

- *"ExpDate's transcriptions hold Korean."* No: every one is ASCII.
- *"The latest date is the expiry."* Not on the store: 12 of 80 training
  photos show dates but no expiry.
- *"Crops hurt any reader."* Only measured for RapidOCR's full pipeline on
  loose panels (above); S2 measured the recogniser alone: on tight boxes of
  v1's 81 expiries it reads 70 (RapidOCR) and 78 (PP-OCRv6), none wrong,
  against A's 49 and B's 57 from the whole photo.

---

## How M3 reads a photo

```
photo, upright, at most 1,600 px on its long side
  → detector (M2b's, at M3's own threshold): date boxes + due/prod/code boxes
  → each date box cut with S2's padding
  → turned upright: a wide box read at 0° and 180°, a tall box at 90° and 270°;
    the read that holds a date wins, then the more confident
  → reader: characters + a confidence
  → parser (reader/parse.py, on dates.py): the dates in it, or none
  → roles: a date beside a due word is an expiry, beside a prod word an mfg date
  → the expiry: the latest date, unless its role says it is a manufacture date
  → no expiry, but an mfg date and a shelf-life phrase after the due word:
    the expiry worked out (by R5)
  → a plausibility check against the photo's month
  → the expiry, or none
```

The VLM works in two arms (decision 23). Its **crop arm** takes the
reader's place above: the same crops, the same two reads, the parser
judging. Its **photo arm** takes the same photo and answers `{expiry, mfg}`
itself, held to a grammar (decision 25): no detector, no parser, no rules.
The same model with and without the pipeline: that is what it is there to
test.

---

## What we expect (written before any run)

| Reader | real-val crops | store-val crops | store sideways | store dot-matrix | derived expiries | `other-face` wrong reads | v2 end to end against B |
|---|---|---|---|---|---|---|---|
| RapidOCR full pipeline on crops | middling | low | low | low | — | — | — |
| RapidOCR recogniser alone (PP-OCRv3) | high | middling | up with turning | low | — | — | — |
| PP-OCRv6 small alone, untrained | high | above v3 | up with turning | low | — | — | C: below B |
| CRNN `exp` | high | low (formats, month words) | middling | middling | none read | few | below B |
| CRNN `exp+gen` | high | clearly up | up | up | strip reads some | few | about B |
| CRNN `all` | high | a little up (within the band, likely) | up | up | | few | about B |
| PP-OCRv6 small, fine-tuned | the highest | the highest | up | up | | few | above B in right reads, if M2b's detector finds most expiries |
| Qwen3-VL-2B on photos, untrained (free output) | high on clean print | middling | middling | low | some right | **more** (calls an mfg the expiry) | below B |
| Qwen3-VL-2B on photos, fine-tuned | high | high | up | middling | the most right | few | about B or above, slow |
| *Added 2026-11-30 (decisions 23, 25): after S7's untrained photo rows, before any crop-arm or fine-tuned run* | | | | | | | |
| Qwen3-VL-2B on photos, untrained, grammar | right up from free output (S7's nones were mostly dates as printed), wrong up too | the same | middling | low | some right | more | below B |
| Qwen3-VL-2B on crops, untrained | high | above PP-OCRv6 untrained on month words and rare formats, about it elsewhere | up with turning (it may read some as cut) | middling | the strip reads the phrase | few | about C |
| Qwen3-VL-2B on crops, fine-tuned | high | about PP-OCRv6 fine-tuned | up | up | the strip reads most | few | about PP-OCRv6's pipeline, hundreds of times slower a read |

For the photo arm, the crop columns mean its validation photos.
**Reading against understanding** (decision 23; written 2026-11-30,
before any crop-arm run): on the crop suites the fine-tuned crop arm reads
about as well as fine-tuned PP-OCRv6, better on month words and rare
formats, no better on dot-matrix, and with more wrong reads on worn print,
where a language model fills a digit in. On the same photos, the pipeline
with the crop arm beats the photo arm on small print and dot-matrix (a
crop gives the date its whole input; a 1,600 px photo gives it a sliver),
and the photo arm beats the pipeline on derived expiries and on telling
the expiry from the mfg date (it sees the keywords and the layout).
`other-face` photos should answer none either way once fine-tuned.

If fine-tuning lifts store-val but not v2's unseen designs, the readers
learned packs rather than print: a finding, written up as one. If no
reader beats B end to end, the table of where photos were lost says
whether the detector or the reader held it back.

---

## What we start from

| Fact | Where it comes from | What it means for M3 |
|---|---|---|
| Baselines on v1, and by v1's split (tables above) | M0's run records, split 2026-11-11 | B's wrong-read rate is the bar; v1-val alone can't separate readers |
| M2's detector keeps 46 of 81 store expiries, boxes 70.3 | M2 | the reader must cope with the detector's doubted boxes |
| RapidOCR 1.2.3: PP-OCRv3; its detector enlarges any image with a short side under 736 px; 48 px recogniser input | its `config.yaml` | why crops failed; S2 tests the recogniser alone |
| Scanify's crop test: 31 of 44 whole, 25 of 44 on loose panels | Scanify `test_03_crop_strategies.py` | the lesson covers the full pipeline only |
| ExpDate's real and synthetic dates all carry text; ASCII only | checked 2026-11-11 | 17,731 date crops with text, for free |
| Store: 167 training date boxes on 80 photos, 62 validation boxes on 34 | frozen labels, M2b's splits | store crops are few: weighted, design-balanced |
| Store labels hold each expiry's and mfg's **value** (`2027-03`), not its printed text; other dates hold nothing | `store.py` | the owner types the text (S4) |
| 12 of 80 training photos show dates but no expiry | frozen labels | roles must veto the latest date |
| gen-v2's sidecar: every token's text, class, pixel box, role and date parts; every block's quarter turn | `gen_v2_sample.jsonl` | generated crops with exact text, turned upright exactly |
| gen-v2 isn't made on the cluster yet | M2b's status (S9's job next) | S3 waits for it, or runs the other piles first |
| The store export on the cluster: v1 and v3 upright at ≤1,600 px, each photo's box labels in label-file order | M2b S6, `store_train.write_export` | store crops come from it; a small `text.json` joins it |
| PP-OCRv6 small recogniser: about 5.2M parameters, 20.4 MB, input 3 × 48 × 320, CTC head (an NRTR head guides training only), ONNX and safetensors on Hugging Face, pretrained `.pdparams`; training config `configs/rec/PP-OCRv6/PP-OCRv6_small_rec.yml` (Adam, cosine, lr 5e-4, batch 128, max 25 characters) | PaddleOCR docs and repo, HF cards | S6 checks the route |
| `paddlepaddle-gpu==3.2.0` from the `cu126` index needs driver ≥ 550.54.14 (ours: 560.35.05); PP-OCRv6 in `transformers` ≥ 5.8 is documented for inference only | PaddleOCR install docs | Paddle training is possible; a PyTorch fine-tune must be proved first |
| Qwen3-VL-2B: `transformers` ≥ 4.57, one visual token per 32 × 32 px, an official GGUF (Q8_0 1.83 GB, mmproj F16 819 MB) for llama.cpp; converting a fine-tuned copy isn't documented | Qwen's model cards and repo | S7 proves the GGUF path on the untrained model first |
| The cluster couldn't be reached from off campus on 2026-11-11 (ssh timed out) | | S1 reads the queue before submitting |
| The laptop (8 GB) heats up on long CPU runs | owner, 2026-11-11 | CPU work runs on the cluster's `short` partition; only v2's one-off scoring runs on the laptop |
| QOS: 2 running, 5 submitted per user, CPU jobs included; M2b holds 2 GPU jobs and will submit S9's CPU job | `CLAUDE.md` | M3 holds 1 or 2 GPU jobs (S1's rule) |
| S7: the untrained photo arm reads 124 / 9 / 24 on real-val, 10 / 9 / 11 on store-val; 23 of real-val's 24 nones and 10 of store-val's 11 are dates written as printed; 8 of store-val's 9 wrong reads are the mfg date | S7's record | the grammar (decision 25); fine-tuning aims at roles |
| S7: a merged adapter converts; exactly the 196 LoRA tensors move and the projector stays byte-identical | S7's smoke | one projector file for every VLM file (decision 24) |
| S7: the untrained photo arm takes 7 s a real-val photo and 12 a store-val one on 24 CPUs; the CTC readers take 2 to 8 ms a crop | S6, S7 | the crop arm's CPU scoring is sized from a smoke first (S7b) |

---

## Decisions

Each comes with its reason. **(new)** marks a choice not written down
before; **(changes X)** a departure from an earlier decision.

1. **(changes `CLAUDE.md`'s M3 row: "a recogniser … or a small VLM")
   Three readers, both kinds.** CRNN + CTC (from scratch, its decoder
   walked through with the owner), PP-OCRv6 small (fine-tuned, the phone candidate),
   Qwen3-VL-2B (the heavy comparison). Dropped, agreed with the owner:
   **TrOCR** (the same job as the CTC readers at 61M to 334M parameters,
   slow and hard to run in a browser, and a decoder writing one character
   after another can fill in one it never saw); **PP-OCRv5** (v6 replaces
   it; comparing two versions of one model teaches nothing); **SmolVLM**
   (weak at reading, OCRBench 52.6), **Florence-2** (older),
   **PaddleOCR-VL** (built for documents). SVTR isn't a separate arm:
   PP-OCRv6's recogniser is a PPLCNetV4 backbone, a light SVTR neck and a
   CTC head; CRNN is that family's classic ancestor. Since 2026-11-30 the
   VLM works in two arms (decision 23).
2. **(new) The detector proposes, the reader and parser filter.** The
   pipeline above; M3 chooses its own detector threshold end to end (R6).
3. **(new) Every photo is read at most 1,600 px on its long side**, shrunk
   as the store export shrinks (`store_train.export_image`), on both
   machines. The cluster's store copies are already that size, the laptop
   makes v2's the same way, and a phone's preview frame is about that
   size. Crops are cut from that image, not from the detector's 1,280 px
   input.
4. **(new) Crops are cut once, with a margin, and stored upright.** Each
   crop keeps half its box's short side of margin on every side, is turned
   upright by its known turn (a generated block's quarter, a store box's
   typed turn; ExpDate's are upright), is shrunk so its box is at most
   64 px across its short side (never enlarged), saved as JPEG 95, and
   goes into an LMDB file per pile with its text and box. The padding the
   reader sees is cut from the margin at load time, so S2's choice of
   padding never needs new crops. Why LMDB: the cluster opens a file in
   about 25 ms; 700,000 crop files would cost hours a pass, one LMDB file
   nothing.
5. **(new) The crop experiment comes first** (S2, a CPU job): the untrained
   readers on hand-drawn date boxes, the full pipeline against the
   recogniser alone, three paddings, with and without turning tall crops.
   Its question and its rule (R1) are written before it runs, and the
   owner's guess goes into its README first.
6. **(new) The owner types the store dates' text** (S4): every date box of
   v1 and v3, training and validation, gets its printed text and its turn
   (0°, 90°, 180°, 270°), and on photos that print a shelf life the phrase
   gets a box and its text. Proposals come from S2's reads. Checked
   against the frozen values, frozen with a hash. v2 gets nothing new: its
   frozen expiries score it.
7. **(new) Three piles, three arms, each trained from the same start.**
   Piles: **ExpDate** (real-train without real-val, and Products-Synth),
   **gen** (gen-v2's crops), **store** (v1-train and v3-train). Arms:
   `exp`, `exp+gen`, `all`. Separate runs, not a chain: a model trained on
   one pile and then another forgets part of the first, and the order
   changes the result, so a gain couldn't be put on the data. `all` minus
   `exp+gen` is what store crops add; `exp+gen` minus `exp` what the
   generator adds. Runs: CRNN all three arms, 3 seeds each; PP-OCRv6 off
   the shelf, and `all` with 3 seeds; Qwen untrained, and fine-tuned once
   on its own set from the same three sources (whole photos and panels,
   decision 18), one seed, as each run costs hours. Decision 23 adds the
   VLM's crop arm: untrained, and fine-tuned once on `all`, one seed.
8. **(new) gen-v2 only, not M2's gen50k.** The same generator with more
   kinds of print (worn, missing dot rows, laser windows, embossed) and
   the store's sizes. For a reader, gen50k adds nothing gen-v2 lacks.
9. **(new) Generated crops include non-dates.** Codes and class-less
   tokens of at least 3 characters (prices, unit prices, phone numbers,
   barcode digits, shelf-life phrases) go in with their text. Run at a low
   threshold, the detector hands the reader barcode digits and prices; a
   reader that has only seen dates would bend them into a date. One that
   reads them as they are leaves the parser to reject them.
10. **(new) One character set.** Digits, the 26 letters, space and
    `. / - : , ( ) & |`; anything else becomes `?`. The CRNN folds case
    (`Jan` and `JAN` read alike, 26 fewer classes); PP-OCRv6 keeps its own
    dictionary and case. Every score folds case and runs of spaces.
11. **(new) Roles veto; the latest date decides.** The expiry is the latest
    printed date, since mfg, packing and import dates come before it. So
    the rule is: take the latest valid date; if a `prod` word sits beside
    it (or `MFG`, `PKD`, `IMPORT` is inside its own read), it is a
    manufacture date and the answer is none; if it is the photo's only date,
    has no role, and falls before the photo's month, none too. Then the
    shelf-life strip (12) and the plausibility check (13). On the training
    photos with true reads, this answers right on the 62 that show both
    dates, unless an expiry wrongly takes a `prod` role (3 of 50 upright
    expiries: none, not wrong). On the 12 without an expiry it answers
    none wherever the latest date carries `prod` or is a lone date before
    the photo's month; 4 of them also show an "other" date, whose value
    S4's text gives, so S8 measures those. A role-deciding rule could turn
    the 8 mfg dates beside a `due` word into wrong reads. A learned role
    model goes to Later.
12. **(new) The shelf-life strip.** When no expiry comes out but an mfg
    date was read and a `due` word has no date after it, the strip after
    that word (on its line, 24 times its height long) is read; a phrase
    like `24 months from Mfg.` or `1 Year from Mfg. Dt.` plus the mfg date
    gives the expiry. Kept only by R5. 8 of v2's 74 expiries (and 8 of the
    72 in training) are derived: without the strip the CTC pipeline
    answers none on all of them, honestly but without credit. **(Changed
    2026-12-01 by the owner, after S8: 12 heights → 24.)** S8 found 12
    heights held an estimated 4 of the 8 derived training phrases, one
    design's `… 24 MONTHS FROM DATE OF MANUFACTURE` cut short; 24 holds 7,
    none wrong (S8's record). The cost: a strip about 17 times as wide as
    high, which the CRNN squeezes past 10:1 and PP-OCRv6 doesn't.
13. **(new) A plausibility check, fixed now, not tuned:** an expiry more
    than 24 months before the photo's month, or more than 120 months after
    it, is dropped as a candidate. The photo's month comes from its EXIF
    (store photos; `text.json` carries it for the cluster), and the live
    app knows today's date. ExpDate photos have no date, so the check is
    off for them. It catches `08/2027` misread as `08/2021`; v1-train's
    earliest expiry (2025-06) sits inside it.
14. **(new) Orientation by reading.** A wide crop is read at 0° and 180°,
    a tall one at 90° and 270°. The read that holds a date wins; if both
    do, the more confident. Upside-down digits rarely make a date
    (`2026` turned is `9202`), so the parser is the judge. S2 checks it on
    the tall crops; a learned orientation classifier goes to Later.
15. **(new) One confidence per read, one operating point per reader.** For
    a CTC reader, a read's confidence is its **least sure character** (the
    lowest of its characters' probabilities), because one wrong digit is
    the danger; the mean is recorded beside it. For the VLM's photo arm,
    the lowest token probability inside the expiry's value; for its crop
    arm (decision 23), its read's least sure token, as for a CTC read. R4
    sets each reader's threshold on validation.
16. **(new) Score what ships.** Every CTC reader is scored as an ONNX file
    through ONNX Runtime, with one shared pre- and post-processing (the
    shared decoder), on both machines; the VLM as GGUF (Q8_0, one file an
    arm and one projector: decision 24) through llama.cpp. PyTorch and
    Paddle train; they never score a reported number. Parity checks (S5,
    S6, S7) show the exported file reads as its training framework does.
17. **(new) Checkpoints by the public suites, runs by the store.** A run
    keeps its checkpoint with the best exact-text accuracy on real-val and
    synth-val-v2's crops pooled (scored every 5% of its budget). store-val
    is never seen by a run; it decides between runs (R2, R3). The VLM's crop
    arm keeps its checkpoint the same way, scored every 20% (decision 23);
    its photo arm keeps its last (S7).
18. **(changes CLAUDE.md's `{expiry, mfg, format}`) The VLM answers
    `{expiry, mfg}`.** `format` is never scored and costs tokens. It sees
    whole photos (ExpDate's and the store's), and for generated photos a
    panel cut round one generated block, because a whole generated photo
    also shows its background's own dates and two products' expiries
    can't both be "the" expiry. LoRA on the language model only, the vision
    tower frozen; our own training loop on `transformers` and `peft`, not
    the Qwen repo's script (pinned to torch 2.6) or TRL (no Qwen3-VL LoRA
    example), so the owner sees what supervised fine-tuning is: the loss
    on the answer's tokens only. Decision 23 adds a crop arm, and decision
    25 holds this arm's scored answers to a grammar.
19. **(new) Baselines on v2, once:** A and B (never run on v2), and **C**:
    M2b's detector, PP-OCRv6 small untrained (recogniser alone, S2's
    recipe), M3's parser and rules. C against the fine-tuned reader is
    exactly what training the reader adds.
20. **(changes M2b's final test, which scored ExpDate test on the laptop)
    ExpDate test is scored once on the cluster's CPUs**: 665 photos
    through the detector and a 2B VLM would heat the laptop for an hour.
    v2 stays laptop-only, scored once at the end, about 15 minutes.
21. **(new) M2b's detector is an input, not a choice.** M3 uses what M2b's
    R3 and R4 pick. Until then M2's `gen-rot-1280` seed 0 stands in for
    building and checking the pipeline, and **R6 is run again** with
    M2b's detector before the final test. While designing M3, nobody opens
    M2b's per-photo v2 results: only its totals.
22. **(new) GPU work first.** S1 holds the GPU job(s) before any code; S9
    releases them once the first runs' data and code exist.

Decisions 23 to 26 were agreed with the owner on 2026-11-30, after S7 and
before any fine-tuned run:

23. **(changes decision 18, which gave the VLM whole photos only, and
    Later's "the VLM on detector crops") The VLM reads crops too: a second
    arm.** Against the pipeline, the photo arm changes two things at once,
    the model and the approach (no detector, no rules), so a win or a loss
    can't be put on either. The **crop arm** holds the approach: Qwen3-VL-2B
    *transcribes* the crops the CTC readers read (prompt: write the text
    exactly as printed), with R1's padding, decision 14's two reads and the
    frozen parser after it; it is trained on the CTC readers' own stream
    (`data.Mix` over `all`, `data.augmented_view`), keeps its checkpoint as
    decision 17 says, and takes R4 like any reader. Two questions then come
    apart. On the crop suites: which model **reads** print best, and at
    what cost. On the same photos: which **understands** the pack better,
    the pipeline with the VLM reading its crops or the VLM on the whole
    photo, the same model with and without the detector and rules. A
    transcription, not a date: asking a crop for an ISO date would mix
    reading with interpreting, and the parser would no longer be shared.
    One fine-tune, one seed, `all` only: the CRNN's three arms already
    answer the data question, and a VLM run costs hours. In the pipeline
    every reader works at one detector threshold (R6's, chosen for R3's
    reader), so between readers the reader is the only difference.
24. **(new) Two adapters, one projector.** Each arm trains its own LoRA from
    the same base and recipe, so each answers its own question; one adapter
    trained on both tasks is in Later. Each adapter is merged and converted
    on its own (decision 16: one Q8_0 file an arm). The projector is one F16
    file for both arms and the untrained model: the vision tower is frozen,
    and S7's smoke showed a merged adapter leaves it byte-identical.
25. **(changes decision 18's answers) The photo arm's scored answers are
    held to a grammar.** llama-server takes a GBNF grammar with each
    request; ours allows only `{"expiry": V, "mfg": V}`, V `null` or a date
    as `"YYYY-MM-DD"` or `"YYYY-MM"`: the training target's own form. S7's
    untrained model wrote 23 of real-val's 24 unparsed answers and 10 of
    store-val's 11 as dates in their printed form; the grammar removes that
    failure, which isn't reading, and an app would ship it. It can also
    turn a none into a wrong read (2 of S7's store-val answers wrote the mfg
    date, as printed, for the expiry), so every photo-arm row is reported
    both ways, free and constrained; the constrained one is the arm's
    scored row and takes R4. The confidence (decision 15) is still the raw
    softmax of the chosen tokens. Validation inside training stays free
    (the HF model takes no grammar), and so does S11's HF-against-GGUF
    parity. The crop arm writes free text: a transcription has no fixed
    form.
26. **(new) The VLM is never the phone's reader.** About 2.6 GB on disk and,
    by S7's photo times, likely near a second a crop on a CPU (S7b measures
    it), against PP-OCRv6 small's 20 MB and 2 to 4 ms: R3 chooses between
    the CRNN and PP-OCRv6 only. The VLM's rows stand beside them as the upper bound and its cost
    (size, seconds a read on the cluster's CPUs and the laptop).

Left out, with reasons, in [Later](#later): a date grammar in the decoder,
distilling the VLM into the small reader, pseudo-labels, an orientation
classifier, a learned role model, bigger VLMs, one adapter for both VLM
arms, the VLM on detector panels, Date-Synth and Components.

---

## The data

### Piles and roles

| Pile / set | What | Role | Where |
|---|---|---|---|
| `expdate-real` | real-train without real-val: 1,057 date crops | training | cluster |
| `expdate-synth` | Products-Synth: 16,674 date crops | training | cluster |
| `gen` | gen-v2: about 473,000 date crops, plus codes and class-less tokens | training | cluster |
| `store` | v1-train and v3-train: 167 date crops, plus shelf-life phrases | training, design-balanced | cluster (numbered) |
| `real-val` | 187 date crops | checkpoints (17), R2–R4 guard | both |
| `real-val-rot`, `real-val-rot180` | the same, cut from M2's and M2b's turned copies, not turned back | orientation | cluster |
| `synth-val`, `synth-val-v2` | M2's 2,100 and M2b's 2,400 target crops, one difficulty per stratum | checkpoints (synth-val-v2), diagnosis by stratum | cluster |
| `store-val` | v1-val and v3-val: 62 date crops; 34 photos end to end | R2–R6 | cluster (numbered), laptop |
| `store-train` | the training crops, scored as they are | memorisation check only | cluster |
| ExpDate test | 665 photos; their date crops | test, once (S13) | cluster, cut at S13 only |
| store set v2 | 99 photos | test, once (S13) | laptop only |

**Not used:** M2's gen50k (decision 8); Date-Synth and Components (their
labels are per part, day, month or year, without the separators, so they
give no whole printed line; Components are single parts while our readers
read whole dates; and Date-Real and Components-Real are cut from ExpDate's
real photos, test photos possibly among them: training on them could leak
into ExpDate test. Later, if the CRNN runs short of variety).

### A crop record

`reader/shards.py`, one LMDB per pile under
`$GENERATED_DIR/m3/crops/<pile>/`:

```python
@dataclass(frozen=True)
class Crop:
    key: str                  # "gen/000123456"
    jpeg: bytes               # upright, with its margin, box short side at most 64 px
    box: tuple[int, int, int, int]   # the box inside the crop, pixels
    text: str                 # as printed, case kept ("" never: such tokens are skipped)
    cls: str | None           # date, code, None (class-less)
    source: str               # photo and token index; store: the numbered photo only
    role: str | None          # expiry, mfg, import, other (dates)
    parts: tuple | None       # (year, month, day or None), dates only
    turn: int                 # the quarter it was turned to stand upright
    tags: dict                # style, kind, orientation, stratum, tag, design, part
```

`make_crops.py --pile <name>` writes a pile and a manifest (counts by
class, style and tag; settings; the hashes of its sources; the code's
SHA-256), then `--check` reads every record back: it decodes, its box lies
inside it, its text is non-empty, and the counts match the source.

### Store text (S4)

`data/store/text.json` (not committed; names photos), frozen with
`TEXT_SHA256` in `store_text.py` (S4: not `store.py`, which M2b's job imports):

```
photo → {"month": "2026-08",                  # from EXIF, for decision 13
         "boxes": [{"label": "expiry", "xyxy": [...], "text": "04/12/2026", "turn": 0}, ...],
         "life":  [{"xyxy": [...], "text": "Best Before 24 months from Mfg.", "turn": 0}]}
```

Every date box of the frozen labels in their order (and the 4 dates M2b's
keyword review found unboxed, `added_dates`), each with text and turn. The import refuses
a file where an expiry's or mfg's text doesn't parse to its frozen value
(a typo, or a label to look at again: listed for the owner, never fixed
silently). `export_store_text.py` writes the numbered version into
`$STORE_TRAIN_DIR/text.json` for the cluster, with no photo name.

### The mix

```python
PILE_WEIGHT = {"expdate-real": 10.0, "expdate-synth": 20.0, "gen": 69.5, "store": 0.5}
```

Each sample picks a pile by weight (normalised over the arm's piles),
then a record uniformly; the store pile picks a design first, then one of
its crops, so a design seen 10 times weighs the same as one seen once (as
M2b decision 7). Seeded per run and per loader worker.

- **ExpDate real at 10%**, about 6 times its share by count: real print,
  the only real text in the `exp` arm besides synth.
- **store at 0.5%** of the CRNN's 10 million samples: about 300 views of
  each store crop, twice M2b's about 156 views of each store photo, with
  augmentation; more would memorise 167 crops (the store-train score
  shows it).
- In `exp`, real and synth are a third and two thirds.
- Training crops whose print can't be seen (under `m3.VISIBLE_MIN`, S5)
  are never drawn; suites keep every crop.

### Augmentation (fixed, not tuned)

On every pile, at load time: each box edge moved by up to ±10% of the box
height around S2's padding; a turn of up to ±4° (p 0.3); shrink to 35–100%
and back (p 0.4, small print); Gaussian blur σ 0.3–1.5 (p 0.3); JPEG
quality 25–90 (p 0.4); brightness and contrast ±30% and a colour cast
(p 0.5); colours inverted (p 0.05, light print on dark). No flips: text.

---

## The parser

`reader/parse.py`, on top of `dates.py`, which stays frozen as baseline
A's. Written in S2 from training data only (ExpDate train, v1-train and
v3-train formats, gen-v2's format list), frozen with `PARSE_SHA256` in
`m3.py` before S2's job runs; any later change is a new version, recorded
and re-scored.

```python
def read_dates(text: str, whole_crop: bool = True) -> list[Found]:
    """Every date in one crop's read, left to right: dates.find_dates, plus
    what a crop of one date allows and free OCR text doesn't:
    - ordinals: '19th December 2026', '1st Jan 2027';
    - DDMMYYYY with no separators ('04122026'), unless YYYYMMDD makes a date
      (both never can: a YYYYMMDD year starts 20, a DDMMYYYY month can't be 15-39);
    - a month and a 2-digit year when the date is the whole read ('08/27',
      'MAR 27', '03.27'): in a box the detector calls a date this is the
      natural reading, where in free text dates.py rightly skips it."""

def roles_in(text: str) -> str | None:
    """'expiry' if the read holds EXP, BB, BEST BEFORE, USE BY; 'mfg' if
    MFG, MFD, MANUF, PKD, PACKED, IMPORT; else None (a glued keyword)."""

def shelf_life(text: str) -> int | None:
    """Months from '24 months from Mfg.', '1 Year from Mfg. Dt.',
    '18 MONTHS FROM MANUFACTURE'; None for anything else."""

def add_months(d: Expiry, months: int) -> Expiry:
    """The day kept when printed, clipped to the month's end (31 Jan + 1 month = 28/29 Feb)."""
```

## Roles and the expiry

`reader/roles.py`:

```python
def beside(date: Box, keywords: Sequence[Box], turn: int) -> str | None:
    """The role of the nearest due or prod box in the date's own upright
    frame (turned by `turn`): on its line and to its left (vertical overlap
    at least half the smaller height, the gap at most 4 date-heights,
    allowing 0.3 height of overlap for a glued word), else just above it
    (horizontal overlap, gap at most 2 heights). S8 sets the numbers on
    v1-train and v3-train only."""

def choose_expiry(dates: Sequence[Read], month: str | None) -> tuple[Expiry | None, str]:
    """Decision 11. The latest plausible date (decision 13 when `month` is
    known); none when its role is mfg, or when it is the only date, has no
    role and falls before `month`. Returns the expiry and why (for the
    table of where photos were lost)."""

def life_strip(due: Box, image) -> Box:
    """The strip after a due word on its line: 24 heights long (decision 12, changed in S8), 1.4 high, clipped."""
```

---

## The readers

### Shared

- **Input:** RGB, resized to 48 px high keeping the aspect, padded on the
  right to the batch's widest (a multiple of 8, at most 480 px; wider is
  squeezed), normalised to `(x/255 − 0.5)/0.5`, as PP-OCR does. One
  function, `reader/onnx_run.py`'s, for training's evaluation, ONNX
  scoring and the phone later. A reader's `Spec` sets its classes and
  layout: M3's (the CRNN's) as here, PP-OCRv6's as PaddleX lays it out
  (S6).
- **Batches by aspect:** crops sorted into width buckets, so a batch pads
  little (RapidOCR sorts its batches for the same reason).
- **Decoding:** greedy CTC, `reader/ctc.py`, written against tests
  written first and walked through with the owner (S5): the best class per frame, repeats merged,
  blanks dropped, each kept character's probability returned.
- **Metrics:** exact text (case and spaces folded), character error rate
  (`reader/metrics.py`'s `cer`, walked through with the owner: edit distance
  over the truth's length), and date-level right / wrong / none
  (`scoring.score` on the parser's dates against the box's truth).

### CRNN + CTC

About 4.5M parameters, near PP-OCRv6 small's 5.2M, so the comparison is
pretraining and design, not size:

| Block | Layers | Output (H × W) |
|---|---|---|
| 1 | conv 3×3, 64, BN, ReLU; max-pool 2×2 | 24 × W/2 |
| 2 | conv 3×3, 128, BN, ReLU; max-pool 2×2 | 12 × W/4 |
| 3 | conv 3×3, 256 ×2, BN, ReLU; max-pool (2,1) | 6 × W/4 |
| 4 | conv 3×3, 384 ×2, BN, ReLU; max-pool (2,1) | 3 × W/4 |
| 5 | conv (3,1), 384, no padding, BN, ReLU | 1 × W/4 |
| sequence | 2-layer bidirectional LSTM, 128 a direction | W/4 frames × 256 |
| head | linear to 48 classes (blank, 46 characters, `?`) | W/4 × 48 |

A 320 px wide crop gives 80 frames, enough for the 25 characters CTC must
place with blanks between repeats. Training: `torch.nn.CTCLoss` (blank 0,
`zero_infinity`), log-softmax in fp32; AdamW, lr 1e-3, weight decay 1e-4,
cosine with 2% warmup, gradient clipping at 5; batch 256; bf16 on the
convolutions only, the LSTM and the loss in fp32; **budget 10 million
crops** (about 39,000 steps); 16 loader workers, pinned memory,
persistent workers. Seeds 0, 1, 2.

### PP-OCRv6 small

- **Off the shelf:** `PP-OCRv6_small_rec`'s ONNX file through our
  pre- and post-processing and its dictionary, checked against
  `paddleocr`'s own reads of the same crops (S2's) on real-val: at least
  99.5% identical, or we have the processing wrong. **S6: 96.6%**, and
  100% with PaddleX's own processing; the gap is M3's own-frames and 8 px
  rules, kept by the owner (S6's record). Its layout (`ppocr.spec()`):
  BGR, batches at least 320 px wide and of one padded width, squeezed only
  past 3,200 px.
- **Fine-tuning route (S6 decides, by a check, not a preference):**
  - **PyTorch**, if PP-OCRv6's recogniser loads in `transformers` (≥ 5.8)
    as a module whose CTC logits take gradients, reads real-val as the ONNX
    file does (99.5%), and 200 steps of our loop lower its CTC loss on
    2,000 crops. Then it trains in the CRNN's loop: one loader, one
    augmentation, one loss, only the model differs.
  - **Paddle**, otherwise: `~/venvs/paddle-gpu` (`paddlepaddle-gpu==3.2.0`
    from the `cu126` index, PaddleOCR at tag `v3.7.0`), the official
    `PP-OCRv6_small_rec.yml` with our overrides (pretrained weights, lr,
    budget, our crops written out by `mix()` as an LMDB in PaddleOCR's own
    layout, or as label files after a 32-thread cache warm-up), exported
    with `paddlex --paddle2onnx`. Its own augmentation, a difference
    recorded.
- **Recipe:** from the pretrained weights, the whole network, lr 5e-5 (a
  tenth of the config's 5e-4: fine-tuning moves a trained model a little),
  cosine with 3% warmup, batch 128, **budget 2 million crops**, the `all`
  mix, its dictionary and case kept (its head keeps its trained weights).
  Seeds 0, 1, 2.

### Qwen3-VL-2B

Two arms, one base model, one recipe (decisions 23 and 24): the **photo
arm** answers `{expiry, mfg}` from a whole photo; the **crop arm**
transcribes a crop as the CTC readers do. Each trains its own LoRA and is
merged and converted on its own; one projector file serves both.

**Shared by both arms**

- **Recipe:** `Qwen3VLForConditionalGeneration` in bf16; LoRA r 16, α 32,
  dropout 0.05 on the language model's attention and MLP projections; the
  vision tower and its merger frozen; loss on the answer's tokens only;
  AdamW lr 1e-4, cosine with 3% warmup, weight decay 0, gradients clipped at
  1.0 (S7 set the last two, which the plan left open); gradient
  checkpointing; our own loop (`scripts/train_vlm.py`, decision 18).
- **Images at their model size** (S7, `vlm.model_size`: sides multiples of
  32, at most 1,920,000 pixels, at least 65,536), so the HF processor and
  llama.cpp read the same pixels; handed to llama.cpp as PNG.
- **Scoring** (decision 16): the LoRA merged in float32 and saved in bf16,
  converted to GGUF (`scripts/vlm_gguf.sh`: the language model at Q8_0);
  the projector, F16, is S7's one file for every model; run by
  `llama-server` on 127.0.0.1 through `/completion`, greedy, with `n_probs`
  for decision 15's confidence; on the cluster's CPUs and the laptop
  (Metal).
- **The GGUF path is proved first, on the untrained model (S7):** our own
  conversion against the official GGUF, and both against the HF model, on
  50 real-val photos (the weights byte-identical; in bf16 the same text on
  50 of 50); S7's smoke took a trained adapter the same way. If converting
  a fine-tuned model fails, the owner chooses, before any v2 scoring,
  between the HF model in bf16 on the laptop (validation scored the same
  way there) and a written, one-off exception for v2 on the cluster.

**The photo arm** (decision 18)

- **Prompt (fixed, the same untrained and fine-tuned):** *Read the dates
  printed on this product. Answer with JSON only: {"expiry": date or null,
  "mfg": date or null}. Write a date as YYYY-MM-DD, or YYYY-MM when no day
  is printed. If the expiry is printed as a shelf life from the
  manufacture date, work it out. If no expiry is visible, write null.*
- **Answers:** the first `{...}` in the output, parsed as JSON; a date
  that isn't a real `Expiry` counts as none. **Read twice when scored**
  (decision 25): free, and held to this grammar (`vlm.ANSWER_GRAMMAR`,
  GBNF), the training target's own form, so a fine-tuned answer passes
  through it unchanged:

  ```
  root  ::= "{\"expiry\": " value ", \"mfg\": " value "}"
  value ::= "null" | "\"" date "\""
  date  ::= "20" [0-9] [0-9] "-" month ("-" day)?
  month ::= "0" [1-9] | "1" [0-2]
  day   ::= "0" [1-9] | [12] [0-9] | "3" [01]
  ```

  The constrained answer is the arm's scored row and takes R4; the free
  one is reported beside it. A day the month lacks (`2027-02-30`) still
  parses to none.
- **Image size:** at most 1,600 × 1,200 px (the processor's pixel cap set
  to 1,920,000, about 1,875 visual tokens); ExpDate's photos stay at their
  own size (about 730 tokens).
- **Training set** (`make_vlm_set.py`; S7: 23,685 examples, 24,325 in the
  epoch):

  | Source | Examples (S7) | Target |
  |---|---:|---|
  | store, v1-train and v3-train, 4 turns, listed 3 times | 320 (960 listed) | the frozen labels (derived expiries included; `other-face` photos mostly null) |
  | ExpDate real-train without real-val, upright and turned 90°/270° (M2's `real_rot`) | 1,792 | the keyword rule: the date beside a `due` mark, else the only date, else the latest; mfg beside `prod` |
  | ExpDate synth, sampled | 5,000 | the same rule |
  | gen-v2, one panel cut round one block, sampled | 15,000 | the block's expiry and mfg from the sidecar; a `relative` block's expiry worked out |
  | negatives: ExpDate regions with no date, and regions with the mfg date only | 1,000 and 573 | `null`, or mfg only |

- **Training:** micro-batch 4 × accumulation 4, one epoch; validated every
  20% on real-val and store-val photos by the HF model on the GPU (free
  answers); the last adapter kept (S7).

**The crop arm** (decision 23)

- **Prompt (fixed, the same untrained and fine-tuned):** *Write the text in
  this image exactly as printed. Answer with the text only.*
- **Its input:** a crop as the CTC readers get it: the box with R1's
  padding cut from a pile's record (`data.plain_view` in suites,
  `data.augmented_view` in training), at its model size. A box at most
  64 px across (decision 4) is enlarged to the processor's floor of 65,536
  pixels: about 64 to 100 visual tokens a crop.
- **Its target:** the crop's text as printed, case kept, then
  `<|im_end|>`; the loss on those tokens only. Codes and class-less tokens
  go in as for the CTC readers (decision 9).
- **Its read:** the answer's text, greedy and free; decision 14's two
  reads (a wide crop at 0° and 180°, a tall one at 90° and 270°), the
  parser judging, then the more confident; the confidence its least sure
  token (decision 15). Scored as a CTC read is (decision 10): exact text
  and CER, case and spaces folded, and the parser's dates right / wrong /
  none.
- **Training data:** the CTC stream's own draw and cut (`data.Mix` over
  `all` with `m3.PILE_WEIGHT`, the store by design, S5's visibility
  cut-off; `data.augmented_view`), seeded per run and loader worker; only
  the last step differs, a view becoming chat inputs instead of a 48 px
  batch. **Budget 100,000 crops** (`m3.BUDGET["vlm-crop"]`): about 80
  visual and 45 text tokens a crop, about 13 million tokens, near the photo
  arm's 12 million an epoch and so near its GPU time; 500 store views,
  about 3 of each store crop.
- **Training:** micro-batches of 16 (a crop is short), no accumulation:
  the photo arm's effective batch. Checkpoints by decision 17, scored every
  20% (`m3.VLM_EVALS`) on real-val's and synth-val-v2's crops pooled, read
  both ways by the HF model on the GPU in batches (greedy, left-padded);
  the best kept, then merged and converted.

---

## Scoring

### The crop suites (reader alone)

`scripts/score_reader.py --reader <run> --suite m3`: every suite above,
through ONNX Runtime, with the orientation step. Per suite: exact text,
CER, date-level right / wrong / none at no threshold and at the reader's
R4 threshold, by stratum (synth-val, synth-val-v2), by tag (store), by
wide or tall; every read's confidence (for the curves); milliseconds a
crop on the machine's CPU. Per-crop reads of store crops stay in
`data/store/runs/` on the laptop or the job's run folder on the cluster,
never in `results/`.

The VLM's crop arm is scored the same way through llama.cpp instead of
ONNX Runtime (`scripts/score_vlm.py crops`, decision 16): the same suites,
crops and orientation step, the same tallies (`reader/crop_scores.py`),
every read's confidence, seconds a read. Its suites are long on CPUs, about
10,600 reads a model (5,300 crops read both ways), so its jobs are split by
suite and sized from S7b's smoke. **Wrong reads by synth-val-v2's strata**
(`worn`, `nozzle-rows`, `window`, `embossed` above all) are reported for
every reader: where a language model would write a plausible digit for a
broken one, which the parser can't catch.

### End to end (photos)

`scripts/score_pipeline.py --set <set> --reader <config>`: the detector
run **once per photo at confidence 0.001**, every box kept with its score;
every date box read once; the threshold sweep (R6) then only filters, so
it costs nothing. Per photo: the expiry or none, its score against the
truth, and its trace:

| Lost where | Meaning |
|---|---|
| detector | no date box at IoU ≥ 0.5 with the expiry box above the threshold |
| reader | the expiry box found, its read holds no date or the wrong one |
| role | the expiry read right, another date chosen (or a veto) |
| derived | no expiry printed; the strip found no phrase, or misread it |
| right | |

Per set: right / wrong / none by tag; `other-face` photos apart (a date
claimed there is wrong); derived apart; on v2, by design seen in training
(v1-train, v3-train), seen only in validation, or unseen. Every reader in
the pipeline works at one detector threshold (decision 23), the VLM's crop
arm among them; the VLM's photo arm is scored on the same photos, free and
constrained.

### Reading against understanding (decision 23)

Two tables, from the records alone:

1. **Reading**, on the crop suites: CRNN `all` (its 3 seeds' mean),
   PP-OCRv6 off the shelf and fine-tuned, the VLM's crop arm untrained and
   fine-tuned. Exact text, CER, right / wrong / none at no threshold and at
   R4's, by suite, stratum, store tag and wide or tall; size on disk and
   seconds a read on the cluster's CPUs and the laptop. S2's hand-drawn
   crops give the untrained readers' first comparison (S7b).
2. **Understanding**, on the photos (real-val and store-val; v2 and ExpDate
   test once, at S13): the pipeline with the VLM's crop arm against the
   VLM's photo arm (constrained), photo by photo: both right, only the
   pipeline, only the photo arm, neither; by tag, derived and `other-face`
   apart, each disagreement with the pipeline's "lost where" beside it. The
   same model reads in both, so what differs is the detector and the rules
   against the model's own view of the pack.

### Operating points

The detector threshold (R6), each reader's confidence threshold (R4), the
strip (R5): chosen on validation only. R4 is set per reader configuration:
each CTC run, the VLM's crop arm, and its photo arm's constrained answers.

---

## Decision rules

Written before any M3 run, as code in `m3.py`, applied by the chain and
the CPU jobs, re-checked by each experiment's `summarise.py`, as in M2.

```python
SEEDS = (0, 1, 2)
PILE_WEIGHT = {"expdate-real": 10.0, "expdate-synth": 20.0, "gen": 69.5, "store": 0.5}
ARMS = {"exp": ("expdate-real", "expdate-synth"),
        "exp+gen": ("expdate-real", "expdate-synth", "gen"),
        "all": ("expdate-real", "expdate-synth", "gen", "store")}
BUDGET = {"crnn": 10_000_000, "ppocrv6": 2_000_000, "vlm-crop": 100_000}   # crops seen per run
EVALS = 20                     # checkpoints scored per run (every 5%), decision 17
VLM_EVALS = 5                  # the VLM's crop arm: every 20% (decisions 17, 23)
VLM_ARMS = ("photo", "crop")   # decision 23; one adapter each (decision 24)
PADS = (0.0, 0.15, 0.4)        # S2: padding, as a share of the box's short side
NOISE_STORE_MIN = 3            # store-val: one crop of 62 is 1.6 points
WRONG_CAP = 0.02               # wrong among kept reads: B's rate on v1, 2 of 87
VISIBLE_MIN = None             # S5: training crops under it are never drawn; set by eye on sheets, before any training

def crop_recipe(results: dict) -> dict:
    """R1 (S2). pad: the most right reads, summed over both untrained
    readers alone with turning on, over real-val and every store crop with
    a value (none of them test); a tie goes to the smaller pad. turn: kept
    if on tall crops it adds right reads and adds no wrong read."""

def store_band(crnn_all: Sequence[dict]) -> int:
    """The band on store-val: the spread of right reads over CRNN `all`'s
    3 seeds, at least NOISE_STORE_MIN. Fixed once those are scored, before
    R2 reads anything else."""

def guard(run: dict, ref: dict) -> bool:
    """No forgetting ExpDate: exact text on real-val at most 1 point under ref's."""

def decide_crnn(arms: dict[str, list[dict]], band: int) -> str:
    """R2. Eligible: the guard against `exp`'s mean. The highest mean right
    reads on store-val; within the band, `all` (it has seen store print),
    then `exp+gen`."""

def decide_reader(crnn: list[dict], ppocr: list[dict], band: int, ms: dict) -> str:
    """R3, the reader for the phone. Eligible: CRNN and PP-OCRv6 runs that
    pass the guard, never the VLM (decision 26). The highest mean right
    reads on store-val; within the band, the fewer milliseconds a crop on
    the laptop's CPU."""

def threshold(reads: dict[str, list[dict]], cap: float = WRONG_CAP) -> float:
    """R4, per reader configuration (each CTC run, the VLM's crop arm, its
    photo arm's constrained answers). The lowest confidence at which, on
    real-val and on store-val each, wrong reads among those kept are at most
    max(1, cap x the set's dates)."""

def adopt_strip(before: list[dict], after: list[dict]) -> bool:
    """R5, end to end on store-val photos. The strip only acts where the
    answer would be none, so it can only add right or wrong reads: it stays
    if it adds more right than wrong, and at most one wrong."""

def detector_threshold(rows: dict[float, list[dict]], b_wrong: int, cap: float = WRONG_CAP) -> float:
    """R6, end to end on store-val and real-val photos: the threshold with
    the most right reads on store-val (the owner's reading, 2026-12-11)
    whose wrong reads are at most B's on store-val (M0's reads on v1-val,
    S12's on v3-val) and at most cap x photos on real-val; a tie goes to
    the higher threshold (fewer boxes to read). Run again with M2b's
    detector before the final test."""
```

**R6's tie rule changed 2026-12-14** (the owner's word, in S12, before
store set v2 was opened): a tie in right reads on store-val goes to fewer
wrong reads on store-val, then on real-val, then to the higher threshold.
Why is in S12's record.

---

## The chain

`scripts/m3_chain.py` on `bestbefore/chain.py` (claims, watchdog, time
left, failures, replacements, dry run), as M2b's:

```
ready once S3/S4's crops and S5-S7b's code are in (seed 0 of each first)
  m3-crnn-smoke                   1% of the budget, `all`                      ~5 min
  m3-crnn-all-s0, m3-ppocrv6-ft-s0, m3-vlm-smoke, m3-vlm-ft-s0
  m3-vlm-crop-smoke, m3-vlm-crop-ft-s0     the crop arm, `all` (decision 23)   ~1-3 h
  m3-crnn-all-s1, -s2; m3-crnn-exp+gen-s0..s2; m3-crnn-exp-s0..s2              ~0.6 h each
  m3-ppocrv6-ft-s1, -s2                                                        ~0.5 h each
  m3-ppocrv6-off                  a record, no training: the pretrained ONNX file
scoring (first, as in M2)
  crop suites                     every CTC run, ONNX Runtime on the job's CPUs  ~3 min
  VLM validation                  HF model on the GPU: photos every 20% (~10 min);
                                  the crop arm's checkpoints inside its run
  VLM through GGUF                CPU jobs after the GPU job (S11), not its time
decisions -> results/runs/m3-decisions.json
  band -> R2 -> R3 (R4-R6 come from S12's CPU job)
```

Every training run records its config, commit, seed, the crop manifests'
hashes, `PARSE_SHA256`, and images a second. A CTC run ends by exporting
its kept checkpoint to ONNX and checking it reads real-val as PyTorch did
(99.5%).

---

## The final test

Once, after R2–R6 are recorded and M2b's detector is chosen (M2b's R3 and
R4), with a guard that refuses a second run unless given a written reason:

- **Store set v2, on the laptop** (`score_pipeline.py --set store-v2`):
  A and B (first time on v2), C, the M3 reader (R3's, its R4 and R6
  thresholds, R5's strip), every CRNN arm and PP-OCRv6 run in the same
  pipeline, the VLM's crop arm (untrained and fine-tuned) in the same
  pipeline, its photo arm (untrained and fine-tuned, free and
  constrained; GGUF, Metal); the readers alone on v2's expiry boxes (crops
  of the true boxes). The plan said about 15 minutes; S7 measured 26 to
  31 s a v2-sized photo on Metal for one photo-arm pass (the laptop
  swapping), so S13 times one photo of each VLM pass on an idle laptop
  first and budgets from it. By tag, `other-face` and derived apart, by
  design seen or unseen, with the table of where photos were lost and
  the reading-against-understanding table.
- **ExpDate test, on the cluster's CPUs**: the M3 pipeline (guard off: no
  photo dates), the pipeline with the VLM's fine-tuned crop arm, and its
  fine-tuned photo arm (constrained) end to end; the readers alone, the
  crop arm among them, on the `exp` boxes (truth from `dmy_ann`) and the
  other date boxes (their text). A's 502 of 655 from M0 isn't re-run. The VLM's agreement with
  ExpDate's own `exp` marks is reported beside it (decision 18's rule).

## Report

- `results/m3_reader.md` from `scripts/m3_report.py`, from the records
  alone, as M2's: the headline (the M3 reader on v2 next to A, B, C and the
  VLM; ExpDate test), "What it shows" with every number read from the
  records, the table written before any run against what happened, the
  crop experiment, the crop suites by arm, stratum and tag, size and
  speed, the VLM's two arms, reading against understanding, the operating
  points, v2 by tag, cause and design.
- Experiments, each with a README and a `summarise.py`: `m3-crop-reading`
  (S2; the untrained VLM's row added in S7b), `m3-crnn-data` (the three
  arms), `m3-ppocrv6` (off the shelf against fine-tuned, and the route),
  `m3-vlm` (both arms: untrained against fine-tuned, GGUF against HF, free
  against constrained, and photo against crop: reading against
  understanding), `m3-pipeline` (roles, the strip, operating points).
- `README.md`: M3's section and headline, including where it doesn't beat
  B. `CLAUDE.md`: the milestone row and any lesson that changed (S2's
  above all), with the owner's OK.

---

## Code layout

```
src/bestbefore/
  m3.py               piles, arms, weights, budgets, recipes, PARSE_SHA256, rules R1-R6
  m3_results.py       the report's tables
  reader/
    charset.py        the character set, case folding, '?'
    crops.py          cut with a margin and padding, quarter turns, jitter
    shards.py         the LMDB record, writer, reader, checks
    piles.py          what each pile holds, where its crops come from (S3's)
    data.py           the training stream: mix(), design balance, augmentation, width buckets,
                      the visibility measure (S5)
    ctc.py            greedy_decode, confidences
    metrics.py        cer, exact text, date-level scores
    crnn.py           the CRNN
    train.py          one training loop for CTC readers (CRNN; PP-OCRv6 on the PyTorch route)
    ppocr.py          PP-OCRv6: dictionary, its spec, loading, the route check (S6;
                      scripts/ppocr_route.py runs it, tests/test_reader_ppocr.py)
    onnx_run.py       any CTC reader as ONNX: the one pre- and post-processing, batching by width
    parse.py          M3's parser on dates.py, roles inside a read, shelf life
    roles.py          beside(), choose_expiry(), the strip
    pipeline.py       photo -> expiry, with its trace
    vlm.py            both arms' prompts, targets, examples and answers, the photo arm's
                      grammar, the llama.cpp client (S7, S7b; scripts/score_vlm.py
                      reads with it, tests/test_vlm.py)
  store.py            TEXT_SHA256; store_train.py: text.json's export
scripts/
  export_store_text.py, crop_experiment.py, make_crops.py, crop_sheet.py,
  propose_store_text.py, import_store_text.py, train_reader.py, export_reader.py,
  score_reader.py, make_vlm_set.py, train_vlm.py, vlm_gguf.sh, score_vlm.py,
  score_pipeline.py, m3_chain.py, m3_report.py
  changed: run_baseline.py (store-v2, v3-val), sets.py (store-v2, store-val, crop suites),
  pull_cluster_results.sh (m3 runs, never crops or weights)
slurm/
  m3_gpu.sbatch, m3_chain.sh, m3_cpu.sbatch (one CPU script, a task per argument:
  crop experiment, crops, visibility, smoke, route checks, the VLM set, GGUF, the VLM
  smoke and validation, the VLM's crop rows, end to end, ExpDate test)
tests/
  test_reader_charset.py, test_reader_crops.py, test_reader_shards.py, test_reader_data.py,
  test_ctc.py (the decoder's spec), test_reader_metrics.py, test_crnn.py,
  test_reader_parse.py, test_roles.py, test_pipeline.py, test_vlm.py, test_m3_rules.py,
  test_m3_results.py
```

`pyproject.toml` gains `read = ["lmdb", "onnx", "onnxruntime"]` and
`vlm = ["transformers", "peft", "accelerate"]`, pinned in S1 to what the
cluster installs. `$GENERATED_DIR/m3/` holds crops and the VLM set;
checkpoints go to `$CHECKPOINT_DIR/m3/`.

---

## Slices

Numbered in the order to do them; a slice that ends in a cluster job comes
as early as its inputs allow. Every slice records its findings here when
done (cluster facts in `CLAUDE.md`), says what wasn't checked, and ends
with its commits.

### S1. Queue the GPU job and set up the environments · cluster · *submits 1 or 2 GPU jobs, held*

**Goal:** M3's place in the GPU queue, and everything the cluster must
download while it has internet.

- **First, the queue** (`squeue --me`): M2b's jobs A and B, and S9's CPU
  job if submitted. **Rule:** submit two held M3 GPU jobs if at most two
  of the owner's jobs are in the queue (one slot always stays free for CPU
  jobs), else one.
- `slurm/m3_gpu.sbatch`: `gpu`, 1 GPU, 24 CPUs, 96 GB, 3 days; it runs
  `slurm/m3_chain.sh` when it starts, and exits at once if that isn't
  there yet. `sbatch --hold`.
- **Environments, on the login node:**
  - the main venv: `pip install -e .[read,vlm]` with versions pinned
    (`lmdb`, `onnx`, `onnxruntime`, `transformers`, `peft`, `accelerate`);
    `transformers` at the newest release that loads both Qwen3-VL (≥ 4.57)
    and, if it can, PP-OCRv6 (≥ 5.8);
  - `~/venvs/ocr-cpu`: `module load Python/3.11.11`, `paddlepaddle==3.2.0`
    (CPU), `paddleocr==3.7.0`, `rapidocr-onnxruntime==1.2.3`, `onnxruntime`:
    for S2 and the parity checks on CPU nodes;
  - `llama.cpp` built from a pinned tag (cmake, CPU) in `~/opt/llama.cpp`.
- **Downloads** (compute nodes have no internet), each with its SHA-256
  into `docs/datasets.md`: PP-OCRv6 small recogniser (ONNX, safetensors,
  pretrained `.pdparams`, dictionary) and the small detector (S2's full
  pipeline; names checked here); Qwen3-VL-2B-Instruct (HF snapshot); the
  official GGUF (Q8_0, mmproj F16).

**Check:** `squeue` shows the job(s) `JobHeldUser`; each venv imports its
packages; `paddleocr` reads one real-val crop on a CPU node with both
models; files hashed. **Commits:** `docs: m3 plan` (this file, first),
`feat: m3 gpu job script and the read and vlm extras`

**Done 2026-11-12.** A first session stopped at a usage limit after the
main venv; a second finished the rest, and submitted the CPU check jobs at
the owner's word (`73948`, `73949`, `73950`). Departures: `docs: m3 plan` was already
committed (`c8b431f`), so S1's first commit is the feat; S1 also wrote
`scripts/fetch_m3_models.py` and `scripts/check_m3_env.py`, which the
plan's layout didn't name, and `slurm/m3_cpu.sbatch` (planned for S2) with
a first task, `env`.

- **The queue.** At 17:33 (`squeue --me`): M2b's `73832` and `73906`, both
  held, nothing running; S9's job `73944` `COMPLETED` (14:34 to 15:00). Two
  queued, so the rule gave **two** held M3 jobs. `slurm/m3_gpu.sbatch`
  (`421f2c6`) checks for `m3_chain.sh` before `nvidia-smi` (tested on the
  laptop: exit 1 without it, the chain run with it). The owner submitted
  **`73946` and `73947`** at 17:52:44; at 18:50 both `PENDING`,
  `JobHeldUser`, `gpu`, 24 CPUs, 96 GB, 3 days: 4 of 5 submitted, one slot
  for CPU jobs.
- **Quota:** 182.1 GB of 950 before, 191.1 GB after the downloads (models
  7.1 GB, `ocr-cpu` 1.4 GB, llama.cpp's build).
- **The main venv**, with no M2b job running: `pip install -e
  ".[read,vlm]"` with a constraints file of all 68 installed packages
  (`pip freeze --exclude-editable`), so nothing installed could move. The
  freeze before and after differ by **28 added packages and nothing else**
  (torch `2.11.0+cu128`, ultralytics 8.4.177, numpy 2.4.6, OpenCV 5.0.0,
  Pillow 12.3.0 kept); `pip check` clean. transformers 5.22.2 (the newest)
  needs no other torch, so no separate venv. Added: transformers 5.22.2,
  peft 0.21.2, accelerate 1.15.0, lmdb 3.0.0, onnx 1.23.2, onnxruntime
  1.31.1 (CPU and Azure providers), huggingface_hub 2.4.0, tokenizers
  0.23.3, safetensors 0.8.0, protobuf 7.36.2 and their own dependencies.
  Records in `~/bestbefore-data/env/m3-s1/` (freezes, constraints, dry
  runs, test output, the build log).
- **M2b unchanged:** `m2b_chain.py --dry-run` prints the same 36 lines
  before and after; the whole suite gives 737 passed, 2 skipped before and
  after (the same two skips, laptop-only data and pixels), output identical
  but for timing (4 min 45 s and 2 min 57 s on the login node, niced).
- **transformers 5.22.2 holds** `Qwen3VLForConditionalGeneration`, and
  PP-OCRv6 as `pp_ocrv6_small_rec`, `pp_ocrv6_tiny_rec`,
  `pp_ocrv6_small_det` and `pp_ocrv6_medium_det` (also PP-OCRv5's four,
  `pp_lcnet_v4`): S6's PyTorch route has a model to check.
- **`~/venvs/ocr-cpu`** (Python 3.11.11, pip 24.0 as a fresh venv brings):
  paddlepaddle 3.2.0 (CPU, no CUDA), paddleocr 3.7.0, paddlex 3.7.2,
  rapidocr-onnxruntime 1.2.3, onnxruntime 1.31.1, numpy 2.3.5 (paddlex
  caps it below 2.4), Pillow 12.3.0 (pinned to the main venv's, so both
  decode a crop alike); 73 packages, 1.4 GB. **One OpenCV:** paddlex pins
  `opencv-contrib-python==4.10.0.84` and RapidOCR asks for
  `opencv-python` (the resolver chose 5.0.0.93), two packages writing one
  `cv2/`; so RapidOCR went in with `--no-deps` (all its other needs come
  with paddlex, plus `six`). `pip check`'s one complaint is that, as
  expected; `cv2` is 4.10.0, contrib modules present. Note for S2:
  RapidOCR here runs on OpenCV 4.10, baselines A and B ran on the laptop's.
- **PaddleOCR's models.** PaddleX 3.7.2 knows PP-OCRv6 `tiny`, `small` and
  `medium`, detector and recogniser, each with `_pretrained` training
  weights. Its OCR pipeline defaults to the medium pair, plus
  `PP-LCNet_x1_0_textline_ori` (the angle classifier), and page
  orientation and unwarping models (for scanned pages: off on crops, not
  fetched). Its detector enlarges an image only when its short side is
  under **64 px** (`limit_type: min`), against RapidOCR 1.2.3's 736:
  Scanify's crop failure shouldn't repeat there as it did, which S2 will
  show. PaddleX fetches `PaddlePaddle/<model>` from Hugging Face into
  `$PADDLE_PDX_CACHE_HOME/official_models/`, and finds them there offline
  with `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`; fonts are fetched only
  to draw results.
- **The downloads** (`scripts/fetch_m3_models.py`, into
  `$CHECKPOINT_DIR/pretrained/` beside the YOLO weights): PP-OCRv6 small
  recogniser (Paddle, ONNX, safetensors), small detector, the angle
  classifier, the recogniser's `.pdparams` training weights, Qwen3-VL-2B-
  Instruct and the official GGUF (Q8_0, F16 projector). 43 files, 7.1 GB,
  each repo pinned to its commit, every LFS file matching Hugging Face's
  SHA-256; all in `docs/datasets.md`. From the login node: Qwen's 4.27 GB
  in 40 s, the GGUF pair's 2.65 GB in 30 s, the `.pdparams` (124.9 MB)
  from Baidu's BOS in 20 s. The recogniser's dictionary is inside its
  `inference.yml` (no separate file).
- **Licences:** all **Apache-2.0** (model cards), none gated; the
  `.pdparams` states none itself and is PaddleOCR's (Apache-2.0); the
  GGUF repo has no LICENSE file, only its card's tag. Nothing stops this
  use.
- **llama.cpp** at tag **`b12017`** (commit `5047748f`, 2026-10-30, about
  two weeks old; every build tag is published as a prerelease), in
  `~/opt/llama.cpp`, built on the login node with `module load
  cmake/3.31.4` and **gcc-toolset-12** (`source
  /opt/rh/gcc-toolset-12/enable`: gcc 12.2.1, binutils 2.38), 4 threads,
  niced: 269 s, 124 MB. Options `GGML_NATIVE=OFF GGML_BACKEND_DL=ON
  GGML_CPU_ALL_VARIANTS=ON LLAMA_CURL=OFF LLAMA_USE_PREBUILT_UI=OFF`, no
  tests or examples: 14 CPU variants (x64 to Sapphire Rapids, Zen 4), the
  best picked when a binary starts, so one build serves every node.
  Binaries include `llama-server`, `llama-mtmd-cli`, `llama-completion`,
  `llama-cli`, `llama-quantize`. Found on the way:
  - **the first build failed**, with the default compiler (OpenHPC's gcc
    12.3.0), on the Sapphire Rapids variant only: the system assembler,
    binutils 2.30 (RHEL 8.8), doesn't know AMX instructions (`tileloadd`,
    `tdpbssd`). gcc-toolset-12's assembles them;
  - **llama.cpp's configure downloads a web UI** from a moving `latest`
    tag by default (`LLAMA_USE_PREBUILT_UI=ON`): turned off, so the build
    fetches nothing unpinned. `llama-server` runs without its web page; S7
    needs only its HTTP API;
  - `llama-server --version`: `0.8.0-dev (build 1, commit 5047748)` (build
    1: a shallow clone); `llama-cli --list-devices` lists none (the CPU
    isn't a "device"), so the CPU check generates 8 tokens, whose log names
    the variant loaded;
  - the login node `mn1` is a Xeon Gold 6442Y too (2 × 24 cores, 96
    threads) with AVX-512 BF16 and AMX;
  - **its AMX variant dies on the cluster** (below), so
    `libggml-cpu-sapphirerapids.so` is kept in `build/bin/disabled/` (with
    a README saying why): ggml scans `build/bin` only, not its folders, and
    picks the best of the 13 left, `zen4` (AVX-512 VBMI, VNNI, BF16).
- **Found in passing (M2b's):** the cluster's `.env` sets only
  `EXPDATE_DIR`, `CHECKPOINT_DIR`, `GENERATED_DIR`; M2b's dry run says
  "`$STORE_TRAIN_DIR` unset". The export is there (`~/bestbefore-data/store`,
  mode 700). M2b S10 and M3 S2 both need the line added; not changed here.
- **The CPU check** (`sbatch --cpus-per-task=4 --mem=16G --time=00:30:00
  slurm/m3_cpu.sbatch env`, on `short`; `cn1` each time, kernel
  `4.18.0-477.10.1.el8_8`, no internet):
  - **job `73948` (`3414dea`) failed, in llama.cpp only.** Everything
    before it passed, as in `73950` below; then `llama-completion` died
    with **`Illegal instruction`** at its first computation (the warm-up),
    after loading the `sapphirerapids` variant;
  - **job `73949`, a one-off diagnosis** (in `~/bestbefore-data/env/
    m3-s1/diag/`, not in the repo): a small C test runs AMX tile
    instructions on `cn1` after the same permission request ggml makes
    (`arch_prctl`, XTILEDATA granted), so AMX itself works there; the
    `sapphirerapids` variant, with Q8_0 weights repacked into its AMX
    buffer, dies with SIGILL again; and each other variant, forced alone
    beside a copy of the binary, runs: `zen4`, `cooperlake`, `icelake`,
    `cascadelake`, `skylakex`, `haswell` at **22.4 to 23.0 tokens a
    second** on 4 CPUs, `x64` at 10.5. So the fault is in `b12017`'s AMX
    path, not the node; why wasn't looked into;
  - **job `73950` (`9e14f5e`) passed**, in 32 s: the main venv's packages
    at their versions; Qwen3-VL-2B's config and processor offline in 0.3 s
    (`Qwen3VLProcessor`, patch 16, merge 2: a visual token per 32 × 32 px;
    pixels between 65,536 and 16,777,216 by default, so S7 sets its own
    cap); the safetensors config is `pp_ocrv6_small_rec`; the ONNX
    recogniser takes `x [N, 3, 48, W]` and gives **18,710 classes** a frame;
    the crop, real-val's first date (`img_00003.jpg`, `21.05.26`, 240 ×
    23 px with a 0.15 margin). In `ocr-cpu`: PaddleOCR loads all three
    models from the local cache; **the recogniser alone reads
    `21.05.26`, score 0.996** (0.09 s); **the full pipeline finds no text
    line** on that crop (0 lines), nor does **RapidOCR's** (0 lines): one
    crop, no evidence yet, but S2's question in small. llama.cpp loads
    `zen4` and runs 84 tokens a second on the prompt, 23 generating;
  - **ONNX Runtime pins a thread per core of the whole node** unless told
    how many: inside a 4-CPU job each pin fails (`pthread_setaffinity_np
    failed ... Specify the number of threads explicitly`). Harmless here,
    but 48 threads on 4 CPUs would crawl, so every session of ours sets
    `intra_op_num_threads` to the job's CPUs (the check does since
    `9e14f5e`); RapidOCR's own sessions still print it (129 lines);
  - `sacct`'s `MaxRSS` for `73950` reads **27.5 GB under a 16 GB limit**,
    and the job wasn't killed: the sample overcounts here (shared or mapped
    pages counted more than once, likely; not looked into).
- **Not checked:** llama.cpp loading the projector or reading a photo
  (S7); `convert_hf_to_gguf.py`'s Python needs (S7: they
  may want their own venv); the PyTorch route for PP-OCRv6 (S6); Paddle's
  GPU build (`~/venvs/paddle-gpu`, only if S6 picks the Paddle route);
  whether the GPU nodes' CPUs match the CPU nodes' (llama.cpp picks its
  variant at run time either way).

### S2. The crop experiment · laptop, then a CPU job · *submits 1 CPU job*

**Question:** fed a tight date box, how well does an untrained reader
read it, and does skipping its own text detector fix what Scanify saw?

**Before the job, in `experiments/m3-crop-reading/README.md`:** the
question, the method, R1, and **the owner's guess**: which tags get better
when the recogniser reads the crop alone, and which don't.

- `reader/parse.py` (frozen here: `PARSE_SHA256` in `m3.py`, begun),
  `reader/crops.py`.
- `scripts/export_store_text.py --values`: `$STORE_TRAIN_DIR/text.json`
  with each numbered photo's box values (expiry, mfg) and month; copied to
  the cluster by CLAUDE.md's owner-only rules.
- `scripts/crop_experiment.py`, in `~/venvs/ocr-cpu`:

  | Factor | Levels |
  |---|---|
  | reader | RapidOCR 1.2.3 (PP-OCRv3: baselines A and B's), PP-OCRv6 small (`paddleocr` 3.7) |
  | what runs | **full**: its own detector, angle classifier and recogniser on the crop; **alone**: the recogniser only (RapidOCR's `text_recognizer`, `paddleocr`'s `TextRecognition`) |
  | padding | 0, 0.15, 0.4 of the box's short side |
  | turning | as cut; turned (decision 14), alone only |

  18 configurations × about 386 crops: real-val's 187 dates (text), and
  every store expiry and mfg box with a value, training and validation
  (199; none of them test). Each crop read once per configuration; about
  7,000 reads, minutes on 24 CPUs.
- **Skipped, with reasons:** enlarging crops first (the recogniser resizes
  every crop to 48 px high anyway); sharpening and thresholding (measured
  by Scanify: thresholding cost 12 of 44, mild sharpening gained 2);
  grayscale against colour and resize filters (small effects; with a few
  hundred crops a 1 or 2 date difference is noise, and many knobs find a
  lucky one).
- `slurm/m3_cpu.sbatch crop-experiment`: `short`, 24 CPUs, 32 GB, 2 h.
- **Read the same session** if it ends (CPU nodes are rarely full):
  right / wrong / none and exact text per configuration, by tag and wide
  or tall; R1's padding and turning into `m3-decisions.json`.

**What it decides:** the padding and turning every M3 crop uses; C's
recipe; the "untrained" rows of the report. **If it contradicts
CLAUDE.md's lesson** (the recogniser alone on tight crops doing as well
as RapidOCR on the whole photo), the lesson is corrected there, with the
owner's OK. **Commits:** `feat: m3 date parser for one crop's read, frozen`,
`feat: the crop experiment, untrained readers on date boxes`,
`docs: m3 plan, S2's result`

**Done 2026-11-13.** Job `73956`, read the same session. The README
(`experiments/m3-crop-reading/`) holds the question, the method, R1, the
owner's guess (written in before any code for the job), every table and
the decision; `summarise.py` rebuilds them from the reads. Departures: the
README went in first as its own commit (`d0ff195`); the summary script,
`crop_scores.py` and `store_text.py` aren't in the plan's layout; R1's
turning was overruled by the owner (below).

- **The owner's guess:** only `clean` better read alone; PP-OCRv6 the
  better reader; R1's pad 0.4. Measured: alone (turned) beats the full
  pipeline on every tag for both readers but small print for RapidOCR
  (the same); PP-OCRv6 reads more (181 store dates to 165) but 4 wrong to
  0; the pad is 0 (0.4 the worst).
- **The parser** (`reader/parse.py`, frozen `026755390a03…` in
  `m3.PARSE_SHA256`; `score` and `summarise.py` refuse any other). Written
  from real-train's dates without real-val (26 of its 1,057 are two parts
  with no year, `02.18`; 2 odd ones, `2021.19.05`), synth's (whose misses
  are years outside `dates.YEARS`), v1-train's and v3-train's expiry
  formats (all 11 read: tested) and gen-v2's 39 formats plus its 2 ranges.
  On every ExpDate real-train and synth date text (17,918, real-val's
  included, as a check of equality only) its race over `dates.py`'s own
  patterns gives exactly `dates.find_dates`. Every gen-v2 format reads to
  its printed date in title, upper and lower case **but `DD.MM.YY`**: in
  591 of 1,200 draws both readings make a date and `dates.py`'s year-first
  rule (ExpDate's) wins. Scoring generated crops by date (S10) must use
  the sidecar's parts and text, not parse the truth. The whole-read rule
  reads ExpDate's month-day texts as month and year; on real-val 1 truth
  depends on it, and 4 of 187 transcriptions give no date (left out of
  date scores).
- **`text.json`** (`store_text.py`, `scripts/export_store_text.py
  --values`; kept out of `store.py` and `store_train.py`, which M2b's
  running job imports: S4's `TEXT_SHA256` should follow suit while M2b
  runs). 114 photos (80 training, 34 validation), every date box by its
  label-file line: 198 expiry and mfg boxes, every one with a value (64 and
  74 training, 29 and 31 validation), 34 other dates without; no expiry box
  sits on a derived photo. **51 photos carry no EXIF capture month** (32
  training, 19 validation: all v1's); v1's dated ones are 2026-08, v3's
  2026-10. Its check ties it to the export's manifest (`842395a5…`) and
  each line to the manifest's labels. Written at `4d3166e`, SHA-256
  `168667105890…`; on the cluster `~/bestbefore-data/store/text.json`, 600,
  `find -perm /077` over the export: 0.
- **The laptop got its own `~/venvs/ocr-cpu`** with the cluster's versions
  (paddlepaddle 3.2.0 has a macOS arm64 wheel; paddleocr 3.7.0, paddlex
  3.7.2, numpy 2.3.5, opencv-contrib 4.10.0.84, onnxruntime 1.31.1,
  RapidOCR 1.2.3 with `--no-deps` and `six`), and the three PaddleX models
  (37 MB) copied from the cluster into `data/checkpoints/pretrained/
  paddlex/`. Smoke: 4 crops of each set, 156 reads in 8 s. **The laptop and
  `cn1` read those 156 alike:** every text identical, scores within 0.0002.
- **Libraries, as met:** RapidOCR 1.2.3 has no thread option; its three
  sessions take theirs from `rapidocr_onnxruntime.utils.SessionOptions`,
  replaced in the read step (they sit at `text_detector.infer.session`,
  `text_cls.infer.session`, `text_recognizer.session.session`). The read
  step records every ONNX Runtime session made and refuses one without the
  job's threads: 3 were made, all RapidOCR's, so **PaddleOCR 3.7 runs on
  Paddle, not ONNX Runtime**; it takes `cpu_threads`. RapidOCR returns
  `('', 1e-50)` for an empty read; its full pipeline drops lines under 0.5.
- **The cluster.** The three commits added files and changed only
  `slurm/m3_cpu.sbatch`; M2b's chain has no git or source-tree check, so
  the pull (`4d3166e`) changed nothing it runs while `73832` ran. The
  owner gave the word to submit; I ran `sbatch --cpus-per-task=8
  --mem=16G --time=01:00:00 slurm/m3_cpu.sbatch crop-experiment` (8 CPUs,
  not the plan's 24: the work was sized at minutes). It started at once
  on `cn1`, 18:55 to 19:34: cut seconds, models loaded in 56 s, 7,176 reads
  in 2,240 s, then scoring. The run folder (`~/bestbefore-data/generated/
  m3/crop-experiment/20261113-185541-m3-crop-experiment/`, 700, crops and
  per-crop reads) had 0 entries open; its reads were copied, without the
  crops, to `data/store/runs/` (700).
- **Slow on `cn1`:** the laptop's smoke promised about 6 minutes; the
  reads took 37. Per crop, the recognisers alone 27 to 40 ms (RapidOCR)
  and 87 to 102 ms (PP-OCRv6), the full pipelines 266 to 406 ms and 1.2 to
  1.5 s. TotalCPU 4 h 58 min in 38:55 on 8 CPUs; `sacct` MaxRSS 1.6 GB.
  Paddle printed `ReduceMeanCheckIfOneDNNSupport` 15 times and warned that
  `OMP_NUM_THREADS` isn't 1. Why it is slow wasn't looked into (Paddle's
  oneDNN meeting crops of every size, likely).
- **The result** (README, every table): on v1's 81 expiries in frame,
  baseline A on the whole photo 49 / 7 / 25, B 57 / 2 / 22; on the tight
  box, RapidOCR's full pipeline 34 / 2 / 45, its recogniser alone (turned,
  pad 0) **70 / 0 / 11**, PP-OCRv6's **78 / 0 / 3**. On all 198 store crops
  at pad 0, turned: PP-OCRv6 181 / 4 / 13, RapidOCR 165 / 0 / 33; on
  real-val 172 / 5 / 6 and 147 / 7 / 29. Every wrong store read alone at
  pad 0 is an mfg date (two one print's `FEB` read as `FE8`, parsed as
  August; a year digit; a day). The full pipeline's loss fits Scanify's
  cause: on real-val RapidOCR's pipeline reads 96 at pad 0 and 41 at 0.15,
  as the crops 30 px high or less, which skip its detector, fall from 112
  to 46. **CLAUDE.md's crop lesson was corrected, with the owner's OK.**
- **R1** (`results/runs/m3-decisions.json`): pad **0** (665 right at 0 and
  at 0.15, 564 at 0.4; the tie to the smaller), turning **not kept** (tall
  crops 0 / 0 / 82 as cut, 71 / 2 / 9 turned). **The owner kept turning
  (2026-11-13), a departure:** both wrong reads are the `FE8` misread in
  the right orientation (turning picked the right way up on every tall
  crop), and without turning no tall crop is read. `m3.CROP_DEPARTURES`
  ties it to this run; `m3.crop_recipe_used()` gives pad 0 with turning to
  S3 and baseline C, and a rerun of R1 doesn't inherit it.
- **For later** (the parser is frozen): a month number with a letter glued
  before it (`FE8 2025`) made a wrong date; a new version could refuse it.
- **Not checked:** exact text on store crops (S4 types it); the character
  error rate (the owner's, S5); confidences as decision 15 defines them
  (the libraries give a mean); why `cn1` is slow; the full set's speed on
  the laptop.

### S3. Crop shards · laptop, then a CPU job · *submits 1 CPU job*

**Needs gen-v2 on the cluster** (M2b S9's job). If it isn't there, the job
makes every other pile now and gen-v2's in S9's session.

- `reader/shards.py`, `scripts/make_crops.py`, `scripts/crop_sheet.py`.
- Piles: `expdate-real`, `expdate-synth`, `gen` (dates, codes, class-less
  tokens of 3 characters or more; turned upright by their block's
  quarter), and the suites `real-val`, `real-val-rot`, `real-val-rot180`
  (as cut), `synth-val`, `synth-val-v2` (targets as cut, so the orientation
  step is tested). Never ExpDate test.
- **Laptop trial** on gen-v2-sample and real-val: the records read back,
  and a sheet of 64 crops a pile for the owner (generated and ExpDate
  only).
- `slurm/m3_cpu.sbatch crops`: `short`, 24 CPUs, 48 GB, 4 h; one worker
  pool a pile; then `--check`. Estimate: gen-v2's 200,000 photos opened
  once (about 3.5 minutes of opening on 24 threads, plus decoding), about
  700,000 crops, about 3.5 GB.

**Check:** the manifests' counts against the sidecars and annotations;
every record decodes; a crop sheet per pile looked at. **Commits:**
`feat: m3 crop shards, lmdb records with text and turn`,
`docs: m3 plan, S3's crops`

**Done 2026-11-13.** Job `73958`, read the same session. Departures:

- `reader/piles.py`, not in the plan's layout: what each pile holds and
  where its crops come from; `reader/shards.py` holds the record and the
  LMDB; `crops.cut` cuts a stored crop. A trial pile, `gen-sample`
  (gen-v2-sample, the laptop's), and a smoke task, `crops-smoke`, which
  sized the job at the owner's ask.
- **`expdate-synth` leaves out the 14 synthetic copies** of validation
  photo `img_00277.jpg` (`m2.REUSED_VAL_COPIES`, M2's decision 18): 16,652
  dates, not the 16,674 of "What ExpDate and the generator hold", which
  counts all 11,858 photos. real-val decides checkpoints (decision 17).
- **The record:** `box` in floats rounded to 0.01 px, not whole pixels;
  `turn` is the turn a crop was given when cut (0 in a suite), and
  `tags["upright"]` the turn still needed to stand it upright: 0 in every
  training pile, a suite's truth for decision 14. JPEG 95 at 4:4:4 (no
  colour halved round small print).
- **An ExpDate date's parts come from the frozen parser** on its
  transcription (`parts_from: parser`): train and synth mark none. A
  generated date's come from its sidecar (`parts_from: sidecar`), never
  from its text, as S2 found they must.
- `m3.EDGE_JITTER` (0.10, the augmentation's edge jitter) is written now,
  so `make_crops.py` refuses to cut when the recipe's padding plus the
  jitter won't fit in the margin.

What was found:

- **The recipe** (`m3.crop_recipe_used`): pad 0 with turning kept, R1's
  run with the owner's departure; 0 + 0.10 fits the margin of 0.5. Every
  manifest keeps it. Nothing here depends on the pad: crops keep half
  their box's short side of margin.
- **ExpDate's own tall dates:** 78 synthetic date boxes are taller than
  wide (none in real-train or real-val). Of 25 looked at, 23 are upright
  text drawn tall and 2 sideways dot-matrix, so ExpDate's crops stay as
  the photo shows them (`shape` counted in the manifest).
- **The laptop trial** (real-val and gen-sample, 1,888 crops) took 1.6 s
  with 4 workers; `--check` passed; 1 worker and 4 wrote identical
  records. **The laptop's real-val and the cluster's are identical byte
  for byte** (187 of 187 JPEGs, boxes and texts).
- **The smoke** (job `73957`, the first 2,000 photos of each pile, 24
  CPUs): 26 s on `cn1`, every check passed. gen ran at 2.8 ms a photo
  (wall), opening a photo 52 ms per worker against the laptop's 4.4 ms;
  7.3 KB a crop in LMDB. The owner gave the word for 24 CPUs, 32 GB, 1 h.
- **The job** (`73958`, `short`, `cn1`, started at once): 21:38 to 21:44,
  5 min 45 s; TotalCPU 31 min; `sacct` MaxRSS 1.7 GB (sampled). The
  plan asked 4 h, far more than it took: opening gen-v2's 200,000 photos
  (37 GB) on 24 workers took 310 s, 1.56 ms a photo, 33.7 ms per worker
  (the smoke's cold first 2,000: 52 ms).

  | Pile | Crops | Photos | Seconds | `data.mdb` |
  |---|---:|---:|---:|---:|
  | expdate-real | 1,057 | 937 | 0.7 | 10 MiB |
  | expdate-synth | 16,652 | 11,745 | 6.6 | 188 MiB |
  | gen | 676,218 | 198,552 | 310 | 4,571 MiB |
  | real-val, real-val-rot, real-val-rot180 | 187 each | 165 each | 0.2 to 0.3 | 1.8 MiB each |
  | synth-val | 2,100 | 2,100 | 1.0 | 21 MiB |
  | synth-val-v2 | 2,400 | 2,400 | 1.2 | 26 MiB |

- **`--check` passed on all 8:** every record decodes, lies inside its
  crop, has text and sound class, role, turns and parts; the counts match
  the manifest; recounted from the sources, records + skipped = planned
  (nothing was skipped, and every wanted generated token had a box); the
  sources' hashes are unchanged; and the planned dates equal what the
  sources' own manifests hold (1,057 and 16,652 by M2's turned copies,
  483,566 by gen-v2's, 187 by M2's and M2b's turned copies, 2,100 and
  2,400 targets). Reading back gen took 5.4 s on 24 workers.
- **gen:** 483,566 dates (249,771 expiry, 206,780 mfg, 27,015 import),
  89,314 codes and 103,338 class-less tokens; 404,520 crops needed no
  turn, 102,330 and 101,129 a quarter either way, 68,239 a half; 228 are
  taller than wide once upright (steeply tilted blocks). 1,448 photos
  gave no crop: each has no block (gen-v2 skipped them, as its manifest
  counts). Its
  characters: space, `( ) , - . / :`, digits, every capital, and lower
  case but `q w z`; no `&` or `|`, which only keyword and separator
  tokens carry.
- **Suites:** real-val-rot's 187 crops are all tall, 103 to turn a
  quarter anticlockwise and 84 clockwise, as their photos turned;
  real-val-rot180's all need a half turn; synth-val keeps its 398
  sideways targets as cut, synth-val-v2 its 300 upside-down ones.
- **Parts:** 4 of real-val's 187 dates give the parser no date (as in
  S2), 12 of expdate-real's 1,057 and 4,034 of expdate-synth's 16,652
  (2,409 with a year from 2010 to 2014, outside `dates.YEARS`; 1,527
  without a 4-digit year; 98 other). Parts are for scoring; training
  reads the text.
- **Sheets looked at** (64 crops each; all 8 piles and both trial piles,
  in `$GENERATED_DIR/m3/crops/sheets/` and the laptop's
  `data/generated/m3/`): boxes sit on the print, texts match it, and
  every turned crop stands upright. **About 4 or 5 of 64 generated crops
  show no print a reader could read**, even enlarged (gen-sample's and
  gen's sheets alike): ink nearly the colour of its background, dots laid
  over the background photo's own print, or defocus. Their text is
  exact, but the photo doesn't show it. synth-val-v2's worn and
  low-contrast strata show the same. Asked by the owner afterwards, the
  worst were stretched to full contrast: `#318046` and `#66043` are pure
  noise. The generator's ink check passed them (0.094 and 0.045 against
  its bar of 0.04) before its camera added noise of about 5.5 grey
  levels. S5 leaves such crops out of training (the owner's go-ahead).
- **ExpDate has black photos:** 36 expdate-synth crops on 30 photos span
  under 16 grey levels inside their box; `img_06565.jpg`, all black (mean
  0.1), has two dates annotated. None in expdate-real or real-val; one in
  synth-val and one in synth-val-v2. They are kept: 0.2% of the pile.
- **Size:** 4.71 GiB of LMDB for 3.39 GiB of JPEGs (5.2 KB a crop): each
  record takes whole 4 KiB pages, 39% more; on the laptop's 16 KiB pages
  60% more. Quota 196.8 GB of 950 after the job.
- The whole test suite on the login node: 921 passed, 2 skipped (the same
  two), in 4 min 32 s.

**Not checked:** how readable generated crops are, beyond the sheets (no
measure over the pile); reading the piles at a training loader's pace,
from a GPU node (S5); every one of the 78 tall synthetic boxes (25 looked
at); the store pile (S4). The crops-smoke folder (`$GENERATED_DIR/m3/crops-smoke/`, 150 MB)
was left; the task remakes it.

### S4. Store text · owner in Label Studio, then laptop

- `scripts/propose_store_text.py`: one Label Studio task per v1 and v3
  photo, training and validation: each date box with S2's best read (the
  recogniser alone, R1's recipe) as a proposal, a turn choice, and a
  `life` box tool for shelf-life phrases.
- **The owner** checks every text, sets each sideways box's turn, and
  boxes the shelf-life phrase on each derived photo. About 230 boxes, an
  hour or so.
- `scripts/import_store_text.py`: the checks of [Store
  text](#store-text-s4), then `text.json` frozen (`TEXT_SHA256`); its
  numbered copy to the cluster; `make_crops.py --pile store` there (a
  minute in a CPU job), with `store-val` and `store-train` suites.
- **Then S8's role measurement** can turn tall boxes upright.

**Check:** every box has text and a turn; every expiry and mfg text parses
to its frozen value, or is listed and settled with the owner. **Commits:**
`feat: store date text, typed and frozen`, `docs: m3 plan, S4's text`

**Record (2026-11-15, laptop; 2026-11-16, the cluster).** Done at home,
where the cluster can't be reached, up to the cluster's copy and job;
those the next day, from campus.

Departures, each the owner's call or forced by M2b's running job:

- **`TEXT_SHA256` lives in `store_text.py`**, not `store.py` as
  [Store text](#store-text-s4) said: M2b's job imports `store.py`, and S2
  kept text.json's code out of it for that reason.
- **New files the layout didn't name:** `store_text_review.py` (the
  project's tasks and every import check, tested), and the scripts
  `propose_store_text.py`, `draft_store_text.py` and
  `import_store_text.py`; `export_store_text.py --text` writes the
  numbered copy.
- **The project was made through Label Studio's own API views,
  in-process** (the server stopped, the database backed up, every other
  project fingerprinted unchanged), not through the browser as in M2b: its
  tasks file (310 KB) is too big for the page. Label Studio strips a
  `data:` picture from the instructions, so the turn picture is a CSS
  background in an allowed `<style>`.
- **Turns are chosen by which way the print reads** ("upright", "reads
  bottom to top", "reads top to bottom", "upside down"), never as degrees,
  with a picture of each; `store_text.TURNS` maps them to anticlockwise
  quarter turns, tested on a made-up crop with `np.rot90`, PIL's transposes
  and `crops.cut`.
- **Claude drafted every text, the owner checked, Claude submitted** (the
  owner's requests): Claude read all 232 boxes cut from the full-size
  photos, turned by OCR's turn, and fixed 27 texts and 2 turns; the draft
  was loaded as a second prediction the tasks open with. The owner went
  through the photos and changed 3 tasks: two shelf-life boxes made a
  little bigger (one took in a last letter Claude's box had cut), and an
  mfg box relabelled `other_date`. Labels are frozen and the import refuses
  a relabel, and that pack prints `MFG DATE` beside the date, so it was
  submitted as `mfg`, told to the owner. Claude then read all 242 boxes
  again on sheets and submitted the 114 tasks, at the owner's word, as
  the owner's account.
- **A shelf-life box on a photo that isn't derived:** decision 6 says
  every photo that prints a shelf life; the slice said each derived photo.
  The owner found one: an other-face photo of a jar showing only "Best
  Before 1 Year from Mfg. Dt." on a red band. It is boxed. Nothing to
  check it against (no frozen expiry); it trains the reader on the phrase.

What was found:

- **OCR's proposals** (PP-OCRv6 small's recogniser alone, pad 0, turned;
  S2's reads for the 198 expiry and mfg boxes, 34 others read fresh on
  the laptop): text exactly right on 205 of 232 boxes (expiry 87 of 93,
  mfg 90 of 105, other 28 of 34), turn right on 230. Its misses: slashes
  read as other characters (`28/07126`, `10/03V2027`), `FE8`/`FER` for
  FEB, `MAP` for MAR, `Aprii`, missing spaces (`MAR2025`), an 8 read as 9
  in dot-matrix, a red pen stroke read as a 9, an ink blob as a full stop;
  and 2 turns it called upside down on clear jar bottoms, where the print
  shows through the jar and reads upright.
- **Turns** over the 242 boxes: upright 183, reads bottom to top 36, reads
  top to bottom 19, upside down 4.
- **Boxes that hold a keyword:** 6 boxes on 3 photos of one hand-stamped
  pack take in `EXP.` and `MFG:` (M0's rule was the date alone). The boxes
  are frozen (M2b's detector trained on them; the import refuses a moved
  box), so the text follows the box: `EXP.FEB 2027`. A reader must learn
  to read what its crop shows; the parser finds the date inside.
- **Shelf-life phrases, 10 boxes:** every one of the 9 derived photos (24
  months 4, one year 2, 18 months 2, 24 months from packaging 1), plus the
  other-face jar. Mfg plus the printed shelf life gives the frozen expiry
  on all 9. Looked for on every photo: OCR's whole-photo lines from M2b's
  keyword review (1,000 px) found phrases on only 4 of the 10, missing
  every one printed on a coloured band, as Scanify found; so each of the
  123 `due` keywords M2b boxed (on 107 photos) was looked at with its
  line, and the 7 photos with none were looked at whole. Not boxed: "after
  opening, use within 3 months" (not a shelf life from manufacture) and
  "Best Before: as printed on pack".
- **Partly hidden print:** on 4 photos of clear lids and jars, the treats
  behind the plastic hide some dot-matrix digits. The full printed date
  was typed (it matches the frozen value), not `#`.
- **The import** (`import_store_text.py`): all 114 photos reviewed, every
  box upright and inside its photo, every date box unchanged and none
  added, every box with one text and one turn; **0 mismatches** with the
  frozen values (S2's DD.MM.YY trap never occurs on the store's texts), so
  `settled.json` was never needed. Notes: the 2 turns other than OCR's.
  `text.json` written twice, byte-identical; frozen
  (`TEXT_SHA256 = b8d872f5…`). Its numbered copy (`--text`, version
  "text", no photo name) is checked against the frozen values, months and
  labels of the export.
- **The store's piles** (`reader/piles.py`, cut from the export's upright
  copies, `train_0` and `val`): `store` 178 crops on 77 photos (dates:
  expiry 64, mfg 74, other 31; and 9 shelf-life phrases, class-less),
  turned upright by the owner's turns; suites `store-train` 169 and
  `store-val` 63 (expiry 29, mfg 31, other 3), cut as they lie with the
  turn in `tags["upright"]`. The plan's 167 and 62 are the frozen boxes:
  one slip's mfg box isn't exported, and M2b's 4 added dates come on top
  (3 training, 1 validation). Parts come from the frozen values
  (`parts_from: frozen`); other dates carry none. Suites hold dates only,
  so the one validation shelf-life box is in no pile. `missing()` refuses
  a text.json that isn't the frozen text's copy for this export.
  `VISIBILITY_FILTERED` names the piles S5 may filter: never the store's.
- **Owner-only:** `make_crops.py` makes and checks the store piles under
  umask 077 (folders 700, files 600) and refuses a root inside the
  checkout that isn't under `data/store/`; `crop_sheet.py` keeps their
  sheets inside the pile's folder or under `data/store/`. `all` never
  includes them.
- **The laptop trial:** the three piles in 1.3 s, `--check` passed (records
  + skipped = planned; dates = the export manifest's count); the label
  files' boxes match text.json's to 5e-7; 0 files open to others. On the
  sheets every one of the 178 `store` crops stands upright on its print,
  and the 63 `store-val` crops lie as the photos show them.
- **The cluster (2026-11-16):**
  - **M2b's job had ended:** job B (`73832`) ran 2026-11-13 09:09 to
    11-14 05:53 on `cn5` and logged "nothing left that a GPU job could
    do"; `73906` (A's replacement) and M3's `73946` and `73947` stay
    held. None of the pull's 14 files is among the 23 modules that M2b's
    chain and the scripts it starts import (traced through their
    imports), so the cluster was pulled to `c26e306`, its tree clean.
  - **text.json:** the cluster held S2's values-only copy, moved to
    `~/bestbefore-data/backups/` (700, the file 600). The numbered copy
    was written over `ssh` under umask 077, and its SHA-256 (`52879c53…`)
    checked before it took the old one's place. The export's manifest
    hashes alike on both machines. `missing()` passed for the three
    piles on the login node.
  - **A task for the job:** `slurm/m3_cpu.sbatch store-crops` (`554a69f`,
    a commit the slice didn't name) makes the three piles, checks them
    (`--check`), draws a sheet each inside its own folder, and prints the
    size and the entries open to others. Submitted by Claude at the
    owner's word: job **`73965`**, `short`, 4 CPUs, 8 GB, 30 minutes. It
    waited 25 s (showing `Nodes required for job are DOWN…` meanwhile)
    and ran 11 s on `cn1` (TotalCPU 8 s; `sacct` sampled no MaxRSS).
  - **Read back:** `--check` passed on all three (178, 169 and 63, the
    laptop trial's counts). A separate read-back of every record against
    text.json (text, class, role, parts from the frozen value, turn,
    `upright`, each box once) found 0 problems. **All 410 crops are
    byte-identical to the laptop trial's**, JPEGs and records alike,
    where generated photos match only about 90% (M2b S9): cutting and
    PIL's BOX shrink don't drift between the machines. 3.9 MB with the
    sheets. Folders 700, files 600, 0 entries open to others under the
    piles, the export and the backup; the run record
    (`results/runs/…-m3-crops`, counts only) names no photo. Quota
    197 GB of 950.
  - **The whole test suite** at `554a69f` on the login node, niced: 953
    passed, 2 skipped, in 3 minutes. The first try died when the laptop's
    `ssh` link dropped (`Broken pipe`); run again under `nohup`, it
    finished.

**Not checked:** which 2 tests skipped on the cluster (the run didn't
print reasons; several tests skip by marker without the laptop's fonts,
builds or samples), and the suite on the laptop; the cluster's sheets by eye (its crops are
byte-identical to the laptop's, whose sheets were looked at); a
shelf-life phrase with no `due` keyword boxed beside it and missed by
OCR, on a photo that has a keyword elsewhere. **Left on purpose:** every
photo whose expiry depends on its phrase (the 9 derived) has it boxed and
checked, so a missed one could only be on a photo that prints its expiry
too, and would cost the reader one training example of a phrase (it has
9), never a value or a score. Finding one means a new version of the
frozen text, its export and the store job again (see Later).

### S5. The CRNN · laptop, then a CPU smoke

- `reader/charset.py`, `reader/crnn.py`, `reader/data.py`,
  `reader/train.py`, `reader/onnx_run.py`, `scripts/train_reader.py
  --reader crnn --arm all --seed 0`, `scripts/export_reader.py`.
- **`ctc.greedy_decode` and `metrics.cer`** are written by Claude, not
  the owner (the owner's choice, 2026-11-13: a change from this plan's
  first version), against tests written first, then **walked through
  with the owner line by line** (`tests/test_ctc.py`, `tests/test_reader_metrics.py`):
  repeats merged, blanks dropped, a repeated character kept when a blank
  separates it (`2 0 0 -> "20"`, `2 0 - 0 -> "200"`); `cer("08/2027",
  "08/2021") = 1/7`.
- **Tests:** the mix's shares and seeding; design balance; padding and
  jitter stay inside the margin; width buckets pad less than random
  batches; the visibility measure on made-up crops (print at falling
  contrast under fixed noise falls with it; print visible in colour only
  still scores; a crop under the cut-off is never drawn); the CRNN's output frames for a 320 px crop; a tiny overfit (50
  crops, loss near zero); ONNX reads equal PyTorch's.
- **Empty crops left out of training** (moved from Later, the owner's
  go-ahead 2026-11-13, after S3's sheets). About 4 or 5 of every 64
  generated crops show no print at all, even with their contrast
  stretched to full range (the generator checks its ink before the camera
  adds noise, blur and glare), and ExpDate's black synthetic photos give
  36 blank crops; each still carries its text. A reader trained on them
  learns to answer a date from nothing, the wrong read M3 most wants to
  avoid. So:
  - `reader/data.py` gets a **visibility measure** of the stored crop:
    how far the print inside the box stands out from the crop's own
    noise, in colour (S3's `#441001` shows its print in colour only).
    It is computed once per record by a pass over each training pile (a
    CPU job: `m3_cpu.sbatch visibility`) and saved beside its LMDB.
  - **The cut-off is set by eye, before any training:** sheets of
    training crops sorted by the measure, from piles `gen`, `expdate-real`
    and `expdate-synth`, looked at with the owner; the cut-off is where
    the print stops being readable to a person looking hard. Faint,
    blurred but readable print stays: it is what the store's dot-matrix
    and small print look like. Written into `m3.VISIBLE_MIN` with the
    sheets it was chosen on.
  - `mix()` skips training crops under the cut-off. **Suites are never
    filtered** (a reader scored on them is scored on every crop); their
    measure is recorded so a suite can be split by it.
  - **Check:** how many each pile loses (about 5% expected for `gen`; over
    10% of any pile means look again before training), a sheet of the
    dropped crops (nearly all empty) and one of the kept crops just above
    the cut-off (all readable).
- **Smoke:** `m3_cpu.sbatch smoke-crnn` (`short`): 2,000 steps at batch 64
  on `all`; the loss falls; ONNX parity; images a second (the GPU
  estimate's base).

**Commits:** `feat: crnn reader with ctc, the training stream`,
`feat: ctc greedy decoder and character error rate`,
`feat: ctc readers exported to onnx, one pre and post`

**Added 2026-11-16, before S5's code** (the owner's go-ahead; no rule,
weight, budget, setting or share of the plan changes):

- **Four feat commits, not three**, in this order:
  `feat: ctc greedy decoder and character error rate` (with
  `reader/charset.py`, which the decoder needs);
  `feat: ctc readers exported to onnx, one pre and post`
  (`reader/onnx_run.py`: the one preprocessing, width batches, the
  post-processing, ONNX Runtime sessions at the job's threads, the export
  of any CTC module); `feat: crnn reader with ctc, the training stream`
  (the CRNN, `reader/data.py` with the visibility measure,
  `reader/train.py`, the scripts, the CPU job's tasks); then, after the
  measure's job and the sheets, `feat: m3 visible cut-off, set by eye on
  the sheets` (`m3.VISIBLE_MIN` alone). The cluster runs committed code,
  so the measure is committed before the cut-off can be chosen, and the
  cut-off can't ride in the CRNN's commit. Docs commits as every slice's:
  this one, the record, CLAUDE.md's cluster facts.
- **New files:** `scripts/visibility.py` (the measure over piles, the
  sheets sorted by it, the cut-off's check), `tests/test_onnx_run.py`. The
  measure is kept beside each pile's `data.mdb`: `visibility.npy`, one
  float a record in key order, and `visibility.json` (the measure's code
  hash, the pile's manifest hash, its quantiles).
- **Measured on every pile**, the suites and the store's included (those
  under umask 077), so S10 can split any suite by it; only
  `piles.VISIBILITY_FILTERED` is filtered.
- **The measure**, prototyped on the laptop's gen-sample (1,701 crops) and
  real-val (187) and chosen on their sheets: the crop shrunk so its box's
  short side is 12 px (strokes about 1.5 px, the scale print is read at);
  the box's colours, slow shading taken out, projected on their main
  colour axis, so print that differs in colour only counts; their 5th to
  95th percentile spread, over 3.29 times the crop's own noise at that
  scale (a robust Laplacian estimate over the whole crop, at least 1 grey
  level). White noise alone scores about 1. On gen-sample: its two
  pure-noise crops 2.6 and 2.7 (their noise is blotchy, which the estimate
  undercounts), noisy but readable print 3.3, faint readable 4 to 9, clear
  print 8 to 70; real-val's lowest is 5.3, and readable. Rejected on their
  sheets: a median background (bold print scores as empty), noise taken
  from the crop's margins (neighbouring lines and band edges make clear
  crops score as empty), noise after smoothing worked out on paper
  (blotchy noise breaks it). **Its known limit:** ink nearly the colour of
  a textured surface (gold, olive) scores 5 to 6, above some faint
  readable print, so such crops mostly stay in.
- **The smoke also times the loader alone** (16 workers, no model: the
  GPU job's loader) and LMDB's random reads, and trains in bf16 on the CPU
  as the GPU run will, falling back to fp32, said in its log, if a bf16
  convolution fails on the node (llama.cpp's AMX path died on `cn1`, S1).

Choices the plan left open, fixed now:

- Case folds to upper (`Jan`, `JAN` → `JAN`); a character outside the 46
  becomes `?`, in training targets and in every score (`charset.fold`).
  S2's `crop_scores.fold` stays as it was (it scored dates, not text).
- A decoded character's probability is the highest over the frames it
  spans.
- A batch's right padding is 0 after normalising (mid-grey, as PP-OCR
  pads), and the frames over it are neither trained on (CTC's input
  lengths are each crop's own frames) nor decoded. A crop resizes to at
  least 8 px wide.
- The edge jitter is ±10% of the box's **short side** (its print height;
  `m3.EDGE_JITTER`'s margin check assumes it).
- Augmentation's open numbers: the turn about the box's centre, the
  margin filling the corners; brightness a gain of 0.7 to 1.3, contrast
  0.7 to 1.3 about the mean, a colour cast a gain of 0.9 to 1.1 a channel.
- Width buckets: each loader worker draws 16 batches' worth of crops,
  sorts them by width, cuts them into batches and hands them out in random
  order.
- Checkpoints are scored in fp32, as ONNX runs, with the orientation step
  (decision 14) on exact text after folding.
- The laptop gets `onnx 1.23.2` (the `read` extra's pin; the exporter needs
  it) and `ml_dtypes 0.6.0`, nothing else moved; its onnxruntime stays at
  1.31.0 (1.31.1 pinned), as baseline A runs on it.

**Record (2026-11-16, laptop and cluster).** Jobs `73966` (the measure),
`73967`, `73969`, `73970` and `73971` (smokes), `73968` (a one-off
diagnosis). Commits beyond the departures above, each the owner's word:
`fix: m3 training stops at a non-finite step and names its crops` and
`fix: m3's non-finite report names the layers, replays the step and keeps
it`, both forced by the smoke (below); `smoke-crnn fp32`, a second argument
to the CPU task.

Before the code:

- **The cluster:** reachable from campus; at 15:34 `squeue --me` showed
  M3's `73946`, `73947` and M2b's `73906` held, nothing running, so no
  M2b chain could be touched; its tree clean at `554a69f`. Every pull's
  diff was read first: M3 files, `m3.py`, `reader/crops.py`,
  `m3_cpu.sbatch` and docs; none is imported by `m2b_chain.py`, `m2b.py`
  or `chain.py`.
- **The laptop's venv** lacked `onnx`, which torch 2.11's legacy exporter
  (`dynamo=False`) imports; its default exporter needs `onnxscript`, which
  neither machine has. `onnx 1.23.2` and `ml_dtypes 0.6.0` were installed
  against a freeze of everything else, which didn't move.
- **An ONNX trap, found before the code:** `torch.onnx.export` puts the
  module it is given back in that module's own mode, and a wrapper made
  fresh starts in training mode, so exporting `Wrapper(model)` left the
  CRNN's BatchNorm on batch statistics (its convolutions' output off by as
  much as itself; first read as ONNX disagreeing). `onnx_run.export` puts
  the wrapper in eval mode; a test keeps BatchNorm statistics unlike any
  batch's so the trap would show.

The decoder and CER (walked through with the owner):

- Tests first (`test_ctc.py`, `test_reader_metrics.py`,
  `test_reader_charset.py`: 40), then the code; the owner predicted before
  each ran. `0 0 - 8 / / 2 - 2 0 2 7 7`: the owner said `08/2027`, the
  decoder `08/22027` (the blank between the two 2s keeps both). CER of an
  empty read and of a read said twice: the owner said 1 and 8/7, right.

The CRNN and the stream:

- **The CRNN** as the plan's table: 4,552,048 parameters; 80 frames for a
  320 px crop. On the laptop (Apple M2, 4 threads, float32) a training step
  at batch 16 and 256 px took about 0.5 s. bf16 runs on both CPUs; the
  laptop's is far slower than its float32, so nothing bf16 is timed there.
- **A narrow CRNN overfits 50 crops** (`(8, 16, 24, 32)`, hidden 32, lr
  5e-3): 377 steps, 39 s, 50 of 50 read exactly. CTC's plateau is plain in
  it: about 150 steps at a loss near 2.7, the reader answering mostly
  blanks, before it breaks.
- **Tests:** the mix's shares (40,000 draws within a point of the weights;
  `exp` a third and two thirds), seeding per run and worker, the store's
  design first (8, 3 and 1 crops each drawn a third of the time),
  padding and jitter inside the margin (300 random boxes, S2's three pads),
  width buckets under half the random batches' padding, a crop under the
  cut-off never drawn, the measure on made-up crops, ONNX parity for the
  CRNN, a run end to end, the smoke script end to end.

The visibility measure:

- **Prototyped on the laptop's gen-sample and real-val** (6 variants, each
  on a sheet of its lowest crops, rejected as the departures say). The one
  kept, on made-up print under noise of 6 grey levels: contrast 96, 48,
  24, 12, 6, 0 gives 15.0, 8.6, 4.9, 2.9, 1.9, 1.2; red on green of one
  luma 12.8, its grey copy 2.1. 0.5 ms a crop on the laptop.
- **A second known limit, from the sheets:** heavy defocus. Blur takes the
  noise away with the print's detail, so a smudge where print was still
  stands out (gen-sample #743, `15.03.2030` blurred past reading: 16.3).
- **Job `73966`** (`short`, `cn1`, 24 CPUs, 16 GB; started at once): 1 min
  49 s for 699,398 crops in 11 piles; gen's 676,218 in 72 s. The store's
  three piles measured owner-only, 0 entries open.

  | Pile | Crops | 0.5% | 1% | 2% | 5% | 50% | Lowest |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | gen | 676,218 | 3.79 | 4.47 | 5.38 | 7.14 | 22.8 | 0.00 |
  | expdate-synth | 16,652 | 4.86 | 5.97 | 7.22 | 9.40 | 30.5 | 0.00 |
  | expdate-real | 1,057 | 7.08 | 7.81 | 9.11 | 11.97 | 39.5 | 5.32 |
  | real-val | 187 | 6.32 | 8.85 | 11.14 | 13.75 | 39.9 | 5.34 |
  | synth-val | 2,100 | 5.91 | 6.46 | 7.73 | 10.37 | 32.8 | 2.42 |
  | synth-val-v2 | 2,400 | 6.47 | 7.69 | 9.13 | 11.73 | 33.5 | 3.91 |
  | store | 178 | 7.60 | 7.77 | 8.09 | 9.14 | 29.4 | |
  | store-val | 63 | 9.17 | 9.39 | 9.90 | 10.69 | 33.2 | |

  Real print never scores low: no real-val or ExpDate real crop under 5.3,
  no store crop under about 7.5.
- **The cut-off, 3.0, set by eye with the owner** on gen's, expdate-synth's
  and expdate-real's band sheets, then the check at 3.0 (on the login node,
  niced, seconds): gen drops 1,168 (0.17%), expdate-synth 28 (0.17%, its
  black photos), expdate-real none. Under 2 every crop is empty (black,
  flat, noise); 2 to 3 nearly all; 3 to 3.5 about half readable once
  stretched; above, readable outnumbers empty. Of 64 dropped gen crops
  about 55 are empty, the rest print seen only stretched through heavy
  noise; of the kept just above (3.0 to 5.5) about one in six is empty, of
  the kinds the measure can't see. At 2.5 gen would lose 429 (0.06%), at
  3.5 2,424 (0.36%), as mixed. Sheets in
  `$GENERATED_DIR/m3/crops/sheets/visibility/` (and the laptop's
  `data/generated/m3/crops-cluster/`).
- **S3's "4 or 5 of 64" isn't borne out:** the measure drops 0.17% of gen,
  not about 7%. Whether the eye overcounted or the rest are the textured
  and blurred kinds the measure can't see wasn't looked into.

The smoke (`m3_cpu.sbatch smoke-crnn`, `short`, 24 CPUs, 32 GB, 2 h; each
started at once):

- **bf16 training on the CPU gave NaN, three times out of three, all on
  `cn1`.** `73967` (`2b3223b`): the loss NaN in the first 50 steps;
  cancelled at 2 min 43 s. The job's pre-check (one bf16 convolution,
  forward and backward) had passed, so its float32 fallback never came in.
  `73969` (`2b5e25a`, with the new stop): stopped at step 202, the loss
  finite (3.19), the gradient norm NaN, no crop's loss infinite. `73970`
  (`679849a`, with the replays): stopped at step 34. Replayed in that
  process from the same weights, the step gave a NaN in **one tensor's
  gradient, `cnn.18.weight`** (block 4's second convolution, 384 to 384),
  twice alike; in float32 and with oneDNN off (bf16 kept, PyTorch's own
  kernels) every gradient was finite. In the step itself all 39 gradients
  were NaN only because clipping multiplies each by a factor worked out
  from the NaN norm. So the fault is **oneDNN's bf16 convolution weight
  gradient**, not the data or the code. It isn't fixed to the batch: the
  kept step (batch and weights, owner-only in its checkpoint folder)
  replayed in a fresh process on the login node `mn1`, same CPU model, 22
  threads, gave finite gradients at every ISA oneDNN was allowed (default,
  `AVX512_CORE_AMX`, `AVX512_CORE_BF16`, `AVX512_CORE`). The process's own
  history decides it (oneDNN reusing memory after many batch shapes,
  likely), or the node; not looked into further.
- **The one-off diagnosis** (`73968`, `cn1`, 4 min 12 s;
  `~/bestbefore-data/env/m3-s5/diag/`, not in the repo): the `all` stream
  read in-process, 150 steps each in float32, bf16, and bf16 with oneDNN
  kept off AMX (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16`): all finite, the
  three runs' losses alike to 4 digits (3.1538, 3.1539, 3.1541 at step
  150); on one batch bf16's loss matched float32's (21.7147, 21.7146).
- **The stop it led to (both fixes):** a step whose loss or gradient norm
  isn't finite now stops the run before its update, and the run's record
  gets the step, the layers whose gradients aren't finite, the four
  replays, each crop's pile, record number, width, text length and own
  loss, and the batch and weights kept beside the checkpoints. Ten
  million crops of NaN can't happen silently in the GPU chain.
- **The float32 smoke passed** (`73971`, `smoke-crnn fp32`, `cn4`, 18 min 2
  s): the loss fell from 8.06 (steps 1 to 50) to 1.26 (1,951 to 2,000);
  CTC's plateau held about 3.0 to 3.3 from step 100 to 600 with no exact
  read until step 1,000, then broke (pooled exact 0.07 at 1,100, 0.43 at
  1,300). The best checkpoint, step 1,800: pooled 0.581, real-val 0.813,
  synth-val-v2 0.563; at step 2,000 real-val 0.818 (CER 0.056),
  synth-val-v2 0.558 (CER 0.172). **ONNX parity 1.0**: 374 of 374 reads
  (real-val, both turns) alike, 8.4 ms a read through ONNX Runtime on 22
  threads. 161 crops a second training (fp32, 22 threads, 2 workers),
  waiting for the loader 1% of the time; 20 evaluations took 231 s
  (11.5 s each for 5,174 reads). Drawn: expdate-real 12,716 (9.9%),
  expdate-synth 25,536 (20.0%), gen 89,117 (69.6%), store 631 (0.49%), as
  weighted. 302 of 128,000 crops (0.24%) had a text longer than their
  frames could hold: CTC can't lay them out, and their loss is dropped.
- **The loader alone** (16 workers, batch 256, the GPU job's): on `cn4`,
  which had never read gen, 14,094 crops a second (881 a worker), LMDB's
  random reads 0.82 ms each, a decode 0.14 ms; on `cn1`, gen in its file
  cache from earlier jobs, 20,984 to 22,203 (0.02 ms a read), and 15,508
  (0.68 ms) three and a half hours after its last read. 4.9 KB a record.
  **For the GPU estimate:** at 14,000 crops a second, a run's 10 million
  crops need at least 12 minutes of loading; the GPU's own pace is
  unmeasured, so whether the loader limits it waits for the first GPU
  run.
- **Each commit's tests alone**, in a worktree with absolute `.env` paths,
  nothing skipped: `1ae2da8` 88, `272f1de` 105, `a15ee90` the whole suite
  (1,050), `2b3223b` 78, `2b5e25a` 80; **the whole suite at `679849a`,
  S5's last code: 1,053 passed** in 3 min 43 s on the laptop.

**Not checked:** bf16 on a CPU node other than `cn1`, and float32 on
`cn1`, as whole runs; which oneDNN kernel or state gives the NaN; bf16 on
the GPU (CUDA kernels, not oneDNN: the plan's bf16 stays for the GPU,
guarded by the stop); the loader on a GPU node (`cn5`, `cn6`); the
whole suite on the cluster at S5's last commit; `sacct`'s TotalCPU and
MaxRSS, which these jobs left empty; the measure's sheets for
expdate-real by eye beyond its bands (it loses nothing at 3.0).

### S6. PP-OCRv6: the route and the fine-tune · laptop, then CPU checks

- `reader/ppocr.py`; the route check in `m3_cpu.sbatch ppocr-route` (the
  three conditions under [PP-OCRv6 small](#pp-ocrv6-small)); our ONNX path
  against `paddleocr`'s reads from S2 (99.5%).
- PyTorch route: `train_reader.py --reader ppocrv6`; Paddle route:
  `~/venvs/paddle-gpu`, the config with overrides, the LMDB or label
  files, the ONNX export. Either way a CPU smoke (200 steps) and parity.

**Check:** the route recorded with its evidence. **Commits:**
`feat: pp-ocrv6 small, its onnx path and the fine-tune route`,
`docs: m3 plan, S6's route`

**Done 2026-11-23. The route is PyTorch: all three conditions hold**
(job `74157`, `results/runs/m3-decisions.json`'s `ppocr_route`, at
`ad2da0b`). The ONNX path reads S2's crops as PaddleOCR did on 96.6% of
reads, under the plan's 99.5%: **a departure the owner kept** (below).
Departures besides: a third commit, `test: pp-ocrv6 export tolerance fits
x86 arithmetic` (`c482135`); `scripts/ppocr_route.py` and
`tests/test_reader_ppocr.py`, which the layout doesn't name; one diagnosis
job, `74158`, outside the repo (`~/bestbefore-data/env/m3-s6/diag/`), as
S1's and S5's.

Before the code:

- **The state:** the laptop clean at `6ae4799`, pushed. The cluster's
  checkout at `33a306a` (pulled for M2c S1 at 16:41), clean; at 18:03
  `squeue --me` showed only M3's `73946` and `73947`, held, nothing
  running, so it was pulled to `6ae4799`. Three submit slots free; `short`
  had 2 idle nodes. The status lines this session was to commit first
  were already in `6ae4799`.
- **The laptop's venv** got transformers 5.22.2 (the cluster's, the `vlm`
  extra's pin) by the constraints method: 20 packages added at the
  cluster's versions, nothing else moved, `pip check` clean. peft and
  accelerate weren't added (nothing here needs them). The PP-OCRv6 ONNX
  and safetensors folders were copied from the cluster; their SHA-256s
  match `docs/datasets.md`.
- **transformers' module** (`PPOCRV6SmallRecForTextRecognition`, 5,275,238
  parameters): backbone, pooling, an SVTR neck of two attention blocks
  with **no attention mask**, a linear head to 18,710 classes (the blank,
  18,708 characters, the space), a frame every 8 px. Its forward ends in a
  softmax, so `ppocr.PPOCRv6` calls it part by part to get the linear's
  logits for CTC; their softmax equals the library's exactly. On noise at
  widths 64 to 800 px it reads as the official ONNX file to within 9.3e-5.
  Eager attention (transformers refuses sdpa for the backbone when asked
  by name; its default sdpa differs from eager by about 1e-6).
- **The laptop's first look** (40 real-val crops, 240 of S2's reads, the
  official ONNX file): M3's own layout matched 157, BGR with padding to at
  least 320 px 226, and PaddleX's exact preprocessing 236, its 4
  differences all upside-down reads of 0.69 to 0.78. Upright, BGR padded
  to at least 320 and squeezed only past 3,200 px matched 120 of 120.

What PP-OCRv6 needs, now `ppocr.spec()` (an `onnx_run.Spec` beside M3's,
whose own rules are unchanged; the CRNN's tests pass as they were):

- **BGR** (its config's `DecodeImage img_mode: BGR`; S2 handed PaddleOCR
  BGR crops), every batch padded to **at least 320 px** (its training
  width, as PaddleX pads), squeezed only past **3,200 px** (PaddleX's cap,
  not M3's 480), its dictionary and case. A text's characters outside the
  dictionary are dropped, as PaddleOCR's label encoder does.
- **Batches of one padded width only.** With no mask, the attention spans
  the padding, so a crop padded to a wider neighbour reads otherwise: on 4
  real-val crops in one batch, 9 of 24 reads matched PaddleOCR's, one a
  call 22. On the full set mixed batches matched 1,055 of 1,122, one
  width a batch the same 1,084 as one a call. Training's batches still pad
  to their widest; the width buckets keep that small.
- **A trap, found on the laptop:** a forward pass in training mode moves
  BatchNorm's running statistics. The gradient check first ran on the
  model itself, which then no longer read as the ONNX file (0.83 apart);
  it now works on a copy, and a test checks the weights are unchanged.

The check (`m3_cpu.sbatch ppocr-route`, job `74157`: `short`, `cn1`, 24
CPUs, 64 GB, `OMP_WAIT_POLICY=PASSIVE`; started at once, 18:28:51 to
18:39:00, TotalCPU 2 h 0 min, MaxRSS 28.2 GB by `sacct`'s sample). Every
ONNX Runtime session at 24 threads, torch at 24 for the reads, 22 for the
smoke:

- **S2's real-val crops**, its own PNG files, every padding and turn S2
  read with PaddleOCR's recogniser alone: 1,122 reads (187 crops, 3 pads,
  2 turns). The official ONNX file through our processing:

  | Layout | All | Upright | Turned |
  |---|---:|---:|---:|
  | M3's own (RGB, padded to the crop, squeezed past 480) | 676 | 527 | 149 |
  | BGR | 668 | 520 | 148 |
  | BGR, at least 320 | 1,077 | 553 | 524 |
  | **PP-OCRv6's spec** (one a call, or one width a batch) | **1,084 (96.6%)** | **557** | **527** |
  | the same in mixed batches | 1,055 | 550 | 505 |

  After decision 14's choice between the two turns, 551 of 561 crop and
  padding pairs chose the same text (98.2%).
- **The diagnosis** (`74158`, `cn1`, 8 CPUs, 18:32:44 to 18:34:41):
  PaddleOCR run again on the same crops reproduced S2's 1,122 reads
  exactly, in 17 s. Through the official ONNX file:

  | Processing | Same as S2 | Upright | Upright reads exactly right (of 561) |
  |---|---:|---:|---:|
  | ours, a crop's own frames (as scored) | 1,084 | 557 | 490 |
  | ours, every frame | 1,095 | 560 | 487 |
  | **PaddleX's own, every frame** | **1,122** | **561** | 488 (S2's) |
  | PaddleX's own, a crop's own frames | 1,111 | 558 | 491 |

  So **the ONNX file, its dictionary, BGR and the 320 px padding are
  right**, and ONNX Runtime adds nothing on x86. The gap is two of M3's
  shared rules. Reading only a crop's own frames (S5's rule) changes 11
  reads: on 3 upright ones PaddleOCR reads a spurious last character in
  the padding (`2021.03.151` for `2021.03.15`), so own frames read 3 more
  exactly right. Widths rounded up to 8 px change 27, 26 of them upside
  down and one upright made wrong (`2022.01:29`). The laptop's 4
  differences under PaddleX's processing were its arm64 arithmetic.
- **The owner's decision (2026-11-23): keep M3's rules for PP-OCRv6**, the
  parity's purpose met by the 100% above. Baseline C so reads a little
  better than PaddleOCR itself, and the fine-tune is trained and read the
  same way, so C against it is what training adds.
- **Condition 1 holds:** on 64 real-val crops (pad 0, upright, their
  ExpDate text) the CTC loss is 3.632; all 178 tensors get a finite
  gradient, none all zero, norm 72.3.
- **Condition 2 holds:** transformers' module read the 1,122 reads exactly
  as the ONNX file did (1.0).
- Times a read: the ONNX file 3.65 ms one a call, 1.65 ms in batches of one
  width; the module in PyTorch 4.13 ms in batches.

The smoke (`train_reader.py --reader ppocrv6 --smoke`, the same job; the
recipe, `m3.PPOCR_RECIPE`: lr 5e-5, 3% warmup, cosine, batch 128; AdamW's
weight decay the loop's 1e-4, as the plan sets none for PP-OCRv6;
clipping at 5; float32, bf16 having given NaN on these CPUs in S5; 2
loader workers):

- **Condition 3 holds:** the CTC loss on 2,000 crops of the `all` mix
  (plain views, drawn apart from training) fell from **0.740 to 0.465**
  in 200 steps. The training loss, a mean over 20 steps: 1.971 at first,
  0.588 at the end.
- Real-val exact text 0.834 at step 50, 0.845, **0.888** (CER 0.031) at
  150, 0.882 at 200; synth-val-v2 0.695 to 0.741. The kept checkpoint,
  step 150 (pooled 0.751).
- **The export's parity 1.0** (374 of 374 real-val reads, both turns),
  2.53 ms a read in ONNX Runtime on 22 threads.
- 67 crops a second (79 training alone), waiting for the loader 15% of
  the time (38% in the first 20 steps); 4 evaluations 74 s; the run 503 s.
  The widest batch 1,368 px. Drawn as weighted: expdate-real 2,585
  (10.1%), expdate-synth 5,099 (19.9%), gen 17,784 (69.5%), store 132.
- **649 of 25,600 crops (2.5%) were too long for their own frames** and
  dropped from the loss, against the CRNN smoke's 0.24%: PP-OCRv6 has half
  its frames. On the laptop's gen sample, 57 of 1,701 (3.4%), all stacked
  or wrapped text (a 10-character date at an aspect of about 1.5, a price
  line over two rows: 28 dates, 13 codes, 16 class-less); none would be
  dropped over every padded frame, the CRNN drops 3; real-val has none.
- **The route** (`ppocr_route.py decide`, `m3.ppocr_route`): PyTorch, the
  check and the smoke at one commit; also copied into the laptop's
  decisions file. Their records were fetched to the laptop's
  `results/runs/`.

Tests: the laptop's reader tests, 126 passed (2 min 12 s). The whole suite
on the login node at `ad2da0b`, niced: 1,155 passed, 17 skipped, **1
failed** in 6 min 21 s: our export and PyTorch 1.05e-4 apart on a 1,680 px
input, over the test's 1e-4 (under it on the laptop; the same test's read
parity held). The tolerance is now 1e-3, as the official file's test; at
`c482135` that file's 20 tests pass on the login node. The suite was
started over ssh under `nohup`, its output redirected and in the
background, yet the ssh call returned only when the suite ended
(CLAUDE.md).

**Not checked:** bf16 for PP-OCRv6 (the GPU runs will be the first);
the fine-tune past 200 steps, and its speed and memory on the H100; the
Paddle route (`~/venvs/paddle-gpu` not built: not needed); PP-OCRv6 on
store crops through this path (S10); real-val's exact text off the shelf
in the loop's own evaluation (its first is at step 50); whether the
stacked crops should be trained over every padded frame (Later); the
milliseconds a crop on the laptop (S10); the whole suite at `c482135`
(its one change is that tolerance); why PaddleOCR's recogniser alone took
15 ms a crop in the diagnosis against S2's 87 to 102 ms (CLAUDE.md).

### S7. The VLM: data, training loop, GGUF path · laptop, then CPU checks

- `reader/vlm.py`, `scripts/make_vlm_set.py` (a CPU job:
  `m3_cpu.sbatch vlm-set`), `scripts/train_vlm.py`,
  `scripts/vlm_gguf.sh`.
- **The GGUF path on the untrained model** (`m3_cpu.sbatch vlm-gguf`): our
  conversion against the official GGUF and the HF model, on 50 real-val
  photos: answers and seconds a photo on 24 CPUs. On the laptop, one
  real-val photo through llama.cpp (Metal): seconds and memory.
- **Untrained, on validation** (CPU job): real-val and store-val photos;
  the untrained rows.
- **Tests:** targets from labels, rules and sidecars; panel cuts keep the
  background's date boxes out; JSON answers parsed leniently, a bad date
  is none; the loss mask covers only the answer.

**Commits:** `feat: the vlm set, answers as json`,
`feat: vlm lora training loop`, `feat: vlm scored as gguf through llama.cpp`,
`docs: m3 plan, S7's gguf check`

**Done 2026-11-30** (the work 2026-11-23; the untrained validation, job
`74165`, ran that night and was read, and the slice finished, on the next
campus day). The set is made and checked (job `74160`); the training
loop's CPU smoke passed and its adapter reached llama.cpp with the same
answers (job `74164`); our conversion is byte-identical to the official
GGUF, reads exactly as it on 50 real-val photos, and in bf16 exactly as the
HF model (job `74163`); the untrained rows are below (job `74165`); the
laptop read photos on Metal.

Departures: `scripts/score_vlm.py` (files compared tensor by tensor,
readers photo by photo, every validation photo, the laptop's one photo),
which the layout doesn't name; three CPU tasks, `vlm-set`, `vlm-gguf` and
`vlm-smoke`, plus `vlm-val` for the untrained rows; a CPU smoke of the
training loop, which the slice didn't ask for, so that a trained adapter,
not only the untrained model, is shown to reach llama.cpp; and four `fix:`
commits, each for something a job found (below), and a fifth on
2026-11-30 (`26dd923`, the set's kinds read in parallel). The record came
in four `docs:` commits as the jobs ended (`8e5181f`, `43eee59`,
`7fa90ed`, `6cb9eb0`) and a fifth that checked it against the jobs' own
files and corrected it; CLAUDE.md's facts came in two (`4fc7356`,
`8d65d94`). `negative-mfg` holds 573
examples, not the table's 1,000, and `expdate-real` 1,792, not 1,874.

Before the code:

- **The state:** the laptop clean at `4adc089`, pushed; the cluster's
  checkout the same, clean. `squeue --me`: only M3's `73946` and `73947`,
  held; nothing running; 3 submit slots free; `short` had 2 idle nodes.
- **The converter's Python needs** (S1 left them unchecked). At `b12017`
  `convert_hf_to_gguf.py` is a 325-line front to a `conversion/` package
  (Qwen3-VL in `conversion/qwen3vl.py`); its requirements file asks for
  torch 2.11.0, **transformers 4.57.6**, numpy ~2.2.6, sentencepiece and
  protobuf < 5. The main venv has transformers 5.22.2, numpy 2.4.6 and
  protobuf 7.36.2, yet the converter runs there: a vocabulary-only
  conversion on the login node failed only on `import sentencepiece`
  (on a Qwen model `conversion/qwen.py` tries a SentencePiece vocabulary
  first and falls back to BPE only on `FileNotFoundError`, not on a
  missing module; that try took 10 s). **sentencepiece 0.2.3 went into the
  main venv** by the constraints method: 1 package added, nothing moved,
  `pip check` clean (records in `~/bestbefore-data/env/m3-s7/`); the `vlm`
  extra pins it. The vocabulary-only conversion then passed, and its
  tokenizer metadata equals the official GGUF's: tokens, merges, token
  types, pre-tokenizer, chat template, special ids. **No separate venv was needed.** The converter
  takes its `gguf` package from the tree's `gguf-py`.
- **The laptop's venv** got peft 0.21.2 and accelerate 1.15.0 (the
  cluster's), the same way: 2 added, nothing moved. Qwen's processor and
  tokenizer files (9 files, 11 MB, no weights) were copied from the
  cluster; their SHA-256s match `docs/datasets.md`.
- **llama.cpp on the laptop:** the project's own release for the same tag,
  `llama-b12017-bin-macos-arm64.tar.gz` (16.5 MB, its SHA-256 checked
  against GitHub's), in `~/opt/llama.cpp-b12017/` at the owner's word;
  `llama-server --version` names commit `5047748`, the cluster's build.

What the set needed (`reader/vlm.py`):

- **Images at the model's size.** Every image is stored at Qwen's
  `smart_resize` size (sides multiples of 32, at most 1,920,000 pixels;
  `vlm.model_size`, tested against transformers' own function on 307
  sizes). Told not to resize, the processor reads it exactly as it would
  after its own resize (a test), and llama.cpp's own resize (bicubic,
  Python's rounding, `--image-min-tokens 64 --image-max-tokens 1875`)
  leaves it alone. Scoring hands llama.cpp a PNG, so both readers decode the
  same pixels.
- **ExpDate's marks sit on every side of their dates.** In real-train
  without real-val, beside a date: `due` to its right 263 times (Korean
  "까지" after the date), left 188, above 133, below 30; `prod` right 47,
  left 24, above 6. In synth `due` left 5,390, right 642, below 400; `prod`
  left 2,663 and above 940, its left gaps up to 10 date-heights at the
  90th percentile (label columns). So the keyword rule takes each date's
  nearest mark on its line, left or right within **12 date-heights**, or
  above or below within 2 (`vlm.LINE_GAP`, `ABOVE_GAP`; S8's `beside()`
  for the store is separate). At 4 heights 27 real-train photos fell back
  to "the latest date", at 12, 14.
- **A date of two bare numbers is dropped** (`vlm.TWO_NUMBERS`): the frozen
  parser reads `01.31` as January 2031 and `02.18` as February 2018 (month
  and two-digit year, its rule for a whole crop), where ExpDate's are month
  and day with no year. 26 real-train dates (24 photos), 5 real-val (1
  that parses) and about 1,585 synth.
- **A photo is also dropped** when a date doesn't parse, when two dates
  take one role, or when the mfg comes after the expiry (3 real-train
  photos, 111 synth).
- **The store's answers match the frozen labels on all 114 exported
  photos** (a test, laptop only: it needs the names): training 64 printed
  expiries, 8 derived (mfg plus the boxed shelf life), 8 none, exactly the
  `other-face` photos; validation 29, 1 and 4. No exported photo is flagged
  unreadable.
- **The laptop's trial** (`--trial`, 12 of each kind): planned, cut and
  checked in 2 s. A sheet of its generated panels, regions and synth
  photos was looked at: each panel holds its block with the background's
  dates cut away; `negative-mfg` regions show the production date alone
  (one keeps a bare "BEFORE" at its edge, its date cut off); empty regions
  hold no date. One generated panel is very dark: S5's visibility cut-off
  isn't applied to panels (it drops 0.17% of gen crops).

**The set** (job `74160`, `short`, `cn1`, 24 CPUs; 1 min 14 s: planned in
6.5 s, cut and written in 52 s, read back in 7.1 s; 2.95 GiB; 0 entries
open to others):

| Kind | Examples | Listed in an epoch | Visual tokens (median) | Expiry null | Mfg given |
|---|---:|---:|---:|---:|---:|
| store (80 photos × 4 turns) | 320 | 960 | 1,850 | 32 | 296 |
| expdate-real (896 photos, upright and turned) | 1,792 | 1,792 | 910 | 16 | 116 |
| expdate-synth | 5,000 | 5,000 | 374 | 86 | 503 |
| gen (panels) | 15,000 | 15,000 | 140 | 727 | 11,240 |
| negative-empty | 1,000 | 1,000 | 96 | 1,000 | 0 |
| negative-mfg | 573 | 573 | 77 | 573 | 573 |
| **all** | **23,685** | **24,325** | | | |

- ExpDate real kept 896 of 937 photos (478 by a `due` mark, 396 the only
  date, 14 the latest, 8 an mfg date only; dropped 24 for two bare
  numbers, 12 two dates in one role, 3 mfg after expiry, 2 unparsed);
  synth 7,050 of 11,844 were eligible, 5,000 drawn.
- **`negative-mfg` fell short: 573 of 1,000.** Only that many training
  photos have a date beside a `prod` mark that a region can hold alone
  (206 more were tried and failed). Recorded, not made up from elsewhere.
- gen: 112 drawn photos had no block; every block took a panel. 6,621
  expiries print no day; 721 relative blocks' expiries are worked out.
- About 8.6 million visual tokens in the set, 9.7 million in an epoch with
  the store's repeats, about 2.6 million text tokens on top: well under
  the plan's 25,000 × 700.
- **A miscount, fixed (`fde983b`):** the manifest says 144 gen photos sit
  on a real-val background. ExpDate's real and synth photos share file
  names; counted by their list, none does (all 1,706 matches over gen-v2's
  200,000 are synthetic backgrounds), as M2's guard ensures. The set is
  unchanged and was not made again.

The loop (`scripts/train_vlm.py`), as decision 18 sets it: LoRA (r 16,
alpha 32, dropout 0.05) on the 196 projections of the language model's 28
layers, 17,432,576 weights; everything else frozen (a test refuses any
other trainable weight); the loss on the answer's tokens and `<|im_end|>`
only. Choices the plan left open, written into the loop: weight decay 0,
gradient clipping at 1.0, the last adapter kept (one epoch, no checkpoint
chosen).

**The smoke** (job `74164`, `cn1`, 24 CPUs, float32, 22 threads, 2 loader
workers, at `3bee8d2`; 4 min 48 s in all):

- **The loop learns:** 6 steps of 2 examples, the lr 1e-4 for two steps
  (one of warmup), then down the cosine to 1e-5; the training loss a step
  1.206, 0.595, 0.490, 0.428, 0.296, 0.041 (the job's log prints their
  running mean); the loss on 8 examples held apart **0.665 before, 0.152
  after**. 64 tokens a second (0.13 examples a second), the loader waiting
  under 1% of the time. Its 2 photos of each validation set, answered by
  the HF model in the loop: all 4 plain JSON, no code fence (the untrained
  model fences every answer), one store answer still in the printed form
  (`03-03-2027`); 5.5 s a real-val photo, 8.6 s a store-val one.
- **A trained adapter takes the same path:** merged in float32 and saved
  in bf16 in 6 s, converted (Q8_0 in 21 s, the projector in 5 s; the
  untrained model's Q8_0 took 174 s, its bf16 16 s).
  Against the untrained conversion, **exactly the 196 tensors LoRA trains
  differ** (attention q, k, v, output and the MLP's gate, up and down, in
  each of 28 layers; by at most 0.0062), the other 114 are byte-identical,
  and so are all 316 of the projector's (the vision tower frozen). The
  merged GGUF lacks the 4 keys the untrained conversion took from the
  base's README (`general.basename`, `finetune`, `license`, `tags`).
- **The merged HF model and its GGUF wrote the same text on 4 of 4
  real-val photos**, the expiry's confidence within 0.039; 4.6 s a photo
  for the HF model in float32, 6.7 s for llama.cpp (3.4 to 13.9 s).

**The GGUF path on the untrained model:**

- **Our files are the official files' weights, byte for byte** (job
  `74161`'s first step, `score_vlm.py tensors`): all 310 of the language
  model's tensors and all 316 of the projector's are byte-identical, at
  the same types and shapes. The metadata differs only in names
  (`Qwen3-VL` against `qwen3vl`), and ours carries 7 keys the older
  converter didn't write: 4 sampling defaults (temperature 0.7, top-k 20,
  top-p 0.8, repeat penalty 1.0; every request overrides them) and
  `add_eos_token` false, `clean_spaces` false, `normalizer.nfc` true (the
  prompt is ASCII). Ours is 288 bytes larger, its projector 160. So ours
  and the official GGUF must answer alike; the photos check the rest.
- Converted on `cn1` (job `74161`, beside the set's job): Q8_0 in 174 s,
  bf16 in 16 s, the projector in 5 s, into
  `$CHECKPOINT_DIR/m3/vlm-gguf/untrained/` (its `made.txt` names the
  source and llama.cpp's commit). Their SHA-256s, the files S11 and S13
  read the untrained model from (the laptop's copies match):

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `model-q8_0.gguf` | 1,834,427,712 | `860335f4b3539348e277d39f8edef2fcfb6fdba3cc3802e78daff921e30acb92` |
  | `mmproj-f16.gguf` | 819,395,008 | `345222c3395f1df3ca66f55c8ecf193a9cc8d54a4a351cbdb65dbf30946b80dd` |
  | `model-bf16.gguf` (diagnosis only) | 3,447,350,592 | `9b5388788bbd3c4815c8f89f0f025a925aa307a83d0a1920c81af5ed96c65984` |
- **The 50 real-val photos** (a sample fixed by seed 0), each read by the
  HF model in float32, the official GGUF, ours and ours in bf16 (job
  `74163`, `3bee8d2`, 22:04 to 22:28 on `cn1` beside the smoke; job `74161`
  had lost its answers at its first GGUF reader, the media marker below):

  | Pair | Same text | Same answer | Same expiry | Expiry confidence moves at most |
  |---|---:|---:|---:|---:|
  | official vs ours (Q8_0) | **50** | 50 | 50 | 0.0 |
  | HF vs ours in bf16 | **50** | 50 | 50 | 0.023 |
  | HF vs ours (Q8_0), and HF vs official | 46 | 48 | 49 | 0.142 |

  **The path is proved, and the one gap is explained:** ours reads exactly
  as the official file; in bf16 the GGUF path (conversion, the pixels, the
  prompt, the marker) reproduces the HF model on every photo, so the 4
  photos where Q8_0 writes other text are Q8_0's rounding. Of them, one
  changes only line breaks; one writes a time (`13:05`) as the mfg; one
  writes `22-01-18` where HF wrote `2022-01-18`, so the expiry the parser
  can read becomes none; one writes `24/12/21` for `24-12-21` (none either
  way). Scored (49 photos with an answer): expiry right / wrong / none, HF
  37 / 2 / 10, Q8_0 36 / 2 / 11; mfg claimed where none is beside a prod
  mark on 34 (HF) and 32 (Q8_0) photos: the untrained model fences every
  answer in a code block and mostly copies the expiry into `mfg`.
  Seconds a photo on 24 CPUs, the node shared: HF in float32 5.3 (mean),
  Q8_0 7.0 (official and ours alike), bf16 6.7; each server ready in 1 to
  7 s.

**On the laptop** (`score_vlm.py one`, run `20261123-220300`): real-val's
`img_00938.jpg` through our Q8_0 pair on Metal (all layers, 4 threads):
the server ready in 7.8 s; the photo, 1,458 prompt tokens with its image,
read in **20.5 s cold and 9.8 s warm** (8.4 s on the prompt and image, 23
tokens in 0.6 s); the server's resident memory at most **2.37 GiB** by
`ps` (Metal's own buffers aren't broken out in its log). It answered
2022-02-04, right, inside a code fence.

Again on 2026-11-30 with the largest real-val photo, `img_00500.jpg` (1,932
prompt tokens: the cap's 1,850 visual tokens, as v2's photos at 1,600 px
will have), read twice (run `20261130-184502`): **26.0 and 30.8 s** (22.8
and 25.8 s on the prompt and image, 36 tokens in about 1.1 s). The
server's physical footprint (`footprint`, which counts its Metal
allocations but not the mapped model files) peaked at **1.80 GiB**, its
resident size at 1.57. Both reads answered `22-01-17`, as the cluster's
Q8_0 did (none: not a date). **These seconds aren't clean:** other
programs held 9.8 of the laptop's 12 GB of swap at the time. Taken as they
are, v2's 99 photos would take about 45 minutes a VLM on Metal, against the
plan's 15 minutes for S13's whole v2 pass (decision 20): S13 should time
one v2-sized photo on an idle laptop first and budget from that.

**Untrained, on validation: the untrained rows** (job `74165`,
`--dependency=afterok:74163`, `short`, `cn1`, 24 CPUs, at `3bee8d2`; 22:27
to 22:54, 26 min 49 s; read on 2026-11-30): our Q8_0 on every real-val and
store-val photo, greedy, each field scored against its answer
(`vlm.score_answer`: right needs the day only where the truth prints one);
store answers in an owner-only folder under `$CHECKPOINT_DIR/m3/vlm/`,
counts in `results/runs/20261123-222732-m3-vlm-val-untrained`.

| Set | Photos (with an answer) | Expiry right / wrong / none | No expiry in view: null / claimed | Mfg right / wrong / none; none in view: null / claimed | Seconds a photo (mean, max) |
|---|---:|---:|---:|---:|---:|
| real-val | 165 (158) | **124 / 9 / 24** | 0 / 1 | 9 / 1 / 4; 41 / 103 | 7.0, 14.5 |
| store-val | 34 (34) | **10 / 9 / 11** | 3 / 1 | 16 / 5 / 10; 0 / 3 | 12.2, 14.7 |
| of which v1-val | 29 | 10 / 7 / 8 | 3 / 1 | | |
| of which v3-val | 5 | 0 / 2 / 3 | | | |

store-val's expiry by tag (right / wrong / none): clean 3 / 3 / 7 (13),
small print 3 / 3 / 1 (7), sideways 2 / 3 / 2 (7), dot-matrix 2 / 0 / 1 (3);
`other-face` 4: 3 null, 1 claimed. On v1-val's 25 the bar is A 21 / 2 / 2
and B 20 / 2 / 3 (M0): **the untrained VLM is far below both, with 7
wrong reads against their 2.** What it does wrong, photo by photo:

- **It names the manufacture date as the expiry:** 8 of store-val's 9 wrong
  reads (the 9 from 6 pack designs, one of them 4 times; the 9th
  `2024-04-01` for `2027-10`), and 2 more answers that would be wrong had
  they been written as dates. The derived photo got its mfg date as the expiry: no
  shelf life worked out. "What we expect" foresaw this ("calls an mfg the
  expiry").
- **It copies the print instead of writing YYYY-MM-DD:** 10 of store-val's
  11 nones and 23 of real-val's 24 hold a date as printed (`03-03-2027`,
  `04/02/2029`, `10/2027`, `21.06.25`, `23 JUL 21`), which the parser
  rightly counts as no date (decision 18's rule; the prompt asks for
  YYYY-MM-DD). Read against the truth by eye, 8 of store-val's 10 and 21 of
  real-val's 23 are the expiry's digits, the rest the mfg's. Every one of the
  199 answers came inside a code fence; the smoke's 6 steps had already
  taught plain JSON.
- **It gives an mfg date where none is in view:** on 103 of real-val's
  144 photos with no mfg beside a prod mark (on 89 of them the expiry
  copied), and **invents a date on `other-face` photos**:
  `2024-04-01` as the mfg on 3 of the 4 (on one of them an expiry,
  2025-04-01, too).
- **Its real-val wrong reads:** of the 9, 5 have the right month and a
  wrong day, 1 a wrong year (2024 for 2021: the kind that marks a batch
  expired), 3 another date.
- **Its confidence separates:** over both sets, the expiry's least-sure
  digit (decision 15) has a median of 1.00 on the 134 right reads with a
  confidence and 0.76 on the 18 wrong ones (as low as 0.18), so R4 has
  something to work with.
- llama-server's resident memory reached 13.4 GiB on real-val and 10.4 on
  store-val by `ps` (10.6 to 12.2 in the comparison): the 32 GB asked is
  enough. Prompts held 370 to 1,932 tokens (store-val's 1,482 at least),
  the cap's 1,850 visual tokens included.

Found on the way, each fixed in its own commit:

- **llama-server draws a random media marker each start** (b12017), so a
  prompt can't smuggle one in, and publishes it at `/props`
  (`media_marker`), or takes one pinned by `LLAMA_MEDIA_MARKER`. A prompt
  holding the documented `<__media__>` got HTTP 400 ("number of media
  markers in text (0) does not match number of bitmaps (1)"): job `74161`
  failed there after its HF pass, and so did the laptop's first try. The
  client reads the marker from `/props` (`3bee8d2`).
- **LMDB refuses a forked loader worker** when the main process already
  has the folder open (the probe's): the worker inherits the parent's
  record of it, "already open in this process" (job `74162`, before its
  first step). The probe closes it (`65203c0`).
- **`shutil.copy` carries the source's mode:** `merge` copied the base's
  `chat_template.json` and `generation_config.json` at 664 into the
  smoke's owner-only folder (inside 700 folders, so never reachable; set to
  600 at once). `copyfile` now (`8bb328b`).
- **One process reading the set's record heads reads the whole file**
  (2026-11-30): `vlm.kinds()`, which the loop calls first to list the
  store's records for their repeats, touches one 4 KiB page a record, yet
  on the login node it read 2.46 GB of the 3.16 GB `data.mdb` after 18
  minutes, at about 2 MB/s (`/proc/<pid>/io`), and took about 24 minutes in
  all: Lustre fetches far more than a page for each fault, even with
  LMDB's readahead off. The GPU run would have paid that before its first
  step. `vlm.kinds()` now reads ranges in a worker pool, as
  `make_vlm_set.py --check` does, and opens nothing in the main process
  (`26dd923`); on a node it also leaves the set in the file cache for
  training. Timed in a one-off job (`74532`, `cn3`, 8 CPUs, at `26dd923`;
  a 24-CPU one, `74531`, couldn't start: `cn1` to `cn3` had 3 to 8 idle
  CPUs that day and `cn4` was `inval`): **23.8 s with 8 workers**, 0.5 s
  again once cached, the kinds counted exactly as the manifest
  (320, 1,792, 5,000, 15,000, 1,000, 573). The Lustre servers may still
  have held the file from the login node's read 20 minutes before.
- On the laptop a backward pass of the tiny test model spends 3.6 of 3.7 s
  in one matrix multiply (arm64; its 151,936-word head), so its test runs 4
  steps, not 8.

Tests: `tests/test_vlm.py`, 55 (the set's answers, panels and regions;
lenient answers; the loss mask, batching and LoRA's reach on a tiny random
Qwen3-VL; the reply from llama-server; the probe's LMDB; the parallel
kinds). The whole suite on the login node at `e937f32`, niced: **1,209
passed, 18 skipped** in 6 min 16 s (the store-label test skips there: it
needs the photos' names); again on 2026-11-30 at `e7d7ba2` (S7's fixes and
M2c's commits since): **1,239 passed, 24 skipped** in 9 min 5 s, beside the
slow read above. The fifth fix's tests pass on the laptop and the login
node.

Records: every run record above (counts and real-val keys only, no store
photo) was fetched from the cluster into the laptop's `results/runs/`
(`20261123-*-m3-vlm-*`), beside the laptop's own trials and Metal runs;
per-photo store answers stay in owner-only folders under
`$CHECKPOINT_DIR/m3/vlm/` on the cluster; the environment's records
(freezes, constraints, test logs, the kinds timing) in
`~/bestbefore-data/env/m3-s7/`.

**The set's store examples by eye** (2026-11-30): a sheet of 4 numbered
store photos in their 4 turns, drawn from the cluster's set into owner-only
folders on both machines (`data/store/vlm-sheets/` on the laptop). Each
turn is a quarter of the last at a model size (1184×1600, 1600×896 and
their turns), and every answer is the pack's own print: a DD-MM-YYYY pair,
an MM/YYYY–MM/YYYY range, a dot-matrix pair and a small-print month-and-year
pair.

**Not checked:** the loop on the GPU (bf16, micro-batches of 4, its memory
and speed, the 20% validations in full): S9's chain runs it first; the
keyword rule against ExpDate's own marks (S13, on test); S5's visibility
cut-off for generated panels (Later); Metal's seconds on an idle laptop
(S13 times one v2-sized photo first); whether `--image-min-tokens 1024`,
which llama.cpp suggests for Qwen-VL's grounding, changes any answer (both
readers here see the same pixels at 64 minimum); the whole suite at
`26dd923` (`tests/test_vlm.py` there on the login node: 54 passed, 1
skipped).

### S7b. The VLM's crop arm and the photo arm's grammar · laptop, then CPU jobs · *submits CPU jobs*

Added 2026-11-30 with the owner, after S7 (decisions 23 to 26). It comes
before S8 because it ends in cluster jobs, and S9's chain needs its code.

**Goal:** the VLM's crop arm ready for S9's chain, and the untrained rows
of both arms recorded before any fine-tuned run: the crop arm on S2's
hand-drawn crops and on every crop suite, the photo arm held to its
grammar.

- **Code** (`reader/vlm.py`, `scripts/train_vlm.py`, `scripts/score_vlm.py`):
  - the crop arm's fixed prompt (`vlm.CROP_PROMPT`) and a crop's inputs:
    its view at its model size, the prompt, its text and `<|im_end|>` the
    only labelled tokens;
  - `train_vlm.py train --task crops`: the CTC stream's draw and cut
    (`data.Mix` over `all`, `data.augmented_view` at R1's padding), seeded
    per run and loader worker; `m3.BUDGET["vlm-crop"]` crops in
    micro-batches of 16; checkpoints by decision 17 every 20%
    (`m3.VLM_EVALS`) on real-val's and synth-val-v2's crops pooled, read
    both ways in batches; the best kept; `--smoke` as the photo arm's
    (float32 on a CPU, a probe held apart, merge, convert);
  - a crop read both ways (decision 14), chosen as
    `crop_scores.choose_turn` chooses, its confidence the least sure token
    (decision 15);
  - `score_vlm.py crops --suite <name>`: a suite through llama-server, with
    the CTC readers' tallies (exact text, CER, right / wrong / none; by
    stratum, tag, wide or tall; every read's confidence; seconds a read);
    store crops' reads owner-only;
  - the photo arm's grammar (`vlm.ANSWER_GRAMMAR`, as under
    [Qwen3-VL-2B](#qwen3-vl-2b)), passed with each request
    (`LlamaServer.ask(..., grammar=)`); `score_vlm.py val --grammar`.
- **CPU jobs** (`m3_cpu.sbatch`, on S7's untrained GGUF and its projector):
  - **`vlm-crop-smoke` first.** 100 reads of real-val's crops on 24 CPUs and
    on 8, one server against several side by side, threads split: seconds
    a read, which size every crop job here and in S11. Then the crop loop's
    CPU smoke (6 steps, the probe's loss before and after, merge, convert):
    its projector byte-identical to S7's, its merged model against its
    GGUF on 20 real-val crops.
  - **`vlm-s2`: S2's hand-drawn crops** (its own files, as S6's check read
    them: real-val's 187 and the store's 198), the untrained crop arm at
    pad 0, as cut and turned, scored by `crop_scores` into a new section of
    `experiments/m3-crop-reading/README.md`, beside RapidOCR's and
    PP-OCRv6's rows. R1 doesn't move: it counts `m3.CROP_READERS` only.
  - **`vlm-crops <suite ...>`: every crop suite** (real-val, real-val-rot,
    real-val-rot180, synth-val, synth-val-v2, store-val, store-train): the
    untrained crop arm's rows, split by suite so each job stays under
    `short`'s 6 h.
  - **`vlm-val grammar`: the photo arm, constrained**, on every real-val
    and store-val photo; the free rows are S7's.
- **Tests:** a crop's target is its text and its loss mask covers the text
  only; the crop stream draws the records `data.Mix` draws for the same
  seed; two reads choose as `choose_turn` does; the grammar takes the
  training target's own form and `null`, and nothing else (a fenced
  answer, a date as printed, a range); a constrained answer always parses.

**Check:** the untrained crop arm's rows on S2's crops and on every suite;
the photo arm's constrained rows beside S7's free ones, each answer the
grammar changed looked at (a none made right, a none made wrong); the crop
smoke's probe loss falls and its merged GGUF reads real-val's crops as its
HF model does, Q8_0's rounding aside (as S7 found for photos); 0 entries
open to others.

**Commits:** `docs: m3 plan, the vlm's crop arm and the photo arm's
grammar` (this plan, first), `feat: the vlm's crop arm: examples, loop and
scoring`, `feat: the photo arm's answers held to a grammar`, `docs: m3
plan, S7b's untrained rows`

**Done 2026-12-01** (one campus night, 2026-11-30 into 12-01). The crop
arm's code and the grammar are in (`d89d97e`, `c1e07a2`, `b0fbc37`); the
crop smoke passed (job `74537`). Untrained, the crop arm reads S2's store
crops best of the three readers (189 / 4 / 5, PP-OCRv6 small 181 / 4 /
13), real-val's less well (165 / 9 / 9 against 172 / 5 / 6), and fails at
length on synthetic dot-matrix and nozzle rows. Held to the grammar, the
photo arm names an expiry on every photo that has one, right or wrong:
real-val 124 / 9 / 24 → 140 / 17 / 0, store-val 10 / 9 / 11 → 13 / 17 / 0. Every part of the
check passed as written.

Departures:

- **A fifth commit, `fix:`** (`d89d97e`, before the two features):
  llama-server b12017 writes the turn's end, `<|im_end|>`, as an empty
  token with its id (151645), so S7's filter by the token's text never
  removed it from a reply's tokens. Harmless for S7's photo arm (its
  confidence reads the expiry value's tokens only; no S7 number changes),
  but a crop read's least sure token would have counted the end of its
  turn. Filtered by id now (`vlm.END_IDS`, Qwen's `<|endoftext|>` and
  `<|im_end|>`), as the HF reader already left it out.
- **`m3.py` gains `BUDGET["vlm-crop"]`, `VLM_EVALS` and `VLM_ARMS` now**, as
  the decision rules list them; S9 named them, but S7b's loop reads the first
  two. R3's eligibility (decision 26) stays S9's.
- **`data.Stream._sample` is public, `sample`**: the crop arm trains on that
  very draw and cut, one crop at a time (`train_vlm.Crops`); the CTC stream
  is unchanged.
- **The suites' tallies are `crop_scores.suite_row`, `suite_tally` and
  `merge_tallies`** (the plan named `crop_scores` without the functions), so
  S10's `score_reader.py` scores the CTC readers with the same counts.
  `crop_scores.score_rows` takes the readers, modes and pads it scores (S2's
  by default), so S2's own tables don't move.
- **`score_vlm.py` gains six commands:** `crop-speed`, `crops` (a suite, or
  the K-th of N runs of one), `s2`, `crops-compare`, `crops-report` (parts
  merged) and `grammar-diff`; `m3_cpu.sbatch` the tasks `vlm-crop-smoke`,
  `vlm-s2 SERVERS`, `vlm-crops SERVERS SUITE[:K/N] ...` and `vlm-val grammar`.
- **The timing ran on 8 CPUs only.** `short` had 3, 4 and 8 idle CPUs on
  `cn1` to `cn3` (`cn4` `inval`), as on 2026-11-30, so a 24-CPU job would
  have waited; every S7b job asked for 8 CPUs, the grammar pass 4.
- **`experiments/m3-crop-reading/summarise.py` gains section 6** (the VLM on
  S2's crops, beside the two recognisers), and its README the section;
  committed apart from the plan's record (`docs:`), a commit the slice
  didn't list.

Before the code:

- **The state:** the laptop at `56e3137` (the plan), pushed, the owner's
  M2c work uncommitted and left alone; the cluster's checkout clean at
  `ddf3f05` (S7's last commit). `squeue --me`: only `73946` and `73947`,
  held; `short`: `cn1` 3 idle CPUs, `cn2` 4, `cn3` 8, `cn4` `inval`. Pulled
  `b0fbc37` with none of our jobs running; no pull after.
- **The laptop's path check** (seconds, Metal, then deleted): 6 reads of 3
  real-val crops through llama-server and 3 crops scored, all 3 exact. Two
  servers side by side on Metal ran out of the GPU's memory
  (`kIOGPUCommandBufferCallbackErrorOutOfMemory`, HTTP 500): the laptop
  reads with one server.
- **llama.cpp takes the grammar:** a real-val crop with the photo prompt,
  free, came fenced in its printed form (`21-05-26`, none), and held to the
  grammar as `{"expiry": "2021-05-26", "mfg": "2021-05-26"}`.

What the code does (`reader/vlm.py`, `scripts/train_vlm.py`,
`scripts/score_vlm.py`):

- **A crop's inputs:** its view (`data.plain_view`, or `augmented_view` in
  training) at its model size (`vlm.crop_image`: a box at most 64 px across
  is enlarged to the processor's floor, 64 to 120 visual tokens; real-val's
  crops made 92 to 116 prompt tokens with the prompt), `CROP_PROMPT`, its
  text as printed and `<|im_end|>` the only labelled tokens.
- **The loop** (`train_vlm.py train --task crops`): the photo arm's loop and
  recipe (a `Task` holds what differs); `Crops` draws with
  `data.Stream.sample`, seeded by (seed, worker) as the CTC stream, so for
  one seed it draws that stream's records in its order (a test) and cuts the
  same views; `m3.BUDGET["vlm-crop"]` = 100,000 crops, micro-batches of 16,
  no accumulation: 6,250 steps. Every 20% the adapter is saved and
  real-val's and synth-val-v2's crops (187 and 2,400) are read both ways by
  `vlm.transcribe_with` (greedy, left-padded batches of 32, sorted by size;
  a test shows a batch reads each crop as it reads alone), the read decision
  14 keeps by `crop_scores.choose_turn`; the best pooled exact text is copied
  to `adapter` (decision 17).
- **A read through llama.cpp** (`LlamaServer.transcribe`): the crop as PNG,
  free, at most `CROP_MAX_NEW_TOKENS` = 48 tokens, its confidence its least
  sure token (0 for an empty read); servers for crops take 1,024 of context.
  `Servers` runs several side by side, the job's CPUs split between them.
- **The grammar** (`vlm.ANSWER_GRAMMAR`, the plan's GBNF), sent with each
  request by `LlamaServer.ask(..., grammar=)`. The tests read the grammar's
  own text with a small GBNF reader into a matcher and a generator: it takes
  every `Answer.json()` (300 random answers and the edges) and rejects 16
  forms (a fence, a date as printed, a range, single quotes, another order or
  spacing, a field left out, 1999, month 13 or 00, day 32, a one-digit month,
  `""`, `"none"`); 3,000 strings it generates all parse, each date written
  back exactly, a day its month lacks (`2027-02-30`) parsing to none.

**The crop smoke** (job `74537`, `short`, `cn3`, 8 CPUs, 48 GB, at
`b0fbc37`; 00:03 to 00:25, 21 min 35 s; 0 entries open to others):

- **Seconds a read** (`crop-speed`, real-val's first 50 crops both ways,
  untrained Q8_0, run `20261201-000345`):

  | Layout | Seconds a read (wall / 100) | One read's own seconds (mean) | Prompt / writing (ms, mean) | Resident memory a server |
  |---|---:|---:|---:|---:|
  | 1 server × 8 threads | **1.33** | 1.32 | 1,026 / 284 | 4.1 GiB |
  | 2 × 4 | **1.23** | 2.45 | 1,968 / 472 | 3.5 GiB |
  | 4 × 2 | **1.21** | 4.80 | 3,913 / 876 | 3.1 GiB |

  The same text in all 100 reads under every layout. A read is 92 to 116
  prompt tokens (the image's and the prompt's) and 10 written (at most 14);
  the prompt takes three quarters of it. One server's time scales with its
  threads, so splitting the CPUs gains 8 to 9% only: the reads are bound by
  compute, not by waiting. Servers were ready in 2 to 5 s. So the suites'
  10,586 reads are about 3.6 h on 8 CPUs; they went into two jobs of 2
  servers × 4 threads (`74539`, `74540`), S2's 811 reads into a third.
- **The loop learns** (`train_vlm.py --task crops --smoke`, run
  `20261201-001118`, float32, 6 threads and 2 loader workers): model loaded
  in 53 s; 6 steps of 16 crops (drawn: expdate-real 8, expdate-synth 15, gen
  71, store 2), each step's loss 1.119, 0.798, 0.244, 0.360, 0.868, 0.796
  (one micro-batch of mixed crops a step: noisy); **the probe's 32 crops
  (plain views, seed + 1000) 0.645 before and 0.496 after**; 0.32 crops a
  second, 35 tokens a second, the loader waiting 0.3% of the time. Its
  checkpoint read (8 crops of each suite, both ways, batched): real-val 8 of
  8 exact, synth-val-v2 7 of 8 (CER 0.018), 1.0 s a read.
- **Its adapter takes the GGUF path:** merged in 7 s; Q8_0 in 60 s, bf16 in
  36 s, the projector in 18 s. Against S7's untrained conversion (run
  `20261201-002051`), **exactly the 196 tensors LoRA trains differ**, the
  other 114 are byte-identical, and **all 316 of the projector's are
  byte-identical** (decision 24's one projector holds); the metadata differs
  in the name and size label, and the 4 README keys S7's smoke found missing.
- **Its merged model and its GGUF read alike** (`crops-compare`, the first
  20 real-val crops both ways, run `20261201-002156`): HF (float32) against
  the bf16 GGUF **40 of 40 the same text** (the least sure token within
  0.007); against the Q8_0 39 of 40 (within 0.037), and Q8_0 against bf16
  39 of 40: the one read Q8_0 writes otherwise is its rounding, crop 18 read
  upside down, `1302·20·ET` (HF, bf16) against `1302-20-ET`. 1.4 s a read for
  HF, 1.5 s for each GGUF, on 8 threads.

**The photo arm held to the grammar** (job `74538`, `short`, `cn2`, 4 CPUs,
at `b0fbc37`; 00:03 to 02:13, 2 h 10 min; run `20261201-000326`, its
answers owner-only beside the checkpoints; `grammar-diff` against S7's free
run `20261123-222732`). The expiry, right / wrong / none:

| Set | Free (S7) | Constrained | The nones went | Other moves |
|---|---|---|---|---|
| real-val (158 scored) | 124 / 9 / 24 | **140 / 17 / 0** | 16 right, 8 wrong | none |
| store-val (34) | 10 / 9 / 11, 3 null, 1 claimed | **13 / 17 / 0**, 2 null, 2 claimed | 4 right, 7 wrong | 1 right made wrong, 1 null made a claim |

Store-val by tag, free then constrained: clean (13) 3 / 3 / 7 then 7 / 6 /
0, dot-matrix (3) 2 / 0 / 1 then 2 / 1 / 0, sideways (7) 2 / 3 / 2 then 1 /
6 / 0, small-print (7) 3 / 3 / 1 then 3 / 4 / 0; other-face (4) 1 claimed,
3 null then 2 and 2. As the expected table guessed, right went up and wrong
too; on store-val wrong went up more (8) than right (3). Every one of the
62 answers the grammar changed (48 on real-val, 14 on store-val) was looked
at:

- **The nones made right** were dates as printed (`21.10.18`, `09-10-2021`,
  `23 JUL 21`, `12/2020`, `02-2023`, ...) that the model wrote in ISO form
  once held to it: 15 of real-val's 16 and all 4 of store-val's. Real-val's
  last had the expiry `null` and the date as the mfg, free.
- **The nones made wrong** are the date's order resolved wrongly, not
  misread print. On real-val: a two-digit year in the order the pack
  didn't print 5 times (`21.11.23`, year first, as 2023-11-21; `29.11.21`
  as 2021-11-29; `17.12.20` as 2020-12-17; `23-11-21`, year last, as
  2023-11-21; `24/12/21` as 2021-12-21), a day and month swapped once
  (`10/08/2021` as 2021-10-08), and twice the free answer had already
  swapped the expiry and the mfg and the grammar only made it parse. On
  store-val: twice a pack design's `03-03-2027` written with the mfg's
  year (2025-03-03), once `10/2027` as 2024-10-31 (the mfg's year again),
  twice the roles already swapped free, once a day and month swapped
  (`04/02/2029` as 2029-04-02, where two other photos of the same design
  came right), and once a dot-matrix expiry the model left `null` free,
  constrained the mfg copied into it.
- **The one right made wrong** (store-val, sideways): free `2031-04-30` and
  `2026-04-01`, both right; constrained `2026-04-20` and `2023-04-20`. The
  grammar starts the answer at `{"expiry": "` where the model starts with a
  fence, and greedy decoding takes another path from there: it can change
  an answer, not only its form.
- **The mfg is filled in:** held to `"mfg": V`, the untrained model writes
  a date where it wrote `null` or left the field out, mostly a copy of the
  expiry: real-val's mfg claims 103 → 139 (36 nulls made claims), nulls 41
  → 5. The scored field is the expiry; fine-tuning trains the `null`.
- **The confidence** (the least sure token, raw softmax): where the grammar
  forces a token the model didn't want, it is low whether the answer comes
  out right or wrong. Real-val's 16 nones made right had 0.002 to 0.84
  (one 0.9997), its 8 made wrong 0.0008 to 0.55; store-val's 4 made right
  0.0001 to 0.98. Over all expiry answers, right against wrong, the AUROC
  stays about where it was free: real-val 0.895 free, 0.888 constrained
  (10th percentile of the right 0.83 → 0.64, median of the wrong 0.84 →
  0.58); store-val 0.59 → 0.73 (19 and 30 answers). R4's threshold on the
  constrained row has more low-confidence rights to lose.
- **Its cost:** 34 s a real-val photo (median 29) and 62 s a store-val one
  on 4 threads, where S7's free run took 7.0 and 12.2 on 24: 4.9 and 5.1
  times slower on a sixth of the threads, so the grammar's own cost is
  within that (not measured apart). The server peaked at 14.0 GiB resident
  (S7: 13.4), `sacct` sampled 12.4 GiB for the job (32 GB asked).

**The crop arm on S2's crops** (job `74541`, `vlm-s2 2`, `short`, `cn2`,
02:15 to 02:50, 34 min 40 s; asked for 8 CPUs and shrunk while waiting to
the 4 the queue had free, `scontrol update` taking `NumCPUs`,
`MinCPUsNode` and `CPUsPerTask`; it then started at once; 811 reads, 2.5 s
a read on two servers of 2 threads; 0 entries open to others). Section 6 of
`experiments/m3-crop-reading/README.md`, which `summarise.py` checks
against the job's summary. Pad 0, turned, right / wrong / none:

| Pad 0, turned | real-val (187) | store (198) | v1's expiries (81) | store tall (41) |
|---|---:|---:|---:|---:|
| RapidOCR recogniser | 147 / 7 / 29 | 165 / 0 / 33 | 70 / 0 / 11 | 34 / 0 / 7 |
| PP-OCRv6 small recogniser | 172 / 5 / 6 | 181 / 4 / 13 | 78 / 0 / 3 | 37 / 2 / 2 |
| **Qwen3-VL-2B, crop arm, untrained** | **165 / 9 / 9** | **189 / 4 / 5** | **79 / 1 / 1** | **38 / 2 / 1** |

- On the store crops it reads the most, as many wrong as PP-OCRv6 (4,
  one of them the same crop); dot-matrix 36 / 2 / 2 against 31 / 2 / 7. On real-val fewer than
  PP-OCRv6 and more wrong (exact text 165 against 169).
- **It reads sideways text as cut:** 31 of 41 tall crops right without
  turning (both recognisers 0); the expected table's guess ("it may read
  some as cut") was right.
- Its wrong reads are plausible dates (a digit or month changed,
  `11/OCT/2021` as `11/04/2021`); on the store 2 `FEB` as `FE8`, the print
  PP-OCRv6 also misread.

**The crop arm on every suite** (`vlm-crops 2`: two servers of 4 threads
on 8 CPUs, 24 GB asked, at `b0fbc37`; job `74539`, real-val's three suites
and synth-val, `cn3`, 00:25 to 02:20; job `74540`, synth-val-v2 and the
store's two, `cn3`, 02:20 to 04:19;
`sacct` sampled 19.0 GiB for each; 0 entries open to others). 10,586 reads
in 3 h 51 min of reading, 1.18 to 1.34 s a read (the smoke said 3.6 h).
Both reads of every crop (decision 14), the one `choose_turn` keeps
scored, no threshold; merged by `crops-report`:

| Suite | Crops | Exact text | CER | Right / wrong / none (no date to score) | Kept read the right way up | Reads at the 48-token cap |
|---|---:|---:|---:|---|---:|---:|
| real-val | 187 | 164 | 0.039 | 166 / 11 / 6 (4) | 172 | 1 of 374 |
| real-val-rot | 187 | 162 | 0.041 | 166 / 11 / 6 (4) | 173 | 3 |
| real-val-rot180 | 187 | 166 | 0.034 | 168 / 7 / 8 (4) | 177 | 1 |
| synth-val | 2,100 | 1,574 | 0.249 | 1,591 / 177 / 332 | 1,811 | 108 of 4,200 |
| synth-val-v2 | 2,400 | 1,703 | 0.426 | 1,725 / 196 / 479 | 2,060 | 233 of 4,800 |
| store-val | 63 | 61 | 0.005 | 58 / 1 / 1 (3) | 60 | 0 |
| store-train | 169 | 150 | 0.032 | 131 / 3 / 4 (31) | 158 | 1 |

By stratum, exact text of 300 (right / wrong / none):

- **synth-val:** sideways 274 (277 / 11 / 12), month-word 268 (273 / 8 /
  19), curved 266 (263 / 20 / 17), clean 263 (269 / 13 / 18), small 226
  (226 / 29 / 45), mixed 180 (184 / 38 / 78), **dot-matrix 97** (99 / 58 /
  143); tall 339 of 398, wide 1,235 of 1,702.
- **synth-val-v2:** line-pair 275 (273 / 11 / 16), glued 272 (273 / 12 /
  15), window 269 (270 / 14 / 16), upside-down 268 (272 / 10 / 18),
  dense-panel 257 (259 / 19 / 22), embossed 197 (202 / 43 / 55), worn 155
  (168 / 46 / 86), **nozzle-rows 10** (8 / 41 / 251).
- **The store by tag** (store-val, then store-train; right / wrong /
  none): clean 26 / 0 / 0 and 46 / 0 / 2, dot-matrix 5 / 1 / 0 and 30 / 2 /
  2 (exact 30 of 40), sideways 12 / 0 / 1 and 31 / 1 / 0, small-print 14 /
  0 / 0 and 20 / 0 / 0, other-face 1 / 0 / 0 and 4 / 0 / 0; tall 10 / 0 / 1
  and 29 / 1 / 0.

What the rows show:

- **The store suites total S2's store row, not its reads:** 189 / 4 / 5
  over both. They hold S2's 198 expiry and mfg boxes and 34 others with no
  date to score (S4), cut by S4's recipe from the export, not S2's own
  files. The 4 wrong: `11/2024` as `11/2034` (store-val, confidence 0.69),
  and on store-train the kinds S2's crops showed: the separator read as a
  colon (`22:06/2028`), `FEB` as `FE8` (once here, twice on S2's crops), a
  number added (`11/03/2025` as `11/9/3/25`).
- **Turned crops cost it little.** real-val-rot (every crop tall) 166 /
  11 / 6, as cut; real-val-rot180 168 / 7 / 8, 2 more right and 4 fewer wrong
  than as cut (177 of 187 keep the read turned upright there; why it beats
  the crops as cut wasn't looked into). synth-val-v2's upside-down stratum 268 exact, with the clean ones.
- **Where it fails it fails long:** nozzle-rows 10 exact of 300 (251
  none), dot-matrix 97, worn 155, embossed 197. The failed reads run on:
  233 of synth-val-v2's 4,800 reads and 108 of synth-val's 4,200 reached
  the 48-token cap, a character or a word repeated (`A A A A ...`,
  `100000...`, `i can i can ...`), other scripts, once LaTeX; a nozzle-rows
  crop's two reads took 6.9 s on a server of 4 threads, the other strata's
  5.0 to 5.2. The fine-tune is what fixes these; the CTC readers' rows on the
  same suites come with S9 and S10.
- **Its wrong reads look like dates:** a digit changed (`21.10.13` as
  `20.10.13`, confidence 1.0), a month word made a number (`11/OCT/2021`
  as `11/04/2021`), a digit dropped or split (`2021.11.10` as
  `2021.1.1.10`). On real-val 3 of the 11 wrong are at confidence 0.9 or
  more (156 of the 166 right); right against wrong, the AUROC is 0.915
  (real-val), 0.914 (rot), 0.855 (rot180), 0.894 (synth-val), 0.871
  (synth-val-v2), 0.941 on store-train's 3 wrong.
- **Some wrong reads are the parser's, not the reader's:** 18 of
  synth-val's 177 wrong and 31 of synth-val-v2's 196 are the text exactly
  as printed, a two-digit-year date the generator writes day first
  (`30.07.22`, truth 2022-07-30) that the frozen parser reads year first,
  as ExpDate's real packs print it (real-val's `21.10.13` is 2021-10-13).
  Every reader meets the same ones; none on real-val or the store.

Found along the way:

- **`sacct` sampled 19.0 GiB for two crop servers**, where `crop-speed`
  measured 3.5 GiB resident a server. Not looked into (perhaps the GGUF
  both servers map, counted twice, and the crops the Python process
  holds); 24 GB was enough.
- **A job's log holds the photo arm's answers:** `vlm-val` prints every
  answer, store-val's 34 by number (no photo names). The logs
  (`slurm/logs/`) are written 664 inside the 700 home, so nobody else can
  reach them; S7b's five were made 600. S7's `74165` log, with store-val's
  free answers, is still 664.
- **The queue:** `short` had 3, 4 and 8 idle CPUs on `cn1` to `cn3` at
  every look, so every job asked for 8 or fewer. `74537`, `74538` and
  `74541` started within a minute; `74539` in 14 minutes, when the smoke
  ended; `74540` waited 1 h 54 min, for a running slot (2 a user) and then
  for 8 free CPUs, which only `74539`'s end gave (`74541`, shrunk to 4,
  took `cn2`'s four first).

Tests: `tests/test_vlm.py` 32 more: 12 for the crop arm (its inputs,
stream, batching, reads, turns and llama replies), 19 for the grammar (16
of them forms it refuses), 1 for what it changed; `tests/test_crop_scores.py`
3 more. On the laptop the reader tests (353)
pass; on the login node at `b0fbc37`, niced, the whole suite: **1,274
passed, 24 skipped** in 5 min 37 s (`~/bestbefore-data/env/m3-s7b/tests.log`).

**Not checked:** the slice's 24-CPU timing (the queue gave 8, so every
seconds-a-read here is on 8 CPUs or fewer); the crop loop on a GPU (bf16,
the batched evaluations' memory and speed, its 6,250 steps, the
checkpoint it keeps: S9); batched HF reads against one at a time on a
GPU (the test is a tiny model on the CPU); a crop read's seconds on the
laptop (decision 26 asks for them; only S7b's 3-crop path check ran there,
on Metal); the grammar's own cost apart from the thread count; the
grammar's changed answers on the photos themselves (looked at from their
texts and truths); whether a repetition penalty or a shorter cap would
change a right crop read (the degenerate reads are the fine-tune's to
fix); the parser's day-month order apart from reading in the suites'
tallies (counted for synth-val only).

### S8. Roles, the strip and the pipeline · laptop

- `reader/roles.py`, `reader/pipeline.py`, `scripts/score_pipeline.py`.
- `beside()`'s numbers set on v1-train and v3-train only (the role
  measure above, now with tall boxes turned by S4's turns), recorded; then
  `choose_expiry` on those photos with true reads: the upper bound of the
  rules.
- **Tests:** made-up layouts (glued words, two dates on a line, a range,
  sideways panels, an mfg-only photo, a derived photo); the plausibility
  window; the trace.

**Commits:** `feat: roles that veto the latest date, the shelf-life strip`,
`feat: the m3 pipeline, photo to expiry with its trace`

**Done 2026-12-01** (laptop only: no cluster job, no pull). `reader/roles.py`,
`reader/pipeline.py`, `scripts/score_pipeline.py`, and
`experiments/m3-pipeline/` (`measure_roles.py`, `draw_roles.py` and a README
with every table). The plan's role measure is reproduced exactly; turned
by S4's turns, with a keyword inside the read first, expiries take
54 / 2 / 8; with true boxes and reads the rules answer 62 / 0 / 2 on the 64
training photos that print an expiry, claim nothing on the 8 that show
none, and are never wrong; decision 12's strip holds an estimated 4 of the
8 derived phrases. Only v1-train and v3-train were looked into.

Before the code:

- **The state:** the laptop at `49f4cef`, equal to `origin/main`, the
  owner's M2c work uncommitted and left alone; the cluster's checkout at
  `b0fbc37` (only `docs:` commits since); `squeue --me`: `73946` and
  `73947`, held, nothing else. They stay held (S9 releases them).

Departures, each called out:

- **`piles.store_layouts`** (new; `_store` now reads through
  `_store_lines`, yielding what it did): each numbered store photo with
  every box in pixels by its store label, its text.json and manifest
  entries. The measure, the drawings and `score_pipeline.py` read it.
- **`experiments/m3-pipeline/` began here** with `measure_roles.py` and
  `draw_roles.py` (the plan named a `summarise.py`; S12 adds the operating
  points). Its README goes in with this record, its scripts with the roles
  commit.
- **Signatures beyond the plan's:** `choose_expiry` returns a `Choice` (the
  expiry, why, and the date answered or vetoed), not a tuple;
  `life_strip(due, size, turn)` takes the photo's size and the date's turn,
  not the image (a sideways strip runs up or down the photo). Added
  `nearest`, `role_of`, `dates_in`, `plausible`, `free_due`, `strips`,
  `manufactured`, `derive`.
- **What the plan left open, settled here** (each tested first):
  - *just above*: horizontal overlap at least half the smaller width, and
    0.3 of a height of overlap allowed, as on the line. Of the readings
    tried, the only one that gives the plan's numbers (any overlap: mfg
    42 / 6 / 10).
  - *a tie* between two keywords at one gap goes to the first given. The
    plan's scratch script gave it to the due word; the measure shows both.
  - *a read's role*: a keyword inside the read first (`parse.roles_in`),
    then the boxes. A read holding both kinds of word leaves it to the
    boxes.
  - *a read's dates*: every one (a range gives two), each with the read's
    role.
  - *"the only date"*: one value among the dates in the window, however
    often read; the window drops first, as decision 13 says ("dropped as a
    candidate").
  - *the latest date read twice with contradictory roles*: vetoed (a wrong
    date is worse than none).
  - *one detector threshold* for date and keyword boxes alike (R6's).
  - *the strip*: only where a date was vetoed (`mfg` or `past`); every free
    due word's strip, the one nearest the vetoed date first, cut in that
    date's frame and read once at its turn. **Its shelf life counts from
    the earliest date read as a manufacture date** (`roles.manufactured`),
    the vetoed date only when none is (a lone date). Decision 12 says "plus
    the mfg date"; on one design the vetoed date is an import date (below).
  - *the trace*: a derived photo that claims a printed date is lost at
    `role`, one whose strip reads no phrase at `derived`; a photo with no
    expiry in frame is `right` with none and `role` with a claim, its score
    kept apart (as M0's). R4's `--min-score` drops a read before the rules;
    a found expiry box whose read was dropped is lost at `reader`.
- **`score_pipeline.py`'s choices:** sets real-val (the keyword rule's
  expiry and the boxes of the dates holding it: 158 photos, 157 with an
  expiry, each with one box, 7 dropped by the rule, as S7 scored them),
  store-val and store-train; store set v2 and ExpDate test refused (S13's).
  `THRESHOLDS` 0.01 to 0.5 (S12 may pass others), every date box read down
  to the lowest; `--min-score` (R4), `--no-strip` (R5), `--detector
  m2-<run> | m2b-<run>`, its `last.pt` checked against the recorded
  SHA-256 (decision 21's stand-in by default); readers `ppocrv6`,
  `onnx:PATH:crnn|ppocrv6`, `vlm:MODEL,MMPROJ` (`score_vlm`'s servers).
  Per-photo rows owner-only under `$CHECKPOINT_DIR/m3/pipeline/<run>/`, the
  run record counts only.

What was found (`experiments/m3-pipeline/README.md` holds every table,
each printed by `measure_roles.py`):

- **The plan's role measure is reproduced exactly**, 39 / 3 / 8 and
  40 / 8 / 10, with the plan's numbers and the two readings above. The
  export holds 74 training mfg boxes, not 75: the 75th is S6's slip of the
  pen (1.1 by 3.8 px), one of the plan's 31 tall boxes, so 30 here
  (expiry 14, mfg 16). The plan's table is rebuilt from the export (the
  slip, and M2b's 3 added dates on training photos, 1 on validation).
- **Turned by S4's turns, the tall boxes take their own words:** expiry
  11 / 2 / 1, mfg 13 / 0 / 3; all boxes, expiry 51 / 5 / 8, mfg 55 / 7 / 12;
  with a keyword inside the read first, **expiry 54 / 2 / 8**, mfg 58 / 7 / 9.
  Every tall box has turn 1 or 3, every wide one 0 or 2 (2 upside down). The
  8 expiries with no role have no keyword within reach (none printed, or a
  header out of range); they are still the latest date.
- **The drawings** (85 panels on 15 sheets, owner-only, looked at before
  the numbers were set): every sideways panel stands upright and each date
  takes the word on its line. What remains is layout, not numbers: label
  columns half a line off their dates (the 3 ties, and the 7 mfg dates that
  take a due word: harmless to the veto, the expiry being later); a
  slanted date spanning two lines of left-aligned labels of different
  lengths, the nearer by word length alone a `prod` word; a glued `EXP.`
  boxed with its full stop 0.43 of a height into its date, which then
  takes the `IMPORT.` word above. Every larger GLUE breaks another expiry,
  a tightly stacked `MFG` box from the line above then counting as on its
  line: 0.4 rescues nothing (expiry 53 / 3 / 8), 0.5 the glued pack's mfg
  date, 0.6 its expiry too, the same 54 / 2 / 8 with another box wrong. A
  tie-break by the larger overlap across the line changed no count (a
  scratch check). **`beside()`'s numbers stay the
  plan's:** line overlap 0.5, line gap 4, above overlap 0.5, above gap 2,
  GLUE 0.3.
- **The rules' upper bound** (true boxes, S4's text and turn, each photo's
  month): printed expiries **62 / 0 / 2**, the 2 nones the two wrong `prod`
  roles above; the 8 derived photos none by the rules alone, as decision
  11 means; **no date claimed** on the 4 other-face photos showing an mfg
  date nor the 4 showing none. **No wrong read anywhere.**
- **The window never dropped an expiry:** it dropped 5 mfg and 2 other
  dates more than 24 months before their photo, and was off for 64 dates
  (25 of the 64 printed photos have no EXIF month).
- **The plan's 4 "other" dates** (frozen labels) and the 2 M2b's review
  added on the photos without an expiry: 4 of the 6 come after the mfg
  date, an import date on one design and so the latest date on its photo;
  2 equal the mfg value. All 6 take the `mfg` role from a `prod` word
  beside them (the import dates from their `IMPORT DATE` word), so the veto
  holds and none is claimed. Without that role, the 4 photos with an import
  date would answer it.
- **The strip, as decision 12 sets it (12 × 1.4), holds an estimated 4 of
  the 8 derived phrases.** Every derived training photo has exactly one
  free due word. The other 4 are one design, whose `BEST BEFORE 24 MONTHS
  FROM DATE OF MANUFACTURE` runs 14.8 to 23.3 of its due word's heights past
  the word (3) or rises on a tilt across 2.26 heights (1). Longer strips,
  a what-if: 16 heights 6 / 0 / 2, 20 and 24 heights 7 / 0 / 1.
- **A flaw found and fixed before committing:** with the shelf life counted
  from the vetoed date, that design's expiry came from its import date
  (2 wrong at 16 heights, 3 at 20 and 24); counted from the earliest
  manufacture date, none is wrong.
- **The pipeline's smoke** (laptop, 2 store-train photos, M2's stand-in,
  PP-OCRv6 off the shelf, the default sweep): 3.2 s wall; the detector
  0.61 s a photo (its warm-up included), reading 0.044 s; 10 and 35
  detector boxes at 0.001, 2 date boxes each at or above 0.01; both right at
  every threshold, the sideways photo read at its S4 turn. 0 entries open
  to others; the run's folders deleted after.
- **The VLM's crop arm through the same pipeline** (laptop, Metal, one
  server, one store-train photo at threshold 0.3: 4 reads): 17.4 s wall
  with the server's start, reads 2.7 s; right. **Its turn is a weaker
  guide to a date's frame:** an upright expiry read the same at 180° at the
  same confidence (1.0) and that read was kept, so `beside()` judged its
  role upside down (no harm here: the latest date, nothing to veto). The
  VLM reads turned text as printed: S7b kept the right way up on 60 of
  store-val's 63 crops and 172 of real-val's 187, where S2's two
  recognisers chose it on every tall crop. A wrong frame can lose a veto
  or take a wrong role. The run's folders deleted, no server left running.

Tests: `tests/test_roles.py` 63 (beside on upright, sideways and upside-down
layouts, glued words, two dates on a line, a range, a keyword between two
dates; the veto, the lone date, ties; the window's edges, exactly 24
before and 120 after kept, one month further dropped, off without a
month; the strip's geometry, free due words, the manufacture date);
`tests/test_pipeline.py` 24 (the suites' cut, decision 14 at four quarter
turns, the floor and threshold, min_score, the strip, every way a photo is
lost, the script's photos and refusals); `tests/test_reader_piles.py` 1
more. Each commit on its own, in a worktree (its own `src`, `.env`'s paths
made absolute, `data/` linked, nothing skipped): the roles commit 187
passed (roles, piles, vlm, crop_scores, store_text), its
`measure_roles.py` printing the same tables; the pipeline commit the
laptop's 472 reader-related tests passed in 2 min 42 s. A worktree without
`data/` skips one VLM test (`store.DATA_DIR` sits under the repo root, not
in `.env`).

**Not checked:** the rules on real reads and detector boxes, and any
validation photo (S12); `beside()`'s numbers on a detector's boxes, looser
or tighter than hand-drawn ones (S12); the strip on real reads (every read
here an estimate from S4's phrase boxes, the characters taken as evenly
spread on one line); how often the VLM's turn misleads `beside()` over a
set (S12); the window's fallback, where an expiry misread out of the
window leaves the next date, claimed if it has no role and isn't alone
(tested as decision 13 says; no training photo shows it with true reads);
the cluster (nothing pulled, nothing run) and the whole test suite (the
laptop ran the reader-related files only).

**Decided by the owner, after the record (2026-12-01): the strip is 24
due-word heights long** (`roles.STRIP_LENGTH`; decision 12 changed). At 12
it was too short for one design's phrase. 24 (or 20) holds 7 of the 8
derived training phrases by the estimate, none wrong, against 4; 24 leaves
room for a longer phrase on unseen packs. It costs a longer crop (24 × 1.4
is about 17:1; the CRNN squeezes past 10:1, PP-OCRv6 doesn't). With it,
the rules' upper bound on the derived training photos is 7 / 0 / 1, the 1
the tilted phrase (`experiments/m3-pipeline/README.md`, re-printed). R5
still judges whether the strip stays, on store-val in S12.

### S9. The chain and the rules · laptop · *releases the GPU job*

- `m3.py`'s rules, `scripts/m3_chain.py`, `slurm/m3_chain.sh`,
  `pull_cluster_results.sh` (m3 runs: JSON and logs, never crops or
  weights). gen-v2's pile, if S3 left it.
- **A CRNN run stopped by a non-finite step is run again once in float32**
  (added 2026-11-16, after S5, at the owner's word). bf16 gave NaN on
  `cn1`'s CPU, in oneDNN's convolution weight gradient (S5's record).
  The H100 uses CUDA's kernels, not oneDNN, so bf16 stays, but it is
  untested there. If the stop fires, the chain doesn't wait days for
  another GPU job. It reads `failed.non_finite` in the run's record and
  starts the same arm and seed with `--no-amp`; both runs stay recorded,
  and the second names the first. A float32 run that stops too is left for
  the owner, never retried. The cost is at most one run's time (about
  0.6 h).
- **The VLM's crop arm** (decision 23): `m3-vlm-crop-smoke` and
  `m3-vlm-crop-ft-s0` join the chain after the photo arm's runs; `m3.py`
  gains `BUDGET["vlm-crop"]`, `VLM_EVALS`, `VLM_ARMS` and R3's eligibility
  (decision 26). Its runs wait for S7b's code.
- **Tests:** `tests/test_m3_rules.py` on made-up records (a tie goes to
  `all`, then the faster reader; the band at least 3; R3 never takes a VLM
  row; R4 per set; R5 and R6 on made-up rows); readiness waits for each
  crop pile, the store text and the code. A run stopped as non-finite is
  retried once with `--no-amp`, and a stopped float32 run is not retried.
- Dry runs on both machines; owner: `scontrol release <job>`.

**Commits:** `feat: m3 chain and its decision rules`

**Done 2026-12-02** (one session, the owner away, at their word to decide
and act; laptop, then the cluster's login node and one `short` CPU job).
The rules, the chain, its job script and the pull are in one commit
(`e3d6189`), pushed and pulled to the cluster before anything of M3
trains; the whole suite passes on the login node; the cluster's dry run
shows the CRNN smoke ready. **No GPU job was released: both held jobs were
gone**, cancelled by the cluster's root on 2026-12-01 (below). Submitting a
new GPU job wasn't in the session's permission, which named releasing
`73946` only; at the owner's word after the session's report, one was
submitted, not held: **`74592`** (below).

Before the code:

- **The state:** the laptop clean at `7f4c71e`, equal to `origin/main`,
  the owner's M2c work uncommitted and left alone (only S9's files were
  staged); the cluster's checkout clean at `b0fbc37` (S8's commits not yet
  pulled). **`squeue --me` was empty.** `sacct`: `73946` and `73947` both
  `CANCELLED by 0` (root) at 2026-12-01 11:15:40, never started, held since
  2026-11-12 17:52:44 (18 days 17 hours). In `sacct -a` over 11:00 to 11:30
  that day they are the only jobs root cancelled; no reservation (`sinfo
  -T`), and no job of anyone's waits held now. Why wasn't found (no notice
  on the cluster); an administrator removing long-held GPU jobs is likely,
  not confirmed. Nothing of ours ran or waited all session, so every pull
  was safe.

Departures, each with its reason:

- **`scripts/score_reader.py` is written here**, not in S10 (S7b's note
  named it S10's; S9's list didn't name it). The chain scores every CTC
  run on the crop suites in the GPU job ("scoring (first, as in M2)"), and
  its decisions read those scores, so the chain can't run without it.
  `--reader <run>` scores the run's newest finished attempt with the ONNX
  file its record names, its reader's `Spec` and its R1 padding, both
  turns (decision 14), each crop by `crop_scores.suite_row`, no threshold;
  `suites.json` beside its `run.json` holds each suite's tally, every
  read's `[confidence, outcome, exact]` (any threshold, R4's later, can be
  read off it) and milliseconds a crop. ExpDate's and the generated
  suites' per-crop rows go to `rows/<suite>.json` beside it; **the store
  suites' rows to `$CHECKPOINT_DIR/m3/<run>/suites/`, owner-only, never
  under `results/`** (umask 077).
- **Gates the plan's order didn't spell out**, from the owner's "a failed
  smoke should stop its fine-tunes": the CRNN smoke must pass before any
  CTC run trains, PP-OCRv6's too (one loop, one loader, one export: the CTC
  loop's only GPU smoke); each VLM arm's smoke before its fine-tune; and
  each CTC reader's seed 0 (CRNN `all`, PP-OCRv6 `s0`) must finish before
  that reader's other runs, so a fault the smoke missed costs one run, not
  nine. A gate that failed twice, or is blocked, blocks what waits on it,
  for the owner; blocked tasks never bring a replacement job.
- **What passing means for a GPU smoke**, fixed in `m3.py` before any run:
  a CTC smoke must train to its end (finite), export a file whose parity
  passes, and its loss must fall, the last log window's mean under the
  first's (`m3.ctc_smoke`). Not S5's "under half": the smoke is 1% of a
  run (`m3.SMOKE_BUDGET`, 100,000 crops: 390 steps of 256, the run's own
  bf16, 16 workers and 20 evaluations), its schedule squeezed into steps
  that S5's CPU smoke spent on CTC's plateau (about 3 from step 100 to
  600), so halving could fail a GPU that trains. A VLM smoke must end
  with nothing failed and its probe loss fall (`m3.vlm_smoke`, S7's and
  S7b's test).
- **The VLM's GPU smokes:** on a GPU `--smoke` keeps the fine-tune's
  micro-batches (4 x 4; the crop arm's 16), not the CPU smoke's 1 x 2, and
  its first step takes the set's largest photos, the store's (the cap's
  1,850 visual tokens), with the probe's records left out of its steps (the
  store's photos repeat three times an epoch): the smoke meets the
  fine-tune's peak memory and its speed in bf16, which S7 and S7b left to
  S9. Its runs are `m3-vlm-smoke-gpu` and `m3-vlm-crop-smoke-gpu`, so the
  chain never takes S7's CPU smoke (`m3-vlm-smoke`) for its own. The CPU
  smokes are unchanged.
- **R3's signature:** `decide_reader(readers, band, ms, ref)`, `readers` by
  name: only `m3.PHONE_READERS` (CRNN, PP-OCRv6) are eligible, any other
  key (a VLM arm) is left out (decision 26). The plan names no reference
  for R3's guard; it is R2's, CRNN `exp`'s mean. R3's PP-OCRv6 is the
  fine-tune's three seeds (the band needs seeds); off the shelf it is
  baseline C's reader, not a candidate. `None` if neither passes.
- **The guard** is `m3.GUARD = 0.01` (the plan's "1 point"), taken on
  means, an arm's or a reader's three seeds, as M2b's guard is.
- **R4** (`m3.threshold`): kept means a confidence at least the
  threshold; a read with no confidence counts 0; when even the most
  confident reads hold too many wrong, the threshold sits just above them
  and keeps nothing. Each set alone, as the plan says (a test where the
  pooled sets would pass and store-val alone doesn't).
- **R5** counts the net change in right and in wrong reads.
- **R6 reads "the most right reads" over both sets together**, the rule's
  scope ("end to end on store-val and real-val photos"); its caps are per
  set as written. The other reading, store-val's right reads alone, would
  weigh the store more (real-val has 158 photos to store-val's 34): the
  owner's to choose before S12, if wanted. `None` if no threshold keeps
  within both caps.
- **The band is fixed once written** in `m3-decisions.json` (the plan:
  "fixed once those are scored"); R2 and R3 are worked out again from
  complete inputs each time. One decisions file holds R1's recipe, S6's
  route and the chain's keys; `m3.decisions()` keeps the earlier ones.
- **R3 waits for `results/runs/m3-laptop-ms.json`**, `{"crnn": ms,
  "ppocrv6": ms}` a crop on the laptop's CPU, which S10 writes. The cluster
  never has it, so in the job R3 waits; S10 decides R3 on the laptop. A
  pull doesn't touch that file (the cluster has none), but it does replace
  the laptop's `m3-decisions.json` with the cluster's, so S10's R3 is
  recomputed, not kept, after a pull.
- **Readiness**, as the plan asks (each crop pile, the store text, the
  code), in this order in a task's note: what it follows (a smoke, a seed
  0, S6's route: PP-OCRv6 is blocked unless it is `pytorch`), then its
  data (each pile's `check.json` ok, a training pile's visibility measured
  for its manifest; the export's `text.json` the frozen text made for this
  export and every store pile it reads cut from that file; the VLM set;
  ExpDate's validation list; the pretrained models), then the code: a
  clean checkout at a commit on `origin/main` (`git merge-base
  --is-ancestor`), the frozen parser, `m3.VISIBLE_MIN`, R1's recipe.
  Every run records its commit, so a dirty or unpushed checkout runs
  nothing.
- **The float32 retry**, as the plan says, and two cases it left open: a
  float32 attempt killed with its job (no step for the watchdog's 2 hours)
  counts as stopped too, and once a float32 attempt exists the run never
  goes back to bf16. Only the CRNN's: a non-finite PP-OCRv6 run is tried
  once more as it was (the chain's rule for any failure), then left for
  the owner; the plan doesn't say otherwise, the owner may.
- **The watchdog's own signal:** both trainers write `progress.json`
  (`runs.Progress`: step 0 as the loop starts, then at most once a minute,
  the last step always), `chain.Chain` takes a `measure` (M2's and M2b's
  stays Ultralytics' `results.csv`) and the chain reads steps: 2 hours
  without a step stops a run, so the VLM's 3-hour fine-tune isn't stopped
  as stalled. Its failure message names the script it ran
  (`train_reader.py exited with 1`), not always `train_detector.py`.
- **A second job waits** (up to 4 hours, every 10 minutes) while another
  runs a task that tasks here wait for, rather than ending and queueing a
  replacement that would end at once. With one job it never waits.
- **The job runs under `umask 077`** (it reads store crops and photos; its
  checkpoints and answers stay the owner's), with `OMP_NUM_THREADS` the
  job's CPUs, models offline (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`) and
  `OMP_WAIT_POLICY=PASSIVE` (torch beside ONNX Runtime in each export's
  parity and the scoring), as `m3_cpu.sbatch`'s tasks do.
- **`pull_cluster_results.sh`** already took every JSON of `results/runs/`;
  for M3 it brings each run's `run.json`, `progress.json`, `suites.json`,
  the non-store `rows/`, and `m3-decisions.json`, and the logs; nothing of
  `$CHECKPOINT_DIR/m3/` (store rows, the VLM's store answers, adapters,
  weights). A test holds it to that.

The chain (`scripts/m3_chain.py`, `slurm/m3_chain.sh`; `m3_gpu.sbatch` as
S1 left it): 18 training tasks in the plan's order (the CRNN smoke;
`crnn-all-s0`, `ppocrv6-ft-s0`; the photo arm's smoke and fine-tune; the
crop arm's; the CRNN's other 8 runs; PP-OCRv6's `s1`, `s2`; the off-the-
shelf record) and 13 scoring tasks, one a CTC run. Estimates from "Compute
budget": 14.0 GPU hours of training, about 1.3 of scoring on the job's
CPUs.

Tests (written first, each case the plan lists): `tests/test_m3_rules.py`
28 (the numbers; the band, at least 3, all three seeds or none; the guard's
edge; R2's ties to `all` then `exp+gen`, its band, its guard; R3's ties and
band to the faster reader, never a VLM row, `None` when both fail the
guard; R4 per set, its empty case; R5; R6's caps and tie; both smokes'
criteria; the decisions as their inputs complete, R3 waiting for the
laptop's milliseconds, the band fixed); `tests/test_m3_chain.py` 28 (the
order; what is ready first; each pile, the store text, the code, R1, the
cut-off, the route, the models; the smokes' and seed 0's gates; a smoke
that trains but doesn't pass; every command; the off-the-shelf record; the
float32 retry, a float32 stop left for the owner, a job that ends between
them, a killed float32 attempt, only the CRNN; the watchdog's measure;
checkpoints by the public suites only, decision 17; the decisions file;
the dry run writes nothing; the job scripts; the second job's wait; the
pull); `tests/test_score_reader.py` 3; one each more in `test_chain.py`
(a chain measuring steps), `test_config_and_runs.py` (`Progress`), and
two in `test_crnn.py`, four in `test_vlm.py`. The feat commit alone, in a
worktree (`.env`'s paths absolute, `data/` linked): **185 passed, none
skipped** (S9's test files; the CRNN's end-to-end runs left out on the
laptop for its heat). The whole suite on the login node at `e3d6189`,
niced, under `nohup`: **1,423 passed, 24 skipped** in 7 min 51 s (the
same 24 as S7b's run; S9's test files alone there, with `-rs`: 191 passed,
the 1 skip the laptop-only store-label test of `test_vlm.py`).

**The dry runs.** The laptop: every training task waits for crop piles the
laptop lacks, or for the VLM set, and the checkout has the owner's M2c
work, so nothing would start there. **The cluster at `e3d6189`: the CRNN
smoke, both VLM smokes and the off-the-shelf record ready**, every other
task waiting for its smoke or its run; decisions "R1 pad 0, turning on
(the owner's departure), S6's route pytorch". It took 73 s on the login
node beside the suite, 12 s of it CPU (Lustre's reads and the imports,
likely; not looked into), so each of the job's passes over its tasks
costs about a minute between runs. The store piles were
cut from the export's very `text.json`, and every training pile's
visibility from its manifest (checked by hand too).

**The scoring, checked on the real suites** (job `74581`, `short`, `cn2`,
4 CPUs, 8 GB, at `e3d6189`; 1 min 37 s, TotalCPU 4 min 22 s, `sacct`'s
MaxRSS 1.39 GB): `score_reader.py` on PP-OCRv6 small off the shelf,
through a record named `m3-ppocrv6-off-check`, which the chain never takes
for its own `m3-ppocrv6-off` (made by job `74580`, which then died at
`/usr/bin/time`, missing on the compute nodes: CLAUDE.md). Every suite read
both ways at R1's padding (0), no threshold:

| Suite | Crops | Exact text | CER | Right / wrong / none (no date to score) | ms a crop, both reads, 4 threads |
|---|---:|---:|---:|---|---:|
| real-val | 187 | 172 | 0.022 | 175 / 5 / 3 (4) | 13.8 |
| real-val-rot | 187 | 172 | 0.017 | 176 / 4 / 3 (4) | 12.3 |
| real-val-rot180 | 187 | 173 | 0.018 | 175 / 4 / 4 (4) | 12.3 |
| synth-val | 2,100 | 1,591 | 0.105 | 1,622 / 106 / 372 | 11.7 |
| synth-val-v2 | 2,400 | 1,732 | 0.118 | 1,759 / 123 / 518 | 11.7 |
| store-val | 63 | 58 | 0.015 | 58 / 0 / 2 (3) | 11.5 |
| store-train | 169 | 145 | 0.040 | 122 / 4 / 12 (31) | 11.7 |

The store suites' rows went to `$CHECKPOINT_DIR/m3/<run>/suites/` (folder
700, files 600, 0 entries open to others), and no store crop's key, text or
read is under `results/runs/`. These are baseline C's reader on S4's suite
crops, beside S7b's untrained crop arm on the same suites (exact text:
real-val 164, store-val 61, store-train 150, synth-val 1,574, synth-val-v2
1,703). A check, not the chain's record: the GPU job still makes and scores
`m3-ppocrv6-off` itself. Real-val's 172 exact here against the 169 S7b
quoted for PP-OCRv6 on S2's own crop files (other files of the same boxes)
wasn't looked into; the tables are S10's.

**The release: not done.** S9's last step was `scontrol release 73946`
with `73947` kept held. Both were cancelled by root the day before. The
closest the session could come without a GPU job of its own was to leave
the chain pushed, pulled, tested and dry-run on the cluster. **The owner
submits it:** `cd ~/bestbefore && sbatch slurm/m3_gpu.sbatch` (one job, as
planned: about 14 GPU hours in its 3 days, a running slot left for CPU
jobs). Root's cancelling says a held job may not keep a place for weeks;
whether to hold a second is the owner's call.

**The GPU job: `74592`, submitted not held** (2026-12-02 10:21:28 IST, at
the owner's word after the report: one job, no hold). Before it, the
laptop and the cluster's checkout were both at `768f152`, equal to
`origin/main`, the checkout clean and `squeue --me` empty; the command
checked the checkout again, then ran `umask 077 && sbatch
slurm/m3_gpu.sbatch` (an owner-only log). At 10:22 it waited with reason
`Priority`: all four H100s busy, the first due to free (by its time
limit) at 17:55 that day; two GPU jobs first in line (`74565`, 10 hours;
`74575`, 7 days); four older ones waiting on their owners' cap or on a
dependency (two `afterok` on the running array `74546`). `squeue --start`
gave 2026-12-04 22:42, when `74546_4` reaches its limit, but leaves out
those two, which may take that GPU first, so it can be early; jobs ending
before their limits bring it closer. **Until the chain ends, nothing it
runs is pulled on the cluster:** a task runs at the checkout's commit when
it starts, so even a pull before the job starts changes what it runs. A
change the chain should carry goes in before it starts, pulled and dry-run
again. Not seen: the job's start and the CRNN smoke's log; with two GPU
jobs ahead and every GPU busy for hours, it couldn't start within the
session's half hour, so the session didn't wait.

**The chain rehearsed on a CPU** (job `74600`, `short`, 16 CPUs of
`cn3`, at `768f152`, 2026-12-02 10:44 to 11:06, at the owner's word while
`74592` waits; `experiments/m3-chain-rehearsal/`): the chain's own
`run_task` on a copy of its CRNN smoke task named `crnn-smoke-rehearsal`,
the GPU job's command plus `--device cpu --threads 14 --no-amp`, then the
chain's own scoring task on that run. **The wiring works:** the watchdog
read the trainer's `progress.json` each minute; the smoke trained its 390
steps (116 crops a second), exported and passed `m3.ctc_smoke`;
`score_reader.py` scored the trained run on all 7 suites in 34 s; the
chain's `done` took both tasks; the GPU smoke still had no attempt and the
checkout stayed clean; the store rows stayed owner-only, none under
`results/runs/`. **At 390 steps the CRNN reads nothing:** exact 0 and CER
1.0 at all 21 evaluations and on every suite, blanks only (CTC's plateau,
as expected above). A tie keeps the earlier checkpoint, so the export is
step 19's, and its parity of 1.0 compares empty reads with empty reads. So
the GPU smoke can show that the H100 trains the CRNN without NaN and that
its loss falls, not that it reads. The first sign of reading is
`crnn-all-s0`'s evaluations, and the chain started the CRNN's other 8
runs once that run finished, reading or not. The owner chose that they
wait until seed 0 reads (below).

**The seed-0 reading gate** (at the owner's word after the rehearsal;
`4697863`, pulled on the cluster at 11:18 while `74592` waited, so the job
runs it): the CRNN's other 8 runs start only once `crnn-all-s0` reads
(`m3.ctc_reads`: one of its evaluations read at least one crop of the
checkpoint suites exactly, its best pooled exact above 0). If it reads
nothing, they are blocked, left for the owner, and the job goes on with
PP-OCRv6 and the VLM; `crnn-all-s0`'s scoring still runs. PP-OCRv6's gate
is unchanged: it starts from trained weights, so it reads from its first
step and the check would say nothing. Tests first: the rule on made-up
records, and the chain blocking the 8 runs behind a seed 0 that reads
nothing, then letting them go once it reads (the tests' finished runs now
read). The commit alone in a worktree: 72 passed (the rules', the chain's
and the scoring's tests). On the login node at `4697863`, niced, under
`nohup`: the whole suite **1,425 passed, 24 skipped** in 6 min 10 s (S9's
1,423 and the 2 new tests; its 3 warnings are torch's TF32 note in
`test_crnn.py`'s non-finite replays), and the dry run as before: the CRNN
smoke, both VLM smokes and the off-the-shelf record ready, everything else
waiting for its smoke or its run, the rehearsal's run counted for nothing.
**The job runs `4697863`: nothing it runs is pulled on the cluster again
until the chain ends.**

**Not checked:** anything on a GPU (bf16 for the CRNN, PP-OCRv6 and the
VLM on the H100, the smokes' memory and speed, the loader on `cn5` and
`cn6`, the CUDA path the rehearsal can't take); the chain's own loop in a
GPU job (claims, replacements, the wait; its watchdog and its scoring of a
trained run ran in the CPU rehearsal only); whether the GPU nodes' CPUs
are the CPU nodes' model, for ONNX Runtime's last bits in the job's
scoring; why root cancelled the held jobs; R6's reading (both sets), for
the owner.

### S10. CRNN and PP-OCRv6 results · cluster runs, then laptop

Pull; the band, R2, R3; the crop suites by arm, stratum and tag; the
store-train gap (memorisation); size and milliseconds a crop on the
laptop's CPU (from ONNX, a few hundred real-val crops: light), written to
`results/runs/m3-laptop-ms.json` as `{"crnn": ms, "ppocrv6": ms}`, which
R3 waits for (S9). READMEs of
`m3-crnn-data` and `m3-ppocrv6`. The VLM's crop rows join these tables in
S11. **Commits:** `docs: m3 plan, S10's readers`

**Done 2026-12-09** (one session; the laptop and the cluster's login
node; no job submitted, nothing rerun). The tables are in
[`experiments/m3-crnn-data`](../experiments/m3-crnn-data/README.md) and
[`experiments/m3-ppocrv6`](../experiments/m3-ppocrv6/README.md), each
rebuilt from the run records by its `summarise.py`, which works the
band, R2 and R3 out again with `m3.py`'s own functions and exits 1 if
they differ from `m3-decisions.json`.

**The state, checked first:**

- The laptop at `f8020b9`, equal to `origin/main`, the owner's
  `docs/m2-synthetic-generator.md` uncommitted and left alone. The
  cluster's checkout clean at `4697863`, the chain's commit; not pulled
  (S10's cluster checks ran as copies in `/tmp`, removed after). `squeue
  --me` empty all session.
- **Job `74592`: `COMPLETED`, exit 0**, 2026-12-02 16:07:25 to 23:58:14 on
  `cn6` (one H100 NVL, driver 560.35.05), 7 h 50 min of its 3 days.
  `sacct`: TotalCPU 28 h 36 min (3.6 of its 24 CPUs busy on average),
  MaxRSS 11.3 GB by its sample.
- **Every task, from its log and records:** all 18 training tasks and 13
  scoring tasks ran once each, in the plan's order, each logged `[done]`;
  no `[retry]`, no failure (`results/runs/m3-failures/` was never made),
  `m3-claims/` empty, and the job ended "nothing left that a GPU job could
  do". Every run record: `4697863`, clean, `retry_of` none, `failed` none;
  every CTC run in bf16 (`amp`), its export's parity 1.0 on real-val's 374
  reads; each VLM run `ended`.
- **The seed-0 gate:** the CRNN smoke read nothing at its 390 steps, as
  the CPU rehearsal (`74600`) had, but passed `m3.ctc_smoke` (its loss
  5.2 → 3.2); **`crnn-all-s0` read from its first evaluation** (real-val
  0.909 exact at step 1,953, pooled 0.717), so `m3.ctc_reads` released
  the CRNN's other 8 runs and none was blocked.
- **bf16 on the H100:** the CRNN's 10 runs and PP-OCRv6's 3 trained to
  their ends with no non-finite step, so **the float32 retry never ran**.
- **The pull** (`scripts/pull_cluster_results.sh`): every M3 run's
  `run.json`, `progress.json`, `suites.json`, the public suites' `rows/`,
  `m3-decisions.json` and the logs. No store crop's key or text came over
  (searched); the store suites' rows stayed in 15 owner-only folders on
  the cluster (0 files open to others).

**What the job took**, against "Compute budget":

| Task | Took | Plan |
|---|---|---|
| CRNN smoke | 4 min | 5 min |
| CRNN, 9 runs | 26 to 33 min each, 4.11 h in all | about 0.6 h each, 5.4 h |
| PP-OCRv6 fine-tune, 3 runs | 16 to 17 min each, 0.83 h | about 0.5 h each, 1.5 h |
| VLM photo arm: smoke, fine-tune | 4 min; 1 h 54 min | 0.2 h; about 3 h |
| VLM crop arm: smoke, fine-tune | 2 min; 44 min | 0.2 h; 1 to 3 h |
| scoring, 13 CTC runs on the job's CPUs | 18 to 25 s each | 3 to 10 min |
| **the job** | **7 h 50 min** | **about 14 h** |

**The rules** (the chain's, reproduced on the laptop by `m3.decisions()`
and both `summarise.py`):

- **The band: 3**, the floor: CRNN `all`'s seeds read 59, 60 and 60 of
  store-val's 60 dated crops (a spread of 1).
- **R2: `all`**, the highest mean on store-val (59.67; `exp+gen` 57.67,
  `exp` 56.00), all three passing the guard. **The guard passed `all` by
  0.6 of a crop** summed over its seeds (mean real-val exact 0.9608, the
  line 0.9597 under `exp`'s 0.9697): see the 172-against-169 finding
  below for how little that is.
- **R3: PP-OCRv6 fine-tuned**, decided on the laptop and written to
  `m3-decisions.json` there: both pass the guard (PP-OCRv6's mean 0.9697
  is `exp`'s exactly), store-val 60.00 against 59.67, inside the band;
  the tie-break, **the laptop's milliseconds: PP-OCRv6 20.9 ms a crop,
  the CRNN 28.2**. A later pull replaces the laptop's decisions file with
  the cluster's (no R3); `m3.decisions()` gives R3 back from the records
  and `m3-laptop-ms.json`, which a pull never touches (S9).

**The laptop's milliseconds** (`experiments/m3-ppocrv6/laptop_ms.py`, its
method written in its docstring before the first measure): the exported
files copied from the cluster into the laptop's gitignored
`data/checkpoints/m3/`, each checked by the SHA-256 it was scored with;
real-val's 187 crops (their records byte-identical to the cluster's: the
manifests differ only in host and time); `score_reader.py`'s own call,
both reads; 4 threads (the M2's performance cores, as every earlier
laptop measure), a warm-up, then 5 passes with the readers taking turns;
1 thread beside it. Apple M2, on battery (low-power mode off), load
average 1.8 to 2.2.

| Reader | 4 threads, median (passes) | 1 thread | 24 threads of `cn6` (the job) | Reads as the cluster's |
|---|---:|---:|---:|---:|
| CRNN `all` (seed 0) | **28.2** (26.5 to 28.5) | 92.4 | 2.89 | 187 of 187 |
| PP-OCRv6 fine-tuned (seed 0) | **20.9** (20.1 to 21.5) | 60.4 | 4.17 | 187 of 187 |
| PP-OCRv6 off the shelf | 20.6 (19.9 to 21.1) | 59.8 | 4.33 | 187 of 187 |

- **The order flips between the machines.** On the cluster's 24 threads
  the CRNN is the faster; on the laptop's 4 or 1 it is the slower, every
  pass apart. With the cluster's numbers the tie-break would have named
  the CRNN; the rule names the laptop's because a phone has few cores.
  Why (`count_macs.py`): the CRNN does about 2.26 billion multiply-adds a
  read at 48 × 320 px (7 full-height convolutions), PP-OCRv6's
  convolutions about 1.0 billion (on the official file; 13 nodes of its
  attention unsized, so a floor). Many threads split the CRNN's large
  convolutions well; few threads pay for the work itself. All three files
  are plain float32 (no bf16 left in the CRNN's graph: checked).
- **Not "light":** the measure took 4 minutes of the laptop's CPU (450 s
  user), not the seconds the plan guessed: its 2 to 4 ms a crop
  (decision 26) were the cluster's, and the laptop is 5 to 10 times
  slower. Run once.

**The readers on the crop suites** (no threshold; means of 3 seeds; exact
text, then right / wrong / none):

| Suite (crops) | CRNN `exp` | CRNN `exp+gen` | CRNN `all` | PP-OCRv6 off the shelf | PP-OCRv6 fine-tuned |
|---|---|---|---|---|---|
| real-val (187) | 181.3; 179 / 2.7 / 1.3 | 180; 177.7 / 3.3 / 2 | 179.7; 177.3 / 4 / 1.7 | 172; 175 / 5 / 3 | 181.3; 179 / 2.3 / 1.7 |
| synth-val (2,100) | 1,129; 1,235 / 430 / 435 | 1,843; 1,833 / 211 / 56 | 1,847; 1,838 / 206 / 56 | 1,591; 1,622 / 106 / 372 | 1,894; 1,877 / 135 / 88 |
| synth-val-v2 (2,400) | 1,449; 1,485 / 480 / 435 | 2,103; 2,077 / 276 / 47 | 2,090; 2,071 / 278 / 51 | 1,732; 1,759 / 123 / 518 | 2,116; 2,089 / 184 / 127 |
| store-val (63; 60 dated) | 37.7; 56 / 2.3 / 1.7 | 60.7; 57.7 / 0 / 2.3 | 62.3; 59.7 / 0 / 0.3 | 58; 58 / 0 / 2 | 63; 60 / 0 / 0 |
| store-train (169; 138) | 123.3; 113.7 / 15 / 9.3 | 148; 126 / 7.7 / 4.3 | 159; 133 / 2 / 3 | 145; 122 / 4 / 12 | 161.7; 135.3 / 1.3 / 1.3 |

Findings (each README has the strata, the tags and the runs):

- **The generator is what teaches the CRNN print beyond ExpDate's**
  (`exp` → `exp+gen`: synth-val-v2 +653 exact, wrong 480 → 276; store-val
  text +23). **`exp` reads store dates but not their letters:** 56 of 60
  dates right, 37.7 of 63 texts exact; over its seeds it dropped 158 and
  changed 42 of store-val's typed letters against 10 slips in its digits
  (`store_chars.py`, on the cluster's owner-only rows, counts only).
- **Store-val is nearly full** for every trained reader (59.7 to 60 of
  60), and its 7 dot-matrix crops are read by all. It can choose between
  readers only by its band, and R2 and R3 were both decided inside it.
- **The store-train gap:** `all` over `exp+gen` gains 11 exact texts on
  its own training crops (+6.5 points, wrong 7.7 → 2.0) and 1.7 on
  store-val (+2.6 points), where `exp+gen` leaves only 2.3 to gain: the
  store crops are partly remembered, and nothing says they hurt unseen
  designs; 2.3 texts can't say more (v2, S13).
- **Fine-tuning lifts PP-OCRv6 on every suite** and turns nones into reads:
  on synth-val-v2 nones 518 → 127, right +330, wrong 123 → 184.
- **PP-OCRv6 fine-tuned against CRNN `all`:** more exact text on every
  suite, **fewer wrong reads everywhere** (synth-val-v2 184 against 278),
  more nones (127 against 51); the CRNN rarely answers none. Every reader's
  worst stratum is synth-val-v2's nozzle-rows (CRNN `all` 124.7 wrong of
  300, PP-OCRv6 81): R4 (S12) has those to remove.
- **Real-val's 172 (S9, the job) against S7b's 169 is the crop files**
  (`s2_crops.py`): S2 read its own PNG crops with PaddleOCR, S9 and the job
  read S3's JPEG 95 records of the same boxes through the official ONNX
  file. Texts alike on 179 of 187; the 4 crops whose score differs all
  move S3's way (3 exact more, 3 nones to right, wrong 5 both). The job's
  ONNX path reads S2's files 169 and S3's 172, the same three crops apart,
  so the runtime isn't the cause; the four crops are the same size (one
  a pixel shorter). **Real-val's exact text moves about 3 crops (1.6
  points) on invisible pixel changes**, more than the guard's 1 point on a
  single run (the guard takes three seeds' mean, which damps it).

**S9's "Not checked", answered by the job:**

- bf16 on the H100: the CRNN and PP-OCRv6 trained to their ends (above);
  the VLM's four runs ended (S11 reads them).
- The smokes' memory and speed: the CRNN smoke 3,059 crops a second
  training, 76% of its time waiting for a cold loader; the VLM's GPU
  smokes peaked at 18.6 GiB (photo arm) and 8.0 GiB (crop arm) by
  `cuda_peak_gib`, their probes' losses falling (0.66 → 0.17, 0.65 →
  0.51); the fine-tunes peaked at 18.7 and 9.1 GiB, at 3.55 examples
  (1,791 tokens) and 38.1 examples (4,186 tokens) a second.
- The loader on `cn6`: the first CRNN run waited 24% of its time (up to
  71% early, the node's file cache cold), every later run 0 to 2%;
  PP-OCRv6 never waited (the GPU its limit).
- The CUDA path and the chain's own loop in a GPU job: claims taken and
  released, the decisions written as their inputs came in (band after
  `all-s2`'s scoring, R2 after `exp-s2`'s), R3 left waiting. Not exercised:
  a replacement job and the second job's wait (one job, which never ran
  short of time).
- ONNX Runtime's last bits on the GPU node: PP-OCRv6 off the shelf read
  all 5,293 suite crops alike on `cn6` (the job) and `cn2` (S9's `74581`),
  confidences within 1.4e-6. Slurm shows both as 2 × 24 x86-64 cores,
  not their model.
- Still open: why root cancelled the held jobs; R6's reading (both sets),
  for the owner before S12.

**Departures, each with its reason:**

- **The tables live in each experiment's own `summarise.py`** (S2's
  pattern), not yet in `m3_results.py`: S10's one commit is a docs commit,
  and the report's module (S14) can lift them. Both reuse M2's tested
  block writer (`m2_results.summarise`).
- **Four small scripts beyond the slice's list**, each in its experiment
  folder and printing counts only: `laptop_ms.py` (R3's input),
  `count_macs.py` (why the order flips), `s2_crops.py` and
  `store_chars.py` (cluster-side checks: S2's crop files, the store
  suites' owner-only rows). None changes a rule or a decision.
- `laptop_ms.py`'s record names `f8020b9` dirty: it ran before S10's
  commit, the owner's M2 doc also uncommitted.

**For the owner, not decided here:** which of PP-OCRv6's three seeds is
"the M3 reader" in S12's pipeline and on the phone (the plan scores every
run end to end, but names no seed for R3's reader). CLAUDE.md's lesson
"time readers on a small CPU: the cluster's 24 threads order them the
other way" went in with the owner's OK (2026-12-09, after S10's commit).

**Not checked:** R4's thresholds and anything end to end (S12); the VLM's
runs beyond their records' ending (S11); the laptop's measure on mains
power and at other crop widths; a phone's browser (M5); PP-OCRv6's
attention in the multiply-add count; why `exp` trains 8% slower; why
`exp-s2` kept step 3,906 on its plateau (its real-val 0.963 there, 0.984
at the end, by training's own evaluation: `exp`'s mean, the guard's
reference, is a little low, which made the guard easier, not harder); store set v2 and ExpDate test
(never opened).

### S11. VLM results · cluster, then CPU jobs

- **The photo arm:** merge, convert (GGUF); real-val and store-val photos
  on CPUs, free and constrained (decision 25); HF against GGUF on the free
  answers; R4 on the constrained ones.
- **The crop arm:** merge, convert; every crop suite through GGUF on CPUs
  (split by suite, sized from S7b's smoke); HF against GGUF on real-val's
  crops; R4.
- **The reading table** ([Reading against understanding](#reading-against-understanding-decision-23),
  table 1): every reader on the crop suites, wrong reads by synth-val-v2's
  strata, size and seconds a read.
- `m3-vlm`'s README: both arms, untrained against fine-tuned, free against
  constrained.

**Commits:** `docs: m3 plan, S11's vlm`

**Done 2026-12-09** (one session; the laptop, the cluster's login node and
five CPU jobs; no GPU job, nothing retrained). The tables are in
[`experiments/m3-vlm`](../experiments/m3-vlm/README.md), rebuilt from the
run records by its `summarise.py` (M2's block writer, as S10).

**The state, checked first:**

- The laptop at `74dbf07`, equal to `origin/main`, the owner's
  `docs/m2-synthetic-generator.md` uncommitted and left alone. The
  cluster's checkout clean at `4697863`; `squeue --me` empty; 269 GB of
  the quota used.
- Both fine-tunes' records `ended` (job `74592`, `4697863`, clean): the
  photo arm `20261202-170744-m3-vlm-ft-s0`, its last adapter (step 1,521)
  kept as S7 set, SHA-256 `b4702499a030cfe5…`; the crop arm
  `20261202-190353-m3-vlm-crop-ft-s0`, step 6,250 kept, the best pooled
  and its last, `02aa9aec272d536b…`. Nothing merged yet; every folder
  owner-only.
- **The tallies, from the code** (`vlm.score_answer`): on a photo whose
  truth prints the field, `right`, `wrong` or `none`; where it doesn't
  (`other-face`, an unprinted mfg), `null` if the model wrote none and
  `claimed` if it wrote a date. A crop's outcome (`crop_scores.suite_row`)
  is None where its text gives no date. R4 (`m3.threshold`) counts
  `wrong` against the cap; so the photo arm's `claimed` is passed to it as
  wrong (a date where none is in view is a wrong read) and `null` as no
  date.

**The code first** (`420d748`, `feat:`, pushed and pulled on the cluster
before any job): `m3_cpu.sbatch vlm-ft ARM` merges the adapter (float32,
saved bf16), converts it (`vlm_gguf.sh`: Q8_0 and bf16), checks its
tensors against the untrained files with the projector **required**
byte-identical (`score_vlm.py tensors --identical`, exit 1 otherwise),
then compares the merged HF model with both GGUFs; `vlm-val` and
`vlm-crops` take a model's name; a photo pass's record keeps each answer's
confidence and outcome (no key, no text), R4's input. 3 new tests; the
94 of `test_vlm.py` pass.

**The jobs** (`short`, all submitted 18:00:36 at `420d748`, the scoring
ones `afterok` on their arm's check, each `COMPLETED` with exit 0; every
output owner-only, 0 entries open to others; logs mode 600):

| Job | Task | Node, CPUs | Took | TotalCPU | MaxRSS (sampled) |
|---|---|---|---:|---:|---:|
| `74823` | `vlm-ft photo`: merge, convert, tensors, HF against GGUF on S7's 50 photos | `cn2`, 8 | 45 min | 4 h 31 min | 10.6 GB |
| `74824` | `vlm-ft crop`: the same, real-val's 187 crops both ways | `cn2`, 8 | 36 min | 2 h 59 min | 9.1 GB |
| `74825` | `vlm-val ft`: 199 photos, free | `cn2`, 8 | 1 h 4 min | 7 h 55 min | 12.9 GB |
| `74826` | `vlm-val ft grammar`: the same, constrained | `cn2`, 8 | 1 h 5 min | 7 h 59 min | 13.0 GB |
| `74827` | `vlm-crops crop-ft 4`: all 7 suites, 10,586 reads, 4 servers × 4 threads | `cn3`, 16 | 1 h 48 min | 26 h 53 min | 39.4 GB |

Against "Compute budget": the photo passes took about an hour each, as
planned (on 8 CPUs, where S7's 27 minutes had 24); the crop suites 1 h
48 min on 16 CPUs, against S7b's 3 h 54 min over two 8-CPU jobs.
`74826` waited 1 h for the QOS's second running slot. The quota rose to
289 GB (two merged models and their GGUFs, about 10 GB an arm).

**Cluster-side checks on the login node** (counts only, run records):
`grammar-diff` on the photo passes; `train_vs_gguf.py` and `turns.py`
from `/tmp` copies, the cluster's checkout not pulled while S11's jobs ran
(their records name `420d748`; the copies' SHA-256s `02b6b67f…` and
`f3a7a049…` are the files committed in `2ba7f86`).

**The GGUF path** (decision 16):

- Each adapter moved 196 of the 310 Q8_0 tensors (the largest move
  0.0099 photo, 0.021 crop), left 114 unchanged and **all 316 of the
  projector's byte-identical**: decision 24's one projector holds. Q8_0
  files, for S13 to check against:

  | Arm | `model-q8_0.gguf` bytes | SHA-256 |
  |---|---:|---|
  | photo | 1,834,427,520 | `177c02ac873b4cfa60d94678eacd6b733f3a207813ada7caa398b704981581b4` |
  | crop | 1,834,427,520 | `0dacbeb8573f7f170753dd0419702bb177b92bebbb4dbfc427384a985882ae34` |

- HF (float32, CPU) against Q8_0 on the same pixels: the photo arm the
  same text on 49 of 50 photos and the same expiry on 50 (the untrained
  model in S7: 46 and 49); the crop arm 367 of 374 reads, **all 7 apart
  upside-down reads**, none of the 187 upright. bf16 matched HF on 50 of
  50 and 372 of 374: the gap is Q8_0's rounding.
- Training's last validation (bf16 on the GPU, adapter unmerged) against
  the GGUF's free answers: the same text on 197 of 199 photos, every
  store-val one; one real-val expiry right in training, none through
  llama.cpp. For these runs decision 16's hint was the result.

**The results** (the README has every table):

| | real-val | store-val |
|---|---|---|
| Photo arm, untrained free (S7) | 124 / 9 / 24 | 10 / 9 / 11 |
| Photo arm, untrained constrained (S7b) | 140 / 17 / 0 | 13 / 17 / 0 |
| **Photo arm, fine-tuned**, free and constrained alike | **151 / 5 / 1**, 1 claimed | **27 / 3 / 0**, 4 null |
| Photo arm at R4 (0.621) | 151 / 3 / 4 (the claim counted wrong) | 26 / 0 / 4 |
| Crop arm, untrained (S7b) | 166 / 11 / 6; 164 exact | 58 / 1 / 1; 61 of 63 |
| **Crop arm, fine-tuned** | **170 / 13 / 0**; 170 exact | **59 / 1 / 0**; 62 of 63 |
| Crop arm at R4 (0.6537) | 167 / 3 / 13 | 58 / 1 / 1 |
| PP-OCRv6 fine-tuned (S10, 3 seeds) | 179 / 2.3 / 1.7; 181.3 exact | 60 / 0 / 0; 63 of 63 |

Findings:

- **The photo arm learnt what it was trained for.** store-val's clean and
  small-print expiries all right (13, 7), sideways 5 / 2 / 0, dot-matrix
  2 / 1 / 0, the 4 `other-face` photos null; on real-val an mfg named where
  none is printed fell from 103 photos to 4.
- **The grammar changed nothing** on the fine-tuned model: 0 answers of
  199, confidences identical to the last digit. Decision 25 stays as
  written; the grammar now costs nothing (17.0 s a real-val photo against
  16.6 free) and guards nothing either.
- **The fine-tuned crop arm reads more and guesses more.** Exact text up
  on every suite, nones nearly gone (synth-val-v2 479 → 14), wrong reads
  up (196 → 514; nozzle rows 41 → 262, synth-val's dot-matrix 58 → 147).
- **It loses to both small readers on every public suite** (real-val 170
  exact against PP-OCRv6's 181.3 and the CRNN's 179.7, beyond real-val's
  3-crop noise; synth-val-v2 wrong 514 against 184 and 278) and ties them
  on the store (one wrong store-val crop, dot-matrix, the same crop the
  untrained arm misread, its confidence 0.698 above R4). **The autocorrect
  risk is worse than the plan put it:** of its 514 wrong reads on
  synth-val-v2, PP-OCRv6 fine-tuned reads 241 right, 166 wrong, 107 none;
  on real-val it reads 12 of the 13 right on every seed. The VLM misreads
  print the small reader gets, not only print nobody can read.
- **Decision 14's premise fails for the VLM.** Upside-down print makes no
  date for a CTC reader, so the parser picks the turn; the VLM writes a
  date from either turn, so its confidence picks, and the fine-tuned arm
  kept the upside-down read on 40 of real-val's 187 crops (untrained 15,
  PP-OCRv6 fine-tuned 1). With the right-way-up read alone (`turns.py`,
  an oracle) its wrong reads fall only 13 → 11 on real-val and 514 → 470
  on synth-val-v2: the turn costs a little, the reading is the cause.
  Decision 14 is unchanged; S12's crop arm reads with it as written.
- **Against the plan's expectations:** the photo arm's fine-tuned row came
  true (high, sideways up, dot-matrix middling, `other-face` clean); the
  crop arm's "about PP-OCRv6 fine-tuned on store-val" yes, "better on
  month words and rare formats" no (286 against 289.3), "more wrong reads
  on worn print" yes and everywhere. Decision 26's "upper bound" holds for
  the photo arm only: on crops the 21 MB reader is the better reader.
- **Cost:** 2.65 GB (Q8_0 1.83, projector 0.82) against 21 MB; a crop
  both ways 2.0 s on the laptop's CPU at 4 threads and 1.2 s on Metal
  (`crop-speed`, 40 reads each, the same 40 texts, confidences within
  0.034; the laptop's Q8_0 copy hashed equal to the cluster's) against
  PP-OCRv6's 20.9 ms; 4.8 s on 4 threads a server of `cn3`.
- **On the CPU, llama.cpp reads a photo slower than the HF model**: 16.9 s
  against 10.0 on 8 threads (S7: 7.1 against 5.3 on 24), a crop alike
  (1.4 s). Why wasn't looked into.
- **The laptop's CPU beats the cluster's per thread** for llama.cpp: 1.0 s
  a crop read on 4 threads against S7b's 1.31 s on 8 threads of `cn3`
  (the cluster runs ggml's `zen4` variant, AMX set aside, S1).
- **R3 after every pull:** `pull_cluster_results.sh` replaced the laptop's
  `m3-decisions.json` four times with the cluster's, which has no R3;
  `m3.decisions()` gave PP-OCRv6 fine-tuned each time and the laptop's file
  was put back from its copy taken before S11. S10's two `summarise.py`
  still exit 0.

**Departures, each with its reason:**

- **R4 is worked out for the two VLM arms only**, in `m3-vlm`'s README
  with `m3.threshold`, not written to `m3-decisions.json`: `m3.decisions()`
  leaves R4 to S12, where every reader's R4 is set together. The photo
  arm's `claimed` counted as wrong, as above. Whether S12's R4 reads the
  crop suites' reads (as here) or the pipeline's is left to S12.
- **The crop suites ran as one 16-CPU job** (4 servers of 4 threads),
  not split by suite: one submit slot under the QOS, and S7b's speed test
  showed more servers gain little (8 to 9%). A read's seconds are one
  server's own, 4 threads as in S7b, so the two arms' seconds compare.
- **The laptop timed the fine-tuned crop arm** (light: 40 reads a
  runtime), for the cost column; its records name `420d748` dirty (the
  experiment folder and the owner's M2 doc uncommitted).
- **Three experiment scripts beyond the slice's list**, in their own
  `feat:` commit `2ba7f86`: `summarise.py`, and two cluster-side checks
  printing counts only, `train_vs_gguf.py` (training's hint against the
  result on every photo) and `turns.py` (added after the rows showed the
  turned reads). The reading table lives in `m3-vlm`'s README with every
  reader; S10's two READMEs are unchanged.
- **`74165`'s log set to 600** on the cluster and the laptop: it prints
  S7's untrained store-val answers and was 664 (behind the 700 home folder
  on the cluster; a pull carries the mode to the laptop). The 17 older M3
  logs, `73948` to `74164`, were 664 on both too: set to 600 on both at
  the owner's word, after S11's commit.

**Settled by the owner on 2026-12-11, after S11's commit: R6 counts
right reads on store-val alone**, not over both sets together as S9 read
the rule (`m3.detector_threshold`); real-val still caps the wrong reads
(at most 2% of its photos), and store-val's cap (B's wrong reads) and the
tie rule stay. Why: the project is judged on store photos (v2), and M2b
chose its own detector threshold on store photos; counted together,
real-val's 158 photos would outweigh store-val's 34. Adding about 30 new
store photos to steady the count was offered and not taken: the threshold
is a coarse setting, the tie rule settles ties, and v2's labels come first.
No rule's numbers changed.

**Not checked:** either arm's spread (one seed each); the photo arm's
derived expiries (not split in its records: S12); why llama.cpp is slower
than HF on photos, and why the crop check's Q8_0 server peaked at 7.4 GiB
(S7b's at 8 threads 4.1); the one real-val photo whose expiry moved from
training to GGUF; the untrained crop arm on the laptop; store-val's pack
designs against the photo arm's training photos (S13's v2 splits by
design); the CTC readers' R4 and anything end to end (S12); store set v2
and ExpDate test (never opened).

### S12. End to end on validation · CPU job, then laptop

- `m3_cpu.sbatch e2e`: real-val and store-val photos through the
  pipeline with M2's stand-in detector: R4 per reader, R5, R6; the table
  of where photos were lost; every reader at R6's threshold, the VLM's
  crop arm among them (decision 23); the photo arm's answers beside them,
  free and constrained; **the understanding table** (table 2).
- B on v3-val's 5 photos (laptop, Scanify's venv: seconds), for R6's cap.
- **Again once M2b's detector is chosen**: R6 recorded for it.

**Commits:** `feat: m3 operating points`, `docs: m3 plan, S12's validation`

**Done 2026-12-14** (one session; the laptop, the cluster's login node and
eight CPU jobs on `cn1`: tests `74899`, smoke `74900`, the pipeline
`74901`, understanding `74905`; then, the sweep on to 0.9, `74906` to
`74908`; then understanding at the new R6, `74909`; no GPU job, nothing
retrained). The tables are in
[`experiments/m3-pipeline`](../experiments/m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation),
rebuilt from the run records by its `summarise.py`. The code: `2cd9a6e`
(`feat: m3 operating points`), then `227a09f` (a fix: `summarise.py` shows
a reader not swept at R6's threshold as not run, where it crashed) and
`20d812c` (`m3_cpu.sbatch e2e` takes `THRESHOLDS` and `DETECTORS`) and
`7c51fdb` (R6's new tie rule, `m3.detector_threshold`).

**The state, checked first:**

- The laptop at `13b6163`, equal to `origin/main`, the owner's
  `docs/m2-synthetic-generator.md` uncommitted and left alone. The
  cluster's checkout clean at `e3e1e6f` (pulled to `2cd9a6e` with no M3
  job running); `squeue --me` empty; 288.7 GB of the quota used.
- R3 PP-OCRv6 fine-tuned and R2 `all` (`m3.decisions()`); R6's reading
  the owner's of 2026-12-11 (`13b6163`). Every pull this session
  (`pull_cluster_results.sh`) replaced `m3-decisions.json` with the
  cluster's, without R3; `summarise.py --decide` gave PP-OCRv6 fine-tuned
  back each time.
- M2b done, its detector `n1280-ft-s0` at `threshold_store` 0.1641.
- `sacct` couldn't reach its database all day (`Connection refused` at
  16:46, `Unable to connect to database` at 18:38 and 20:09): no job's
  memory is known.

**Settled with the owner before the job (2026-12-14):**

- **Both detectors in one job.** The plan ran S12 with M2's stand-in and
  R6 again later with M2b's; M2b was done, so every reader went through
  the pipeline on both at once (`m3.DETECTORS`). R4 comes from the crop
  suites and serves both; R5 and R6 are worked out for each detector. The
  stand-in's go here, M2b's are the ones S13 uses.
- **R3's seed 0 decides R5 and R6** (`m3.R3_SEED`); seeds 1 and 2 are shown
  beside it, deciding nothing.

**Choices the plan left open, settled here:**

- **R4 reads the crop suites, not the pipeline** (`m3.r4`): each read's
  confidence on real-val's and store-val's hand-drawn boxes, as S11 did
  for the VLM. The rule names those two sets and known text; one threshold
  a configuration then serves both detectors. Smoke records and any
  pipeline record at another `min_score` are never read for a decision.
- **R5 and R6 in one order** (`m3.operating_points`), each needing the
  other's answer: R6 without the strip gives a base threshold, R5 judges
  the strip at that base on store-val, and R6 runs again on the version R5
  keeps.
- **A photo's outcome for R5 and R6** (`m3.photo_outcomes`): a printed or
  derived expiry right, wrong or none; on a photo with no expiry in frame
  (`other-face` among them) a claimed date wrong, else no outcome, still
  counted among real-val's photos for its cap.
- **B's store-val count** (`b_store_val.py`): M0's per-photo reads of
  v1-val (29 photos) and S12's of v3-val (5, run on the laptop in
  Scanify's venv: `20261214-182449-baseline-b-v3-val`), wrong reads plus
  claims: **2** (v1-val 20 / 2 / 3 and 0 of 4 claimed; v3-val 4 / 0 / 1).
  Scanify's checkout was at `3cecc12`, not M0's `9e05c00`: the diff between
  them adds each OCR line's box to the result, and leaves the lines read
  and the date parser as they were.
- **M2b's own threshold (0.1641) is swept with its detector**, beside
  0.01 to 0.5 (S8 left S12 free to pass others).
- **The understanding table runs at R6's threshold and R5's strip**, so
  only with M2b's detector: the stand-in has no R6. It runs on the cluster
  (it reads the owner-only rows) as a 1-CPU job.

**Findings** (the tables in the README):

- **R4** for all 17 configurations; S11's two VLM thresholds reproduced
  (crop arm 0.6537, photo arm 0.621). PP-OCRv6 fine-tuned gets 0 on every
  seed (every read kept); the CRNN runs 0 to 0.7412; PP-OCRv6 off the
  shelf 0.5114; the untrained crop arm 0.834; the untrained photo arm
  0.9667 (`score_vlm.py confidences` gave its constrained answers'
  confidences a record of their own).
- **With M2's stand-in, R5 and R6 are undecided**: store-val keeps 3 or 4
  wrong reads at every threshold, over B's 2 (real-val keeps within its
  cap from 0.02). It misses 9 to 18 of store-val's 29 printed expiries
  (0.01 to 0.5) and reads at most 18 right.
- **With M2b's detector, R6 is 0.4 and the strip goes.** It moved
  twice. Swept to the plan's 0.5, R6 was 0.5, **on the sweep's top edge**:
  store-val's right reads were 24 from 0.1 to 0.2 and 0.4 to 0.5 (23 at
  0.25 and 0.3), every threshold within both caps, and the tie went to the
  highest. **At the owner's word the sweep went on to 0.9** (R3's reader's
  three seeds in `74906`, then every reader again in `74907`): 0.6 and
  0.7 tie at 24 too, 0.8 reads 22 and 0.9 3, so R6 moved to 0.7 (store-val
  24 / 1 / 5, real-val 153 / 3 / 2). **Then the owner changed the tie
  rule** (below): R6 is 0.4. R3's reader there: store-val 24 / 0 / 6 (B
  24 / 2 / 4 on the same 34 photos), real-val 154 / 2 / 2. 0.4 and 0.6
  both read store-val 24 / 0 / 6; real-val breaks the tie (2 wrong
  against 3). Seeds 1 and 2 would give 0.4 and 0.1641.
- **The second sweep reproduced the first exactly**: every count at the
  first 11 thresholds came out the same in `74907` as in `74901`, for all
  15 readers on both sets, the VLM's crop arms among them.
- **Above 0.4, a higher threshold turns a manufacture date into a wrong
  expiry.** Each of R3's reader's wrong reads above 0.4 is one failure:
  the detector drops the expiry's box, and the rules take an earlier date
  as the expiry (`latest`), where at lower thresholds they had marked it
  a manufacture date and answered none. On store-val it is **one pack
  design**, four of whose photos are in store-val (its sideways photo at
  0.5, its small-print one from 0.7, a clean one at 0.8, each read as the
  same day two years before the expiry); on real-val one photo, from 0.5.
  So the evidence is one store design and one real-val photo. Which box
  takes the manufacture date's role with it isn't recorded.
- **The owner's tie rule (2026-12-14, before store set v2 was opened):**
  a tie in right reads on store-val goes to fewer wrong reads on
  store-val, then on real-val, then to the higher threshold. The plan's
  bar already put wrong reads first ("B's wrong-read rate first and its
  right reads second"); the first tie rule's reason was fewer boxes to
  read. It was changed after the sweep's counts were seen, on validation
  only; R6's caps and its reading (store-val's right reads first) are
  unchanged. The owner was told "four photos" before agreeing; that they
  are one store design and one real-val photo was found after, and
  reported to them.
- **The threshold trades the detector's losses for the rules'.** With
  M2b, up to 0.1641 every printed expiry on store-val is found and some
  are lost to the roles (9 at 0.01, 4 at 0.1641); higher up the roles lose
  fewer (none from 0.5) and the detector misses more (3 at 0.4, 5 from
  0.5 to 0.7).
  Low-scoring boxes pull the rules to another date or a veto.
- **The strip changes no count** with either detector, at any threshold,
  on either set. Real-val has no derived expiry and store-val one, on
  which the strip never gets a manufacture date to start from (from 0.5
  up no read holds a date; up to 0.4 the only date has no role and lies
  before the photo's month, and the one or two strips read, one at 0.4,
  give no expiry). R5's evidence is
  that one photo; the S8 estimate (7 of 8 derived training phrases) is
  untested on validation.
- **Readers at R6 (0.4)**: PP-OCRv6 reads store-val alike, every seed and
  off the shelf (24 / 0 / 5 printed), the CRNN 20 to 24 right with 1 to 3
  wrong; on real-val PP-OCRv6 fine-tuned 154 / 1 / 2 (seeds 0, 1), the
  CRNN 147 to 152 right with 2 to 6 wrong. The VLM's crop arm, fine-tuned:
  real-val 142 / 5 / 10, store-val 24 / 0 / 5, at 7.3 s a store-val photo
  against PP-OCRv6's 0.67 s.
- **Understanding (table 2), fine-tuned** (`74909` at 0.4): store-val
  printed both 21, only the pipeline 3, only the photo arm 4 (3 missed by
  the detector, 1 lost to the roles), neither 1; at 0.5 and 0.7 the same
  counts, the photo arm's 4 all detector misses. The photo arm alone at
  its R4 reads store-val 26 / 0 / 4, the derived expiry among them: more
  than the pipeline's 24 / 0 / 6, from the model that can't ship
  (decision 26).
- **Every reader and both photo arms claim a date on real-val's one photo
  with no expiry in frame**; not looked into.
- **Cost** (job `74901`, 16 CPUs of `cn1`, the VLM as 4 llama-servers of
  4 threads): 1 h 29 min in all, the stand-in 38 min and M2b 50. A
  detector pass and the 13 CTC readers took 16 to 17 minutes on real-val's
  158 photos and 3 to 4 on store-val's 34. Each VLM crop arm took 7.3 to
  7.7 minutes on real-val with the stand-in and 9.8 to 10.5 with M2b; on
  store-val, 1.9 to 2.0 and 4.3 to 4.7. The plan's budget said under an
  hour for one detector; it took 38 and 50 minutes. The second sweep:
  R3's reader's three seeds in 3 min 20 s (`74906`), every reader with
  M2b in 50 minutes (`74907`, 16 CPUs of `cn1`, each pass within 10 s of
  `74901`'s), the understanding table under a second (`74905`,
  `74908`, `74909`). The smoke (`74900`, 5 photos a set, both
  detectors, every reader) took 10 minutes and set the job's size. The
  tests of S12's files: 191 passed, 1 skipped in 2 min 28 s on 4 CPUs
  (`74899`), run as a job because `mn1` SIGKILLed pytest three times
  (exit 137, no memory limit near). Every per-photo row stayed owner-only
  (0 entries open to others).

**Departures, each with its reason:**

- **Both detectors in S12, not M2b's later** (the owner's choice, above).
- **The sweep went on to 0.9 with M2b's detector** (the owner's word,
  after R6 first sat on 0.5, the top of S8's `THRESHOLDS`; S8 left S12
  free to pass others). R6 moved from 0.5 to 0.7. `THRESHOLDS` in
  `score_pipeline.py` stays as S8 set it: the extra thresholds are passed
  to the job.
- **R6's tie rule changed** (the owner's word, after the sweep's counts
  were seen, before store set v2 was opened): fewer wrong reads first, so
  R6 moved from 0.7 to 0.4. Its caps and reading are unchanged.
- **Two scripts beyond the slice's list**, in `2cd9a6e`: `b_store_val.py`
  (B's cap from the per-photo rows, on the laptop where they live) and
  `understanding.py` (cluster-side, it reads owner-only rows).
- **Table 1's R4 columns** (the reading table, `m3-vlm`'s README) aren't
  filled: S12's README gives every configuration at R4 on real-val's and
  store-val's crops, and the full table is S14's report.

**Not checked:** thresholds between 0.3 and 0.5 (the sweep's step there
is 0.1); which box takes a manufacture date's role with it at higher
thresholds;
which low-scoring boxes (keyword or date) pull the rules away below 0.5;
real-val's one photo every reader claims a date on; why the VLM's crop
arm took longer with M2b's boxes; the strip on more than one derived
expiry; the pipeline against B tag by tag; the jobs' memory (`sacct`
down); store set v2 and ExpDate test (never opened).

### S13. The final test · laptop (v2), CPU job (ExpDate test) · once

As [The final test](#the-final-test). First, on an idle laptop, one
v2-sized photo through each VLM pass on Metal: its time sets the v2 pass's
budget before the pass starts. **Commits:** `docs: m3 plan, S13's test`

### S14. Report · laptop

`m3_report.py`, `results/m3_reader.md` (with both reading-against-
understanding tables), the experiments' READMEs, the README section,
CLAUDE.md (owner's OK). **Commits:**
`feat: m3 report from the run records`, `docs: m3 results in the readme`

---

## Order and sessions

```
S1 ─► GPU job(s) held, environments
S2 ─► [CPU: crop experiment] ─► R1: padding, turning
S3 ─► [CPU: crop shards] ◄── gen-v2 (M2b S9's job)
S4 (owner) ─► store text frozen ─► [CPU: store pile]
S5 CRNN ──────┐
S6 PP-OCRv6 ──┤
S7 VLM photos ┼─► S9 chain ─► release ─► [GPU: CRNN x9, PP-OCRv6 x3, VLM x2 arms] ─► S10, S11
S7b VLM crops ┘   └─► [CPU: the crop arm's untrained rows, the photo arm constrained]
S8 pipeline (after S4)                              S12 [CPU: end to end] ◄── M2b's detector
                                                    S13 [laptop v2, CPU ExpDate test] ─► S14
```

| Session | Slices | Ends with |
|---|---|---|
| 1 | S1 | the GPU job held, the environments ready |
| 2 | S2 | the crop experiment read, R1 recorded |
| 3 | S3 | the crop shards checked |
| 4 | S4 (with the owner) | store text frozen, the store pile |
| 5 | S5 | the CRNN smoke passed |
| 6 | S6 | PP-OCRv6's route proved |
| 7 | S7 | the GGUF path proved, the untrained VLM scored |
| 7b | S7b | the crop arm's code and untrained rows; the photo arm constrained |
| 8 | S8 | the pipeline on training photos |
| 9 | S9 | the GPU job released |
| 10 | S10, S11 | R2, R3, the VLM |
| 11 | S12 | operating points |
| 12 | S13, S14 | M3's results |

S2 to S8 (S7b among them) run while the GPU job waits. S8 needs only S4.
S12's second pass and S13 wait for M2b's detector.

## Compute budget

| GPU work | Runs | Each | GPU hours |
|---|---:|---|---:|
| CRNN smoke | 1 | 5 min | 0.1 |
| CRNN, 3 arms × 3 seeds | 9 | about 0.6 h (10M crops; the loader the limit) | 5.4 |
| PP-OCRv6 fine-tune | 3 | about 0.5 h | 1.5 |
| VLM smoke and fine-tune | 2 | 0.2 h; about 3 h (25,000 examples, about 700 tokens each) | 3.2 |
| VLM crop arm: smoke and fine-tune (decision 23) | 2 | 0.2 h; about 1 to 3 h (100,000 crops, about 13 million tokens; checkpoints every 20%, batched) | 2.5 |
| scoring (crop suites on the job's CPUs, VLM validation on the GPU) | 14 | 3-10 min | 1 |
| **total** | | | **about 14, under one 3-day job** |

| CPU work (`short`) | Estimate |
|---|---|
| S2 crop experiment, about 7,000 reads | minutes |
| S3 crops, about 700,000 | under an hour (took 6 minutes) |
| S5 visibility measure, about 694,000 training crops | minutes (every pile's 699,398: 1 min 49 s) |
| S7 VLM set (25,000 images) and GGUF checks | under an hour (S7: six jobs, 1 h 5 min in all) |
| S7b the untrained crop arm on S2's crops (about 800 reads) and every suite (about 10,600); the photo arm constrained (199 photos) | sized from its 100-read smoke; hours, split by suite |
| S11 VLM photos through GGUF, 199 photos, free and constrained | about an hour (S7: 27 minutes a pass) |
| S11 the fine-tuned crop arm on every suite | as S7b's suites |
| S12 end to end, 199 photos, every reader | under an hour (S12: 192 photos, both detectors, 1 h 29 min on 16 CPUs: 38 and 50 minutes a detector) |
| S13 ExpDate test, 665 photos (pipeline and VLM) | about 2 hours |

**Laptop:** S13's v2 pass, about 15 minutes for the CTC readers; the VLM's
passes (the photo arm free and constrained, the crop arm in the pipeline)
far longer on Metal (S7: 26 to 31 s a v2-sized photo, the laptop
swapping), so S13 times them first; S10's milliseconds a crop, seconds.
Nothing else heavy.

**Storage** on the cluster: crops about 4 GB, the VLM set about 3 GB, two
merged VLMs 4.5 GB each and their Q8_0 files 1.8 GB each beside one 0.8 GB
projector, CTC checkpoints under 0.3 GB: about 22 GB of 950.

**Optimisations, fixed now:**

- Crops cut once into LMDB, padding taken from the margin at load time:
  no file per crop, no re-cut for a new padding.
- Batches by width; bf16 on the CRNN's convolutions; pinned, persistent
  loader workers.
- The detector run once per photo at 0.001, so R6's threshold sweep only
  filters; every box read once per reader.
- Two reads per crop for orientation, not four (wide or tall decides).
- The VLM: visual tokens capped at about 1,875, LoRA with gradient
  checkpointing, ExpDate photos at their own size; one projector file for
  every model (decision 24); the crop arm's checkpoint reads batched on
  the GPU, its CPU suites split by suite across jobs.
- Scoring through ONNX Runtime and llama.cpp on CPUs; GPU time only for
  training and the VLM's HF validation.
- B's v1-val numbers from M0's records, not re-run.

## Files at the end of M3

```
docs/              m3-date-reader.md; datasets.md gains the PP-OCRv6 and Qwen files
src/bestbefore/    m3.py, m3_results.py, reader/ (charset, crops, shards, piles, data, ctc,
                   metrics, crnn, train, ppocr, onnx_run, parse, roles, pipeline, vlm);
                   changed: store.py, store_train.py, sets.py
scripts/           export_store_text.py, crop_experiment.py, make_crops.py, crop_sheet.py,
                   propose_store_text.py, import_store_text.py, train_reader.py,
                   export_reader.py, score_reader.py, make_vlm_set.py, train_vlm.py,
                   vlm_gguf.sh, score_vlm.py, score_pipeline.py, m3_chain.py, m3_report.py;
                   changed: run_baseline.py, pull_cluster_results.sh
slurm/             m3_gpu.sbatch, m3_chain.sh, m3_cpu.sbatch
experiments/       m3-crop-reading/, m3-crnn-data/, m3-ppocrv6/, m3-vlm/, m3-pipeline/
tests/             the files under Code layout
results/           m3_reader.md (committed; runs/ is not)
```

## Risks

- **The detector holds the reader back.** If M2b doesn't lift store
  recall, no reader beats B end to end. The reader-alone tables and the
  table of where photos were lost show it plainly.
- **Store crops are few** (167 to train on, 62 to choose with). The band,
  the public suites for checkpoints, seeds, and choices only where the
  numbers can carry them.
- **Generated print looks pasted** (M2's lesson: synth-val high, the store
  flat). store-val judges; crop sheets are looked at.
- **PP-OCRv6's fine-tuning route.** Proved in S6 before any GPU time.
- **The fine-tuned VLM may not convert to GGUF.** Proved on the untrained
  model in S7; the fallback is the owner's choice, written before v2. S7's
  CPU smoke also converted a trained adapter, merged: exactly the 196
  tensors LoRA trains moved, and its GGUF wrote its HF model's text on 4 of
  4 photos.
- **The VLM invents dates** on photos without one. Negatives in training;
  `other-face` reported apart. S7: the untrained model gave an mfg date on
  3 of store-val's 4 `other-face` photos.
- **Misread digits** (`8`/`3`/`6`/`0`, `1`/`7`) make wrong dates. The
  least-sure-character confidence and R4's cap; a date grammar in the
  decoder is in Later.
- **ExpDate targets for the VLM come from a rule**, which may disagree with
  ExpDate's convention. Measured once on ExpDate test's marks.
- **Typos in the store text.** The import checks every expiry and mfg text
  against its frozen value.
- **A photo without EXIF** has no month: the plausibility check is off for
  it, counted.
- **Leaks.** v2 never leaves the laptop; ExpDate test is cut only at S13;
  Date-Real and Components unused; v1-val and v3-val never trained on;
  v2 split by design seen or unseen.
- **The queue and the 5-job cap.** S1's rule leaves a slot for CPU jobs,
  which are short.
- **Laptop heat.** Only v2's 15-minute pass runs there. S7 measured the
  VLM on Metal at 26 to 31 s for a v2-sized photo with the laptop swapping:
  the VLM's two v2 passes alone could take an hour and a half there. S13
  times one photo on an idle laptop first.
- **One seed a VLM arm.** Its spread is unknown; said beside every VLM
  number.
- **The VLM autocorrects.** A language model reading a worn or broken digit
  can write a plausible one, which the parser can't catch (why TrOCR was
  dropped, decision 1). Wrong reads by synth-val-v2's strata for every
  reader, R4's threshold, and the crop arm's wrong reads set against
  PP-OCRv6's in S11.
- **The VLM's crop scoring is slow on CPUs.** About 10,600 reads a model
  across the suites. S7b measures seconds a read first and splits the jobs
  by suite; `short` was nearly full on 2026-11-30 (8 CPUs started where 24
  waited a week), so the jobs ask for what the queue gives.
- **The grammar turns some nones into wrong reads** (decision 25: 2 of
  S7's store-val answers would). Both rows reported; R4 on the constrained
  one.

## Later

- **S5's visibility cut-off for the VLM's generated panels**: S7 cut
  panels round gen-v2 blocks without it; a panel whose dates' crops fall
  under `m3.VISIBLE_MIN` (0.17% of gen's crops) teaches the VLM to answer
  dates it can't see.
- **A date grammar in decoding**: beam search over CTC's outputs kept to
  date-shaped strings, if wrong reads are mostly impossible dates.
- **Distillation**: the fine-tuned VLM labels unlabelled store photos
  (pseudo-labels) to train the small reader; never v2.
- **A 4-way orientation classifier**, if reading both ways costs too much
  on the phone or misjudges.
- **A learned role model** (positions of dates and keywords), if the veto
  rule loses expiries.
- **A date's frame for the VLM's crop arm from elsewhere** (S8): the turn a
  CTC reader keeps, or the turn most of the photo's dates take, if S12
  finds the crop arm's own turn (it reads turned text as printed) leads
  `beside()` to wrong roles.
- **Label columns half a line off their dates** (S8's drawings): a role by
  alignment across the line before the gap, if detector boxes show the
  ties and near-ties hand-drawn boxes do.
- **Oriented boxes from the detector**, and tiled reading of small print.
- **The VLM on detector panels**: a crop round a detected date with its
  keywords around it, between the crop arm and the photo arm (the VLM on
  detector crops moved into M3 as decision 23). **One adapter for both VLM
  arms**, trained on both tasks (decision 24 keeps two). **Qwen3-VL-4B or
  8B**, if 2B shows promise.
- **PP-OCRv6 tiny and medium**, a size sweep for M5.
- **PP-OCRv6 trained over every padded frame**, as PaddleOCR trains it: S6's
  smoke dropped 2.5% of its crops from the loss, stacked or wrapped text too
  long for its own frames (a frame every 8 px), all of which fit over the
  320 px padding. Decoding would still read a crop's own frames only.
- **The store share swept** (0.5% fixed now), and gen50k against gen-v2 for
  reading.
- **Date-Synth and Components**, if the CRNN lacks variety and the leak can
  be ruled out.
- **TrOCR**, only to answer a question the CTC readers can't.
- **Frame voting** (M6): a date accepted once several frames agree.
- **int8 quantisation** of the reader (M5).
- **The generator's ink check after its camera** (gen-v3, if ever made):
  S3 found blocks that pass the check and are then buried by camera noise
  and blur. S5's visibility filter handles it for M3's crops.
- **Piles copied to a node's own disk** for training, if reading LMDB on
  Lustre holds S5's loader back (S5: 14,000 crops a second cold on
  `cn4`, 16 workers: no need yet).
- **bf16 training on CPU nodes**: which oneDNN kernel or process state
  gives S5's NaN (`cnn.18.weight`'s gradient on `cn1`), only if CPU training
  in bf16 is ever wanted; meanwhile CPU smokes run as `smoke-crnn fp32`.
- **More shelf-life phrases from the store**, if S8 or S12 shows the
  reader failing on them: every training photo read whole for a phrase
  S4's search could miss (none beside a boxed `due` keyword, missed by
  OCR), as a new version of the store text (S4's record).
