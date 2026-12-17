# M4: The readability checker

Planned 2026-12-17, after a research report the same day
(`reports/M4 readability checker decision.md`, its notes in
`research_notes/`; neither is in git) and the owner's yes to the rebuilt
M4 it recommends. Status: **planned**. M4 starts once M3 (S13, S14) and
M2c (S4, S5) are done: its labels come from M3's final reader, and its
phone work joins M2c's app. The learnings guide (`learnings/m4.md`) is
written separately, later, as for M2 and M3.

**Goal.** A live readability gate. On the phone's preview, for each date
box the detector finds, it says whether M3's reader will read the box
right, so staff see "ready", or why not, before they take the photo. The
gate is chosen among four candidates by rules written before any run. It
is judged on real phone frames of packs whose dates are known, with wrong
reads kept apart from no reads:

| Candidate | What it is | Why it is in |
|---|---|---|
| **The bar**: the reader's own confidence | M3's reader on the box, scored by its least-sure character or its least top-2 margin (R4) | the labels are this reader's, and the literature finds a model's own confidence hard to beat |
| **Arm 1**: free signals | a logistic regression on what the loop already has: box height, detector score, sharpness and visibility inside the box, contrast, brightness, glare, motion | if it is enough, the gate costs nothing and explains itself |
| **Arm 2**: MobileNetV4-Conv-S | a small CNN on the box's crop, trained on damaged crops the reader labelled | the main learned checker: the best published Android speed, plain operators |
| **Arm 3**: PP-LCNet x0.5 | the same, smaller | how small a learned checker can go |

Beside them, deciding nothing: Scanify's whole-frame blur score, and,
if they install, two generic image-quality models (BRISQUE, TOPIQ-NR).

**Done when.** `results/m4_checker.md` reports, from the run records
alone:

- **the bar on M3's crop suites** (S1): how well the reader's own
  confidence tells its wrong reads from its right ones, score by score;
- **where the reader breaks** (S2): its right, wrong and no reads along
  each damage ladder, on real print (real-val, store-val) and on
  generated print it has and hasn't seen;
- **what fails on live frames** (S4): the clip set's calibration packs,
  right, wrong, none and no date by condition, print kind and box height;
- **the learned checkers** (S7): the volume curve, validation, and
  whether each score falls as damage rises on real crops;
- **the choice** (S8): every candidate on the calibration packs, and R4
  to R6 and H as recorded;
- **on the phone** (S9): ms a box for each candidate on the OnePlus 13,
  the browser's scores against Python's, the live loop's rate with the
  gate in it;
- **the final test, once** (S10): every candidate on the test packs at
  its R5 threshold. For the shipped gate: wrong reads among accepted
  frames with bounds by clip and by pack, error-versus-discard curves and
  false alarms, by condition, print kind and design seen or unseen. Then
  the shipped gate on store set v2.

And the shipped gate runs in the live app, colouring date boxes and
giving one hint.

---

## Why M4 changed

CLAUDE.md's M4 was written before any measurement: make millions of
damaged copies, label each by whether the reader still reads it, train a
small classifier, and judge it by AUROC on held-out copies, SmartDoc-QA
and SPAQ. Six milestones of measurement since then reshape it. The
research report gives the full case. The facts that decide the plan
follow.

### The reader rarely fails on store print

- **M3's reader** (PP-OCRv6 small, fine-tuned, seed 0) reads store-val's
  63 date crops 60 right, 0 wrong, 0 none; the other 3 hold no date. It is
  perfect in every tag: clean 26, dot-matrix 6, sideways 13, small print 14,
  `other-face` 1 (`experiments/m3-ppocrv6`).
- **End to end** at M3's R6 (0.4) with M2b's detector, store-val reads
  24 / 0 / 6 against baseline B's 24 / 2 / 4. None of the 6 was lost at
  the reader: 3 at the detector, 2 at the roles, 1 a derived expiry
  (`experiments/m3-pipeline`).
- **M3's R4**, the confidence under which a read is dropped, is 0 on every
  seed. On real-val and store-val, dropping no read already kept wrong
  reads within the cap.
- **Its wrong reads are on generated print**: synth-val-v2 2,088.7 /
  184 / 127.3 of 2,400 (three seeds' mean; most in nozzle rows and worn
  print), synth-val 1,877 / 135.3 / 87.7 of 2,100. So the bar can be
  measured now, on about 320 wrong reads (S1), before any new data.

### What does fail

- **Print size.** M1 found numeric expiries 87% of the time at 2.5% of
  the photo's long side or more, and 12% under 1.5%
  (`experiments/m1-store-misses`). M2b found the store dates its detector
  doubted half the size of those it kept (31.5 against 68 px) and no
  fainter (contrast 106.2 against 103.8) (`experiments/m2b-store-look`).
- **The detector on unseen designs.** On store set v2 it keeps 65 of 68
  expiries. Its misses are small print and a sideways date, on designs it
  never saw (M2b).
- **The wrong face.** `other-face`: 12 of v1's 99 photos, 24 of v2's 99.
- **Not capture damage, on the stills.** No photo in store sets v1 to v3
  is tagged blurred, glared, dim or compressed. v2 holds one expiry a
  person can't read.

### Live frames are another population

- The store sets are **stills that staff chose to take**. The live loop
  sees every frame. M2c's 60-second scan gated 21% of frames as moving.
  On a still pack, the number of date boxes changed between 35% of
  consecutive detections (M2c S3).
- **Nothing has measured live reading**: live frames carry no labels
  (M2c's risks). The clip set (decision 7) is the project's first
  labelled live data.
- The stillness gate decides only when the detector runs; it is no
  readability signal (M2c). Scanify's whole-frame blur score measured
  detail, not focus (CLAUDE.md).

So a gate is still needed for the live promise. *Which* gate (the
reader's own confidence, free signals or a small CNN) has never been
tested. Only labelled live frames can answer that.

### What the research adds

- **A model's own confidence is hard to beat** for spotting its errors:
  "None of the evaluated methods … beats the simple Maximum Softmax
  Response baseline" (Jaeger et al., ICLR 2023). For CTC readers, how the
  score is built decides it. The path's probability was near chance as a
  misread detector (AUC 0.46 to 0.54), a ratio of the top two hypotheses
  0.91 to 0.99 (Mor & Wolf, 2018).
- **Readability belongs to its reader.** The same 12 features correlated
  0.785 with OCR accuracy under PaddleOCR's labels and 0.914 under
  Keras-OCR's, then 0.39 on a new phone set (Frontiers in Signal
  Processing, 2026).
- **Simple synthetic damage misses real captures.** Gaussian in place of
  Poisson–Gaussian noise cost 1.7 dB on real noise (Brooks et al., 2019).
  Text super-resolution trained on bicubic shrinking lost 9 to 14
  recognition points against real low-resolution text (TextZoom). A fully
  shuffled chain makes "degradation cases that rarely happen in
  real-world scenarios" (BSRGAN).
- **Quality is judged by error against discard.** Biometrics plots the
  error on what is kept against the share thrown away (ISO/IEC 29794-1;
  Schlett et al., 2023).
- **Few samples bound little.** Accepted samples with none wrong bound
  the wrong-read rate at 2.98% for 99 of them (one-sided 95%,
  Clopper–Pearson). Claiming 1% needs 299 independent ones.
- **Small models on phones.** MobileNetV4-Conv-S runs in 2.4 ms on a
  Pixel 6's CPU (int8), FastViT-T8 in 49.3. Its timm weights are
  Apache-2.0 and it uses only convolutions, ReLU and BatchNorm. PP-LCNet
  is the family of PaddleOCR's text-line classifier. int8 on WebAssembly
  made M2c's detector 13% slower (M2c S4).

### Doc lines this plan departs from

| Doc | Says | This plan |
|---|---|---|
| CLAUDE.md, M4's row and metric | millions of damaged copies; AUROC on held-out copies; SmartDoc-QA and SPAQ | crops, 300,000 (1,000,000 only if R3 asks); real clips judge, by error against discard; AUROC on copies a sanity check only (decisions 1, 11, 14) |
| CLAUDE.md, goal 2 | a checker that "learns what actually makes reading fail" | the reader's own confidence is a candidate; a learned checker earns its place by R6 (decision 12) |
| CLAUDE.md, data | SmartDoc-QA's "authors say it is not for training OCR"; 4,260 photos | its Zenodo record is CC BY 4.0 with no such clause, and the remark seems to be the Brno Mobile OCR paper's; recent papers use 2,130 photos after cleaning. Read against the paper before CLAUDE.md changes (S11); SmartDoc-QA goes to Later (decision 15) |
| CLAUDE.md, data | SPAQ tests whether the checker "responds to focus" | SPAQ rates natural scenes' overall quality, and its page states no licence: dropped. Damage ladders over real crops test focus on text (decision 15) |
| `synth/camera.py`, M2's plan | M4 "can reuse this module with a stronger CameraSpec" | M4 has its own damage chain; `camera.py` stays M2's (decision 9) |
| M2c, decision 3 | the checker "takes the detector's place in the same loop" | it runs after the detector, on its boxes (decision 6) |

---

## How the gate reads a frame

```
camera frame, 1920 × 1080 asked (M2c)
  │ every other frame
  ▼
stillness gate (M2c, T 4.42): moving ─► "hold still", no detection
  │ still for 150 ms
  ▼
detector (M2b's, WebGPU, its worker): date and keyword boxes
  │ no date box at ≥ BOX_MIN (0.4) ─► "turn the pack"
  ▼
each date box ≥ 0.4, cut from the frame at 1,600 px on its long side
(M3's input) at R1's padding (M3's), its long side horizontal
  ▼
the gate (WebAssembly, the same worker): a score a box
  the bar: M3's reader, both turns (M3 decision 14), its score by R4
  Arm 1: the box's free signals     Arm 2, Arm 3: a CNN on the crop
  ▼
the frame's score: its lowest box's
  ≥ R5's threshold ─► "ready": date boxes green
  below ─► amber, and one hint from Arm 1's features (H): move closer,
           move back, hold still, more light, tilt away from the light,
           try another angle
```

Offline, the same frame through M3's pipeline gives the label: the expiry
it reads, right, wrong or none against the pack's.

**Why the lowest box.** M3's rules answer with the latest printed date,
unless a role says it is a manufacture date (M3, decision 11). So a
misread manufacture date can become the answer. An unread expiry can
leave a manufacture date as the latest one. A frame is only safe when
every date on it is read, so the gate scores the worst box. A frame with
one clear expiry and a blurred batch date is then rejected. That is a
false alarm, and it is counted (decision 4).

---

## What we expect (written before any run)

Guesses, to be checked:

| Measure | Expect |
|---|---|
| the bar on M3's suites (S1), AUROC of right against wrong, synth-val-v2 | least-sure character about 0.80, top-2 margin about 0.85, the path's probability lower; the real suites hold too few wrong reads to tell |
| the ladders (S2): where real-val's right reads fall under half | box height about 10 px; defocus radius about 0.12 of it; shake about 0.4 of it; light cut to about 8% with its noise; glare once the band saturates the digits; JPEG only under quality 40 |
| seen against unseen generated crops at equal damage (S2) | the seen read better by 3 to 10 points near the break |
| labels that flip between re-renders at the break (S2) | about a third |
| calibration frames read right, still frames (S4) | steady 90% or more, angle 70 to 85%, glare 50 to 70%, dim 40 to 70%, far 30 to 60%, near 20 to 50%; shake mostly gated as moving; other-face: no date box on most frames |
| wrong reads among frames with an answer (S4) | 1 to 3%, most in far and dim, a few from the roles |
| the volume curve (S7) | 100,000 within a point of 300,000; 1,000,000 never made |
| Arm 2 on held-out generated crops (S7) | AUROC 0.95 or more (a sanity check) |
| right frames kept at the caps, calibration (S8) | the bar 80 to 90%, Arm 2 70 to 85%, Arm 3 65 to 80%, Arm 1 60 to 80%; the references about what rejecting at random keeps |
| R6 | the bar or Arm 1; a CNN only if it keeps clearly more than Arm 1 |
| hints that match the scripted condition (S8) | far and shake 80% or more; near, dim and glare about half |
| ms a box on the OnePlus 13, WebAssembly, float32 (S9) | Arm 1 under 1, Arm 3 3 to 8, Arm 2 5 to 15, the reader at both turns 40 to 100 |
| test packs, the shipped gate (S10) | wrong among accepted frames 0 to 1%; bounds about 1.5% by clip and 10% by pack |
| store set v2 (S10) | 5 to 15% of readable expiries rejected; no wrong read accepted |

If no candidate keeps more right frames than rejecting at random would,
the clip set shows where each one fails. A gate that can meet R5's caps
only by rejecting every frame keeps no right frames, so it loses R6.

---

## What we start from

| Fact | Where it comes from | What it means for M4 |
|---|---|---|
| M3's reader: PP-OCRv6 small fine-tuned, seed 0 (`m3.R3_SEED`); M3's R4 0; M3's R6 0.4 with M2b's detector `n1280-ft-s0`; M3's R5 strip off | M3 S10, S12 | the reader whose failures M4 predicts; every label carries its file's hash |
| Its reads: store-val 60 / 0 / 0; synth-val-v2 2,088.7 / 184 / 127.3; synth-val 1,877 / 135.3 / 87.7; store-train 135.3 / 1.3 / 1.3 | `experiments/m3-ppocrv6` | the bar is measurable on generated print now (S1); real wrong reads are rare |
| M3's confidence is a read's least-sure character (`ctc.Read.confidence`); no other score was ever kept | `reader/ctc.py` | S1 adds the top-2 margin, the mean and the path's log-probability |
| The reader's training augmentation: shrink to 35 to 100% (p 0.4), Gaussian blur σ 0.3 to 1.5 (p 0.3), JPEG 25 to 90 (p 0.4) | `reader/data.py`, `Augment` | the ladders reach past it, or every copy reads right |
| The reader: 4.2 ms a crop on 24 threads of `cn6`, 20.9 ms on the laptop's 4; about 1.0 billion multiply-adds a read | CLAUDE.md, M3 S10 | labelling a million crops at both turns is about 2.3 hours of a 24-CPU job |
| M3 reads a photo upright at ≤ 1,600 px, each date box at R1's padding, at two turns; the read holding a date wins, then the more confident | M3, decisions 3 and 14 | clip frames go through the same path; the gate's crops are cut the same way |
| Store set v2: 99 photos, 74 with an expiry (8 derived), 24 `other-face`, 1 unreadable; scored once by M2b and once by M3 | `results/store_test_set_v2.md` | M4 scores it once too (S10), on the laptop |
| No store photo is tagged for blur, glare, light or compression | store test sets | store stills can't test a capture gate; the clip set can |
| Live: the OnePlus 13 detects at 239 ms on WebGPU (fp16-split32) and 710 ms on WebAssembly (float32, 4 threads); 4 detections a second while still; T 4.42 on every other frame; int8 13% slower on WebAssembly | M2c S3, S4 | the gate runs on WebAssembly beside WebGPU's detector, in float32 |
| The app: React, the detector in a worker, records posted to the laptop's API behind a key; store photos never reach the phone | M2c | the Record page and the gate join it; benches use public crops |
| M3's crop piles: 699,398 crops; gen-v2's 200,000 photos (set seed 4) all in the reader's training; set seeds 1 to 6 taken | M3 S3; `synth/spec.py` `SET_SEEDS` | fresh photos for M4 at set seeds 7 and 8: gen-v2's distribution, never seen |
| The generator: 171 ms a gen-v2 photo a worker on the cluster | M2b S9's job | 52,500 photos in about 10 minutes on 16 CPUs |
| The laptop's venv has no timm, scikit-learn or SciPy (checked 2026-12-17); ONNX Runtime 1.31.1 everywhere | `pip` | the `check` extra adds timm only; the logistic regression and the bound are written here |
| The cluster only from campus; 2 running and 5 submitted jobs per user, CPU ones included; `short` 6 h, at times full for 24 CPUs | CLAUDE.md | jobs ask 8 to 16 CPUs where they can; cluster slices on campus days; no GPU at all |
| The laptop (8 GB) overheats on long CPU runs | CLAUDE.md | analysis on the laptop; v2's pass the one heavy local run |

---

## Decisions

Each comes with its reason. **(new)** marks a choice not written down
before; **(changes X)** a departure from an earlier decision.

1. **(changes CLAUDE.md's M4 row) A live gate judged on real phone
   frames**, not a classifier judged on synthetic copies. The research
   (2026-12-17) found the planned label had almost nothing left to predict
   on store stills. Synthetic copies would flatter any checker that learns
   its own generator. The owner chose the rebuilt M4 the same day.
2. **(new) M4 waits for M3's S13 and S14 and M2c's S4 and S5.** The labels need M3's final reader. The Record
   page and the gate join M2c's app, still being changed. Nothing in M4
   touches store set v2 before S10.
3. **(new) The gate belongs to one reader**: M3's reader at seed 0, at
   M3's operating point (M2b's detector at M3's R6 0.4, M3's R4 0, the
   strip off).
   Every label carries the reader's ONNX file's SHA-256, `PARSE_SHA256`
   and ONNX Runtime's version. A new reader (M5's int8, say) means new
   labels, never old ones reused.
4. **(new) Scores a box, verdicts a frame.** Each date box at or above
   BOX_MIN gets a score. A frame's score is its lowest box's (why: under
   [How the gate reads a frame](#how-the-gate-reads-a-frame)). A frame
   with no date box is rejected by every candidate alike ("turn the
   pack").
5. **(new) Three outcomes, never two**: right, wrong, none, as in every
   milestone since M0. Training weighs a wrong read 4 times a none
   (`WRONG_WEIGHT`, fixed, not tuned). The rules cap wrong reads among
   accepted frames at 1% and no reads at 10%. A wrong date can mark a
   batch as expired; a no read costs a retake.
6. **(changes M2c's decision 3) The gate runs after the detector, on its
   boxes**, in the same worker, beside it in the loop and never in its
   place. A whole frame squeezed to a CNN's input shrinks print about 5.7
   times. Whole-image sharpness was the weakest signal in the research.
7. **(new) The clip set**: at least 60 of the owner's own packs (not
   filmed in the retailer's stores), each filmed through the app in 8
   scripted conditions, 5 frames a second. Every frame is labelled by the
   reader, with no hand labelling. It is the first labelled live data,
   and the test that judges the gate. MIDV-500's protocol for ID
   documents is the model.
8. **(new) Calibration packs choose, test packs judge.** The split is by
   pack, half and half, stratified by print kind (seed 0), drawn before
   any frame is scored. Calibration packs fit Arm 1 and set every
   threshold and rule. Test packs are labelled and scored only in S10,
   once, behind a guard, like store set v2. A pack is never split.
9. **(changes CLAUDE.md's damage list and `camera.py`'s note) M4's own
   damage chain**, in linear light: print scale with mixed kernels, disk
   defocus, hand-shake trajectories, glare that saturates, low light with
   Poisson–Gaussian noise, light JPEG. Rotation is dropped: the reader
   reads turned crops 13 / 0 / 0 on store-val, and store dates tilt under
   8°. The ranges come from the pilot and the calibration clips (R1).
   `camera.py` stays mild and M2's.
10. **(new) Clean crops the reader never saw.** The training crops come
    from fresh gen-v2 photos at new set seeds. A reader reads its own
    training crops better, so labels on them would flatter the checker;
    S2 measures by how much. Real-val and store-val, which the reader
    never trained on, serve only as damage ladders and checks.
11. **(changes CLAUDE.md's "millions") A pool of crops, sized by a
    learning curve**: 30,000, 100,000 and 300,000 damaged crops, and
    1,000,000 only if 300,000 beats 100,000 (R3). Full-size damaged
    photos would never fit the quota; a crop is about 4 KB.
12. **(changes CLAUDE.md's goal 2) Four candidates, the reader's own
    confidence among them**: the bar (its score by R4), Arm 1 (free
    signals), Arm 2 (MobileNetV4-Conv-S), Arm 3 (PP-LCNet x0.5).
    Chosen by operators, Android speed and licence, not by ImageNet rank.
    Left out: FastViT, MobileOne and MobileViT (custom licence, slow on
    Android), ConvNeXt V2 (non-commercial weights), any whole-frame model
    (decision 6). References, deciding nothing: Scanify's whole-frame blur
    score, and BRISQUE and TOPIQ-NR if their package installs apart.
13. **(new) Trained on the cluster's CPU nodes, in float32.** The CNNs
    need about 30 to 100 times fewer multiply-adds a crop than the CRNN,
    which trained at 161 crops a second on 22 threads. That avoids a GPU queue where held jobs were
    cancelled after 18 days. bf16 on the CPU nodes gave NaN (CLAUDE.md).
    S6's smoke measures the speed first.
14. **(changes CLAUDE.md's checker metric) The rules read frames, not
    AUROC.** The headline is error-versus-discard curves on real frames,
    wrong reads and no reads each with its own curve, and the right frames
    each gate keeps at the caps. The wrong-read bound on accepted frames
    is counted by clip and by pack, never by frame: frames of one pack
    are not independent. AUROC on held-out copies is a sanity check only.
    It can rise while a checker gets worse.
15. **(changes CLAUDE.md's checker tests) SPAQ dropped, SmartDoc-QA to
    Later**: they measure other engines on documents and natural photos,
    not this reader on dates. Damage ladders over real crops answer
    "does it respond to focus?". SmartDoc-QA's attribution is read
    against its paper before CLAUDE.md's line changes (S11).
16. **(new) Hints from Arm 1's features, whichever gate ships**: the
    feature that pulls a rejected frame's lowest box down most names the
    hint. The hints are checked against each clip's scripted condition,
    and decide nothing.
17. **(new) On the phone: WebAssembly in float32**, in the detector's
    worker, after its NMS. WebGPU stays the detector's. int8 is M5's, as
    it lost on WebAssembly in M2c. ONNX Runtime Web stays 1.31.1, pinned:
    1.29 deprecated JSEP, the build M2c kept.
18. **(changes M5's scope, not its goal) S9 puts the shipped gate in the
    live app.** M5 keeps quantisation, a staff-like Android phone and its
    size, latency and accuracy-kept table.
19. **(new) Private.** The clip set lives in `data/clips/` on the laptop
    and owner-only on the cluster, never in git. Committed files hold
    counts and hashes, packs described by kind, never by brand. Whether
    to publish it is the owner's later choice (Later). Store-val's
    ladders are owner-only, as M3's store crops are.
20. **(new) Who writes what** (M3's and M2c's way, kept): Claude writes
    against tests written first, then walks the owner through the damage
    kernels, the training loop and the rules. Offered as the owner's
    exercises, not pushed: the weighted loss in the training step, the
    error-versus-discard curve, and the one-sided bound by bisection.
21. **(new) Time box: eleven sessions** (the table under
    [Order and sessions](#order-and-sessions)). M2c's three-session box
    ran over, so the cut order is written now. First the references, then
    seeds 1 and 2, then Arm 3, then the hints on the phone. The clip set,
    the bar, Arm 1, Arm 2, the final test and the report are never cut.

---

## The clip set

### Packs

- **At least 60** (never fewer than 40) packs the owner has at home or
  buys. None is filmed in the retailer's stores. Each **prints its
  expiry**: packs that print only a manufacture date and a shelf life are
  left out, since M3's strip is off and they would read none whatever
  the gate does.
- **As many print kinds as can be found**: dot-matrix or inkjet, laser,
  embossed, printed with the label, small print; curved packs (bottles,
  cans) too. Food, medicine, cosmetics and pet packs all carry such dates.
- For each pack the owner notes whether its **design is in store set v1
  or v3** (seen by the detector and the reader in training). Every result
  is split seen and unseen, as M2b and M3 did.

### Conditions

| Condition | Seconds | How | What it provokes | Hint expected (H) |
|---|---:|---|---|---|
| `steady` | 4 | the date at a reading distance (about 20 to 30 cm), still, in room light | little: the baseline | — |
| `far` | 4 | arm's length or more, the date about 1% of the frame's long side | small print | move closer |
| `near` | 4 | closer than the camera can focus (about 5 to 8 cm) | defocus | move back |
| `shake` | 4 | the hand moving gently, as along a shelf | motion blur (mostly gated) | hold still |
| `angle` | 4 | the pack turned about 45 to 60° away | foreshortening, a curve | try another angle |
| `glare` | 4 | a glossy pack under a lamp or window, the highlight over the date; skipped on matte packs | saturation | tilt away from the light |
| `dim` | 4 | room lights off, light from a doorway or screen | low light, noise | more light |
| `other-face` | 3 | a face with no date | no date in view | turn the pack |

At 5 frames a second: 20 frames a clip, 15 for `other-face`, 155 a pack,
about 9,300 for 60 packs.

### Frames and records

- **Through the app**, so frames are what the live loop sees: the back
  camera at 1920 × 1080 asked, continuous focus where offered, upright
  (M2c's camera settings). The Record page draws the full frame into an
  OffscreenCanvas and saves it as JPEG 95. A native camera app's video
  would add a codec and the app's own processing.
- **Each frame** keeps its time, the video frame's media time, the
  stillness gate's value and state (M2c's gate, every other frame, as
  live), the encode and upload ms, and its bytes. Each clip keeps the
  device, `getSettings()`, the stream's size, the rate achieved, and frames
  lost (counted, never dropped silently).
- **Where**: `data/clips/<pack>/<condition>/<frame>.jpg` and `clip.json`
  on the laptop (gitignored; folders 700, files 600), then copied
  owner-only to `~/bestbefore-data/clips/` on the cluster.

### Truth and labels

- **`data/clips/packs.json`**, typed by the owner from a template
  (`clips.py template`): each pack's kind (never a brand), print kind,
  curved or not, design seen or not, the expiry as printed and its value
  (`2027-03` or `2027-03-15`, as store labels hold), and every other date
  on the filmed face with its value. `clips.py check` parses every value
  with `dates.py`.
- **A frame's label** (the headline's): M3's pipeline on the frame (M2b's
  detector, every date box ≥ BOX_MIN read at both turns, M3's rules), its
  expiry against the pack's: right, wrong or none at the pack's precision,
  as M3 scores. The plausibility window uses the recording month. A frame
  with no date box at BOX_MIN is **no date**.
- **A box's label** (for Arm 1's fit and the box-level tables): the box's
  read against the face's dates. It is right if its date is one of them,
  wrong if it parses to another, none if no date parses. A misread that
  lands on another date of the same face would count as right. So faces
  whose dates differ by one printed character are flagged, and their
  boxes left out of box-level fits.
- **Still frames** are those the live gate calls still. They are the
  live population, the rules read them, and the headline reports them.
  All frames are reported beside.

### Frozen and split

Before any frame is scored: `clips.py freeze` writes each frame's
SHA-256 and packs.json's into `results/m4_clips.md` (counts by print kind
and condition, hashes; no frame, no brand). `clips.py split` draws the
split by pack (seed 0, stratified by print kind, half and half) into
`data/clips/split.json`, its hash in the same file. `clips.py` refuses
any frame or file that differs, as `store.py` does for the store sets.

---

## The training crops

### Clean crops

| Pile | Source | Crops | For |
|---|---|---:|---|
| `gen-m4` | 50,000 fresh gen-v2 photos, set seed 7 (`GEN_V2`'s spec, so gen-v2's distribution) | about 118,000 dates | the pool's clean sources |
| `gen-m4-val` | 2,500 photos, set seed 8 | about 5,900 dates | validation |
| `real-val`, `store-val` | M3's piles: real print the reader never trained on | 187, 62 | ladders only |
| `gen` (M3's) | gen-v2's crops, all in the reader's training | 1,000 drawn | S2's seen-against-unseen measure |

Only date tokens whose text parses to a date are kept, cut as M3 cuts
them: half the box's short side of margin, at most 64 px on that side,
turned upright, JPEG 95 (`make_crops.py`). gen-m4's spec hash must equal
gen-v2's, or the photos aren't gen-v2's distribution and S2's comparison
means nothing.

### The damage chain

`checker/damage.py`, on a crop with its margin, in the order light
travels. Each step's strength is relative to the box's short side `h`,
in px of a 1,600 px frame:

| Step | Model | Strength | Ladder, 8 rungs (starting points; R1 sets the tops) |
|---|---|---|---|
| linear light | sRGB to linear first, back to sRGB and 8 bits at the end | — | — |
| glare | a soft band added in linear light, then clipped at white: the sensor saturates and the print under it is gone | peak 0 to 4 × white, width 0.3 to 2 h, anywhere over the box | 0, 0.3, 0.6, 1, 1.5, 2, 3, 4 |
| defocus | a disk (an anti-aliased pillbox), radius ρ·h | ρ 0 to 0.3 | 0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3 |
| shake | a random hand trajectory (a random walk with inertia, Boracchi and Foi's), length ρ·h, splatted sub-pixel | ρ 0 to 1 | 0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1 |
| scale | resampled so the box's short side is `h_t` px: a kernel drawn from area, bilinear, bicubic and Lanczos, after a pre-blur of 0 to 0.5 × the shrink | `h_t` 48 down to 6 | 48, 32, 24, 18, 14, 11, 8, 6 |
| low light | the light cut to `e`; noise of variance a·x + b, both rising with the gain 1/e by Brooks et al.'s log-linear link; the gain applied back; on half of crops a mild denoise, since phone previews are denoised | `e` 1 down to 0.03 | 1, 0.5, 0.3, 0.2, 0.12, 0.08, 0.05, 0.03 |
| JPEG | quality `q` | ladder only; in the pool 70 to 95, on 30% of crops: a live frame isn't JPEG | none, 95, 85, 70, 55, 40, 30, 20 |

- **Blur before scale, noise after.** Optics act on the scene, then the
  sensor samples it, then adds its noise. Kernels are applied at the
  crop's own size, scaled by the shrink to come.
- **Pure ladders and mixed draws.** A ladder varies one step, the others
  off (S2, and the real-crop checks). The pool's draws always scale (a
  real box always has a size), and add each other step with its own
  probability and strength. The chain stays in physical order, never
  shuffled (BSRGAN's warning).
- **A record a crop**: each step's parameters and the seed, so a crop is
  remade exactly, and the record later trains "why not" heads (Later).
- **Margins.** Half the box's short side holds a defocus radius of 0.3 h
  and a trajectory of length h. Beyond it the border reflects.

### Labels

- **The read**: M3's reader through ONNX, at both turns, the read holding
  a date winning, then the more confident (M3, decision 14). Then M3's
  parser.
- **The outcome**: the read's date against the crop's truth, at the
  truth's precision (M3's scoring): right, wrong or none.
- **Kept with it**: the four scores (least-sure character, mean, least
  top-2 margin, the greedy path's log-probability), the turn read, and the
  stamp: the reader's file hash, `PARSE_SHA256`, ONNX Runtime's version
  and the damage code's hash.
- **Exactly what the reader saw.** The damaged crop is saved as JPEG 95
  first, then decoded and read. The checker trains on those same pixels.

### Piles

| Pile | What | Crops | For |
|---|---|---:|---|
| `pool` | gen-m4's dates, damaged (mixed draws) | 300,000 (1,000,000 by R3) | training |
| `pool-val` | gen-m4-val's dates × 4 draws | about 24,000 | R2 |
| `ladder-real-val` | real-val's dates × 6 steps × 8 rungs | about 9,000 | R2 (pooled), the score-falls check |
| `ladder-store-val` | store-val's 62 boxes × 48 | about 3,000 | the score-falls check; owner-only |
| `clips-cal` | calibration frames' date boxes | about 9,000 | R4 to R6, H |
| `clips-test` | test frames' date boxes | about 9,000 | S10 only |

Each on `reader/shards.py`'s layout (a JSON head, then the JPEG), the head
holding the source, the truth, the damage record, the read, the scores
and the outcome.

---

## The candidates

### The bar

The reader's own confidence on each box. Two scores compete by R4:
M3's **least-sure character** (each character's highest probability over
its frames, the lowest of them) and the **least top-2 margin** (at each
character's best frame, its probability minus that frame's next class's;
the lowest). Mor and Wolf found a top-2 ratio far better than the path's
probability. The mean and the path's log-probability are kept and shown,
and never compete. Running the bar on the phone means running the reader
at both turns on every box. That makes it the costliest candidate for R6.

### Arm 1: free signals

A logistic regression on each box's features, standardised, with L2,
fitted by Newton's method (written here: no scikit-learn), wrong reads
weighted as in training. It is fitted on the calibration packs' box
labels. Its calibration scores are leave-one-pack-out, so R5 and R6 never
read a pack it was fitted on. Its final fit, on every calibration pack,
is what S9 and S10 run.

| Feature | What it measures | Hint when it pulls the score down most |
|---|---|---|
| box height (log px at 1,600) | print size on the sensor | move closer |
| detector score | how date-like the box looks | try another angle |
| Laplacian variance inside the box (log) | fine detail, scored around the text only (CLAUDE.md's lesson) | move back, if the box is large; else move closer |
| visibility (M3's measure) | print against the crop's own noise | more light |
| contrast (the 95th less the 5th percentile of grey) | ink against the pack | try another angle |
| brightness (mean grey) | exposure | more light |
| saturated share (grey ≥ 250) | glare | tilt away from the light |
| motion (the gate's value) | movement | hold still |

### Arms 2 and 3: small CNNs

- **Backbones**: timm's `mobilenetv4_conv_small.e2400_r224_in1k` (3.8M
  parameters) and `lcnet_050.ra2_in1k` (1.9M), ImageNet weights,
  Apache-2.0. A global pool and one logit, P(right).
- **Input** 3 × 64 × 320: the crop at 64 px high, its aspect kept (area
  resize), squeezed past 320 px, right-padded with ImageNet's mean. That
  is about 0.08 and 0.02 billion multiply-adds, scaled from their 224 px
  figures (S6 counts them from the graphs), against about 2 for the bar's
  two reads. The 64 × 320 shape is PP-OCR's own 48 × 320, made a little
  taller for a network that shrinks 32 times.
- **Training**: weighted cross-entropy (right 1; wrong 0 at weight 4;
  none 0 at 1), AdamW at 1e-3 with weight decay 0.05, cosine with 3%
  warm-up, batch 256, float32, `SEEN` crops a run, `EVALS` checkpoints
  scored. Fixed, not tuned.
- **One augmentation**: a random half turn, since the reader reads both
  ways. Anything that changes how readable a crop is would change its
  label.
- **Exported** to ONNX (opset 17, batch dynamic) from a wrapper in eval
  mode (CLAUDE.md's `torch.onnx` lesson), its outputs checked against
  PyTorch's.

### References

Scanify's blur score (the Laplacian's variance over the whole frame) is
always run: it is free, and it puts the project's first lesson on real
frames. BRISQUE and TOPIQ-NR (pyiqa, in its own venv on the cluster so
its packages touch nothing else) are run on boxes if they install. Their
licence keeps them out of anything shipped. They are the first thing the
time box cuts.

---

## Scoring

### Box and frame

- **Population**: frames with at least one date box at BOX_MIN. Frames
  with none are counted apart by condition, as every candidate rejects
  them alike.
- A candidate's frame score is its lowest box score; it **accepts** a
  frame at or above its threshold.

### At a threshold

- **Right kept**: right frames accepted over right frames. Its
  complement is the **false alarms**: frames the reader would read that
  the gate holds back.
- **Wrong among accepted** and **none among accepted**: each over the
  frames accepted.
- **Accepted share**: frames accepted over the population.

### Curves

**Error against discard** (EDC): wrong among accepted, and none among
accepted, each against the share of frames rejected, read stepwise. Each
has a partial area up to `DISCARD_MAX` rejected, given as a ratio to
rejecting at random (1 for random, 0 for a gate that rejects exactly the
failures first). Rules never read areas. The curves and areas are
reported, and R5 and R6 read the caps.

### The bound

For the shipped gate on the test packs:

- **by clip**: clips with any wrong accepted frame, over clips with an
  accepted frame;
- **by pack**: the same over packs;

each with its one-sided 95% Clopper–Pearson upper bound (`gate.bound`,
by bisection on the exact binomial, tested against the closed form
1 − α^(1/n) when none is wrong). With 30 test packs and 7 clips each
holding an accepted frame, none wrong bounds about 1.4% by clip and 9.5%
by pack. When wrong frames exist, the frame rate is also given with a
95% interval by resampling packs (2,000 resamples). Every bound covers
frames like the clip set's only, and says so.

### Breakdowns

By condition, print kind, box height band, design seen or unseen, still
frames and all; wrong reads by where they arose (the reader, the roles).

---

## Decision rules

Written before any M4 run, as code in `m4.py`, applied by the jobs and
re-checked by each experiment's `summarise.py --decide`, as in M3. In
this plan R1 to R6 are M4's own; M3's are always called M3's.

```python
READER = "ppocrv6-ft-s0"          # M3's reader at m3.R3_SEED: every label is its (decision 3)
DETECTOR = "m2b-n1280-ft-s0"      # as M3's pipeline runs it
BOX_MIN = 0.4                     # M3's R6 with that detector: the date boxes a frame is judged by
CONDITIONS = ("steady", "far", "near", "shake", "angle", "glare", "dim", "other-face")
FPS = 5
SECONDS = 4                       # a clip; other-face 3
PACKS = 60                        # never fewer than 40
TEST_SHARE = 0.5                  # by pack, stratified by print kind, seed 0, before any frame is scored
FAMILIES = ("scale", "defocus", "shake", "glare", "dim", "jpeg")
RUNGS = 8
TOP_RIGHT = 0.10                  # R1: a ladder's top rung reads at most this share of real-val right
BALANCE = (0.40, 0.60)            # R1: right's share of the pool
POOLS = (30_000, 100_000, 300_000, 1_000_000)   # R3; the last made only if R3 asks
VOLUME_GAIN = 0.01                # R3: one point of right kept
WRONG_WEIGHT = 4.0                # a wrong read's weight in training; a none's is 1
SEEN = 3_000_000                  # crops seen a run; S6's smoke may lower it to fit 4 h of `short`
EVALS = 10                        # checkpoints scored a run
WRONG_CAP = 0.01                  # wrong among accepted frames: half M3's WRONG_CAP
NONE_CAP = 0.10                   # none among accepted frames: a retake in ten
KEEP_BAND = 0.05                  # R6: right kept within 5 points of the best
DISCARD_MAX = 0.30                # the curves' partial areas
ALPHA = 0.05                      # one-sided bounds

def damage_ranges(pilot: dict, clip_stats: dict | None) -> dict:
    """R1 (S2, then S5). Each step's ladder runs from none to the rung at
    which the reader reads at most TOP_RIGHT of real-val's crops right, or
    to the step's physical end. The pool's draws: one factor on every
    step's strength, set on 20,000 draws from gen-m4 so that right is
    within BALANCE; their ranges widened, never narrowed, to cover the
    calibration clips' 1st to 99th percentiles of box height, brightness,
    noise and sharpness (S4)."""

def checkpoint(run: dict) -> int:
    """R2: the checkpoint keeping the most right crops at the threshold
    where wrong among kept is at most WRONG_CAP, on pool-val and
    ladder-real-val pooled."""

def pool_size(curve: dict[int, float]) -> int:
    """R3: Arm 2 at 30,000, 100,000 and 300,000. If 300,000 keeps more
    than VOLUME_GAIN more than 100,000 by R2's measure, 1,000,000 is made
    and trained. The pool kept is the smallest within VOLUME_GAIN of the
    largest; Arm 3 trains at it."""

def bar_score(cal: dict) -> str:
    """R4: the bar's score, "least" or "margin": the one keeping more
    right calibration frames at its R5 threshold; a tie keeps "least",
    M3's."""

def threshold(scores, outcomes) -> float | None:
    """R5, per candidate, on the calibration packs' still frames with a
    date box: the lowest threshold at which accepted frames hold at most
    max(1, WRONG_CAP x accepted) wrong reads and at most NONE_CAP x
    accepted none. None if only rejecting every frame does."""

def ship(cands: dict, macs: dict) -> str:
    """R6: among candidates with an R5 threshold, the most right frames
    kept; the candidate with the fewest multiply-adds a box within
    KEEP_BAND of it ships (Arm 1 counts 0); a tie goes to fewer wrong
    accepted, then fewer none accepted."""

def hint(contributions: dict, box_height: float, median_height: float) -> str:
    """H: a rejected frame's hint, from Arm 1's most negative contribution
    on its lowest box (the feature table's mapping); sharpness names
    "move back" above the calibration boxes' median height, "move closer"
    below. Reported against the scripted condition; decides nothing."""

def final_guard(reason: str | None) -> None:
    """The final test runs once; a second run needs a written reason."""
```

---

## The final test

Once, after R1 to R6 and H are recorded (`results/runs/m4-decisions.json`)
and S9 has run, behind `final_guard`:

- **The test packs, on the cluster's CPUs**: labelled as S4 labels
  calibration packs. Every candidate is scored at its R5 threshold: the
  bar by R4's score, Arm 1's final fit, the CNNs' R2 checkpoints, and the
  references. The headline is the shipped gate, with the bounds;
  every candidate beside it; the curves; the breakdowns.
- **Store set v2, on the laptop**, one photo a call, never leaving it:
  M3's pipeline at M3's R6 (0.4) with every candidate's scores on its
  date boxes.
  It gives the share of v2's readable expiries each gate rejects (false
  alarms on real store print), and wrong reads among accepted.

---

## Report

- `results/m4_checker.md` from `scripts/m4_report.py`, from the records
  alone, as M3's. It holds the headline (the shipped gate on the test
  packs, its bounds, beside every candidate and the references; v2),
  "What it shows" with every number read from the records, and the table
  written before any run against what happened. Then the bar on M3's
  suites, the ladders, what fails on live frames, the volume curve, R1 to
  R6 and H, and the phone.
- Experiments, each a README and a `summarise.py`: `m4-confidence` (S1),
  `m4-damage` (S2), `m4-clips` (S4), `m4-checkers` (S7), `m4-gate` (S8,
  S10), `m4-phone` (S9).
- `README.md`: M4's section and status row, the checker's metric line,
  numbers only (no frame, no pack, no brand). Charts by
  `readme_figures.py` from the records, as before.
- `CLAUDE.md`, with the owner's OK: M4's row, the checker's metric, the
  data section's checker sets, any lesson M4 measured, cluster facts.

---

## Code layout

```
src/bestbefore/
  m4.py                constants, R1-R6, H, final_guard, the decisions' record
  m4_results.py        the report's tables
  checker/
    confidence.py      a read's scores from its frames: least-sure, mean, least top-2 margin, path
    labels.py          a crop and its truth -> M3's reader at both turns -> outcome, scores, stamp
    damage.py          the damage chain: linear light, glare, disk, trajectory, scale, low light, JPEG
    pool.py            pool records on reader/shards.py, writer, reader, checks
    clips.py           packs, conditions, frames, freeze, split, a frame's truth
    signals.py         Arm 1's features and its logistic regression (Newton, L2, leave-one-pack-out)
    model.py           the CNN arms (timm), the 64 x 320 input
    train.py           the training loop, checkpoints, R2's scoring
    export.py          ONNX and its parity
    gate.py            box to frame scores, accept, the curves, caps, right kept, the bound, hints
  changed: reader/onnx_run.py (read(..., keep_probs=True), off by default: M3's records unchanged),
           reader/piles.py (gen-m4, gen-m4-val), synth/spec.py (SET_SEEDS 7 and 8), the generator's
           M4 layout (scripts/generate.py --milestone m4)
scripts/
  score_bar.py         S1: M3's reader on M3's crop suites, every score
  damage_sheet.py      S2: ladder sheets (public crops committed nowhere; store's local)
  make_pool.py         S2's pilot, S5's pool and ladders, --check
  clips.py             template, check, freeze, split
  label_clips.py       S4, S10: frames through M3's pipeline; box records, features, crops
  fetch_m4_models.py   the timm weights, hashed (--check)
  train_checker.py, export_checker.py, score_gate.py (--cal, --test), m4_report.py
  changed: live_api.py (the clip endpoint; the gate's files in the manifest),
           pull_cluster_results.sh (m4 runs; never frames, crops or weights)
slurm/
  m4_cpu.sbatch        one script, a task per argument: gen, bar, pilot, clips, pool,
                       train-smoke, train, refs, test
web/src/
  pages/Record.tsx     the Record page
  record/              recorder.ts (frames, JPEG, the gate's values), script.ts (conditions), upload.ts
  gate/                features.ts (Arm 1's), session.ts (the gate's ONNX on WebAssembly), hints.ts
  changed: detector/detector.worker.ts (the gate after NMS), live/LiveBoxes.tsx (colours, the hint),
           pages/Bench.tsx (the gate bench), live/liveRecord.ts (the gate's ms and scores)
tests/
  test_confidence.py, test_checker_labels.py, test_damage.py, test_pool.py, test_clips.py,
  test_signals.py, test_checker_model.py, test_checker_train.py, test_checker_export.py,
  test_gate.py, test_m4_rules.py, test_m4_results.py
web/src/**/*.test.ts   Vitest, for record/ and gate/
experiments/
  m4-confidence/, m4-damage/, m4-clips/, m4-checkers/, m4-gate/, m4-phone/
```

`pyproject.toml` gains `check = ["timm==…"]`, pinned in S6 to the release
both machines install (constraints method). Generated photos and crops go
to `$GENERATED_DIR/m4/`, checkpoints to `$CHECKPOINT_DIR/m4/`, frames to
`data/clips/` (laptop) and `~/bestbefore-data/clips/` (cluster). Records
go to `results/runs/`.

---

## Slices

Numbered in the order to do them; a slice that ends in a cluster job
comes as early as its inputs allow. Every slice starts by checking the
state (git on both machines, the queue, `short`'s idle CPUs, the files'
hashes). It records its findings here when done (cluster facts in
CLAUDE.md), says what wasn't checked, and ends with its commits.

### S1. The bar and the fresh crops · laptop, then CPU jobs · *submits 2 CPU jobs*

**Goal:** M4's first numbers before any new data (does the reader's own
confidence tell its wrong reads apart?), and the unseen crops every later
slice draws from.

- `checker/confidence.py`: from a read's frames (the probabilities
  `onnx_run` already computes): the least-sure character (M3's), the mean,
  the least top-2 margin, the greedy path's log-probability. Tests on
  hand-made frames, in the style of `test_ctc.py`.
- `onnx_run.read(..., keep_probs=True)`, off by default, passed through
  `read_oriented`, so M3's records don't change.
- `checker/labels.py`: a crop and its truth through M3's reader at both
  turns, M3's parser and scoring: the outcome, the scores, the stamp.
- `scripts/score_bar.py`: M3's reader on M3's crop suites (real-val,
  real-val-rot, real-val-rot180, synth-val, synth-val-v2, store-val,
  store-train). For every crop: outcome and scores. For each score and
  suite: AUROC (right against wrong; right against not right) and the
  curves. **Its outcomes must equal M3 S10's seed-0 records crop by
  crop**: the check that M4's label path is M3's.
- **Fresh photos**: `SET_SEEDS` gains `gen-m4` 7 and `gen-m4-val` 8 on
  `GEN_V2`; `generate.py --milestone m4`; the piles `gen-m4` and
  `gen-m4-val` (date tokens that parse only). A laptop smoke: 20 photos
  made, cut and checked.
- **Jobs** (`slurm/m4_cpu.sbatch`): `gen` (52,500 photos, then their
  crops and `make_crops.py --check`; 16 CPUs, 32 GB, about 30 minutes)
  and `bar` (4 CPUs, minutes).
- `experiments/m4-confidence/`: README and `summarise.py`.

**Check:** `score_bar`'s outcomes equal M3's; gen-m4's check passes
(records + skipped = planned) and its spec hash equals gen-v2's.
**Commits:** `docs: m4 plan` (this file, first),
`feat: m4 confidence scores and the label path`,
`feat: m4 fresh generated crops`, `docs: m4 plan, S1's record`

### S2. The damage chain and the pilot · laptop, then a CPU job · *submits 1 CPU job*

**Goal:** damage that moves the reader's label the way a camera does,
and where the reader breaks.

- `checker/damage.py`, as [The damage chain](#the-damage-chain), tests
  first. Each kernel sums to 1. The disk has its radius and an
  anti-aliased edge. A trajectory has its length and centre. A flat
  patch's noise variance follows a·x + b. Glare saturates. Scale hits its
  target height ±1 px. A seed gives the same pixels. Rung 0 changes
  nothing but the 8-bit round trip.
- `scripts/damage_sheet.py`: each step's ladder on 8 real-val and 8
  gen-m4 crops, for the owner to look at: do the rungs look like a
  phone's damage? Store-val's sheets stay on the laptop.
- `make_pool.py --pilot`:
  - every ladder on real-val (187), store-val (62, owner-only), 1,000 of
    M3's gen crops (seen) and 1,000 gen-m4 crops (unseen);
  - 20,000 mixed draws from gen-m4 (R1's balance);
  - 500 gen-m4 crops at the rung where each breaks, re-rendered 8 times
    with new noise (how often the label flips).
- **Job** `pilot` (16 CPUs; about 130,000 crops, each read at both
  turns; under an hour).
- **R1's first half**: each ladder's top rung, recorded in `m4.py`. The
  balance factor waits for S4's statistics (S5).
- `experiments/m4-damage/`, answering:
  - where each step breaks the reader (the rung at half right) on real
    and on generated print;
  - right, wrong and none along each ladder (do wrong reads peak before
    the reads stop?);
  - seen against unseen at equal damage: how much the reader's memory
    flatters labels;
  - the flip rate at the break: how noisy hard labels are.

**Check:** tests; the owner's look at the sheets; rung 0 reproduces S1's
outcomes on real-val for at least 99% of crops (JPEG's second round trip
may move a few: listed). **Commits:** `feat: m4 damage chain`,
`feat: m4 pilot and ladders`, `docs: m4 plan, S2's record`

### S3. The Record page · laptop, then the phone · *then the owner films*

**Goal:** the owner can film the clip set through the app, the frames as
the live loop sees them.

- **First**: M2c's S5 done, `main` clean; at least 10 GB free on the
  laptop.
- `web/src/pages/Record.tsx` and `web/src/record/`, Vitest tests first:
  - `script.ts`: the conditions, their seconds, their instructions.
  - `recorder.ts`: on `requestVideoFrameCallback`, a frame every 200 ms,
    drawn whole into an OffscreenCanvas and saved as JPEG 0.95, with the
    stillness gate's value and state (M2c's `stillness.ts`, as live).
  - `upload.ts`: PUT each frame, POST the clip's record, retry; a frame
    that can't be sent is recorded as lost.
  - The page: a pack number (`p001`, the last plus one offered), a button
    per condition showing what's recorded, a 3-2-1 count-in, a vibration
    at the end.
- `scripts/live_api.py`: `PUT /api/clips/<pack>/<condition>/<frame>` (a
  JPEG of at most 3 MB, the key, names checked against `m4.CONDITIONS`)
  and `POST /api/clips/<pack>/<condition>` (the clip's record), into
  `data/clips/` (700 and 600). A clip recorded again replaces the old one
  only with `?replace=1`, the old one moved aside. Tests.
- `scripts/clips.py template`: packs.json entries for the recorded packs,
  for the owner to fill.
- **On the phone** (the OnePlus 13, the built app, Do Not Disturb on, as
  M2c's sittings): two packs, every condition. Recorded: the rate
  achieved (at least 4.5 a second, or FPS lowers to what holds), encode
  ms (median and p90), bytes a frame, frames lost; one `steady` frame
  through M3's pipeline on the laptop reads its date.
- **Then the owner films** the packs, as [The clip set](#the-clip-set)
  says, and fills packs.json. Dim clips can be filmed together, in one
  evening.

**Check:** Vitest, pytest, the two-pack numbers. **Commits:**
`feat: m4 record page and the clip api`, `docs: m4 plan, S3's record`

### S4. The clip set frozen, split and labelled · laptop, then a CPU job · *submits 1 CPU job*

**Goal:** the clip set fixed before anything is scored on it, and the
first measure of what fails on live frames.

- `clips.py check`: every pack has its clips, or a reason one is missing
  (no glare on a matte pack). Frame counts, sizes and decodes; every
  value parses; every expiry is printed. Kinds name no brand (the owner
  checks).
- `clips.py freeze` and `split` ([Frozen and split](#frozen-and-split)):
  `results/m4_clips.md` written and committed.
- **To the cluster** as the store export goes (owner-only before the
  sync, `chmod` after it, `find -perm /077` empty).
- `scripts/label_clips.py` (on `reader/pipeline.py`), for each
  calibration frame:
  - the frame at 1,600 px through M2b's detector, once, at its lowest
    confidence;
  - each date box at BOX_MIN read at both turns, with its scores, then
    M3's rules (the strip off);
  - the frame's label and its boxes' labels;
  - Arm 1's features (`signals.py`), the frame's motion value and state;
  - each box's crop, long side horizontal at R1's padding, into the
    `clips-cal` pile.
- **Job** `clips`: calibration packs only (about 4,650 frames at about
  1 s a frame, M3 S12's pace; 16 CPUs; tasks by pack if `short` is
  tight). The test packs aren't labelled until S10.
- `experiments/m4-clips/` (calibration packs only):
  - right, wrong, none and no date by condition, still frames and all;
  - by print kind and box height; wrong reads by where they arose;
  - the share each condition's stillness gate passes;
  - R1's statistics: box heights, brightness, noise and sharpness by
    condition.

**Check:** the check clean; the freeze reproduces; 20 calibration frames
looked at with their answers (a sheet on the laptop, never committed).
**Commits:** `feat: m4 clip set tools`, `feat: m4 clip labelling`,
`docs: m4 clip set frozen`, `docs: m4 plan, S4's record`

### S5. The pool · laptop, then a CPU job array · *submits 1 array*

**Goal:** the damaged crops the CNNs learn from, each labelled by the
reader.

- **R1 finished**: the balance factor from S2's 20,000 draws; ranges
  widened to cover S4's statistics. Written into `m4.py` before the pool
  is made.
- `make_pool.py`: gen-m4's dates, damaged (mixed draws), saved as JPEG
  95, read at both turns, labelled, written as pool records. Also
  `pool-val` (gen-m4-val × 4), `ladder-real-val`, `ladder-store-val`
  (owner-only). `--check`: every record decodes, its outcome recomputes
  from its read, counts as planned.
- **Array** `pool`: 4 tasks of 8 CPUs, 2 running at a time (about 600,000
  reads with the ladders and validation: about 2 hours in all).
- Recorded: right, wrong and none by step and strength; the balance met;
  ms a crop.

**Check:** `--check`; 200 records read again on the laptop give the same
outcome on at least 98% (arm64's ONNX Runtime differed on 4 of 240
low-confidence reads in M3 S6: the differences listed). **Commits:**
`feat: m4 pool`, `docs: m4 plan, S5's record`

### S6. The checkers' code · laptop, then a CPU smoke · *submits 1 CPU job*

**Goal:** Arms 1 to 3 trainable and exportable, proved on a smoke before
any long run.

- **The `check` extra**: timm pinned to the newest release that loads
  both weights, installed by the constraints method on the laptop and the
  cluster (the freeze before and after differs only by what it adds).
  `scripts/fetch_m4_models.py` puts both weights in
  `$CHECKPOINT_DIR/pretrained/timm/`, their SHA-256 and licences into
  `docs/datasets.md`.
- `checker/model.py`: the backbone, global pool, one logit; the 64 × 320
  input. Multiply-adds counted from the ONNX graph (as
  `experiments/m3-ppocrv6/count_macs.py` does).
- `checker/train.py`, written here and walked through with the owner:
  the loop of [Arms 2 and 3](#arms-2-and-3-small-cnns). It opens LMDB in
  the loader's workers only (CLAUDE.md), scores R2 at each checkpoint,
  and records its config, commit, seed, the pool's manifest hash and
  crops a second.
- `checker/export.py`: ONNX from a wrapper in eval mode; parity on 1,000
  `pool-val` crops, |Δ P(right)| ≤ 1e-4.
- `checker/signals.py`: Arm 1's regression (Newton's method, L2,
  standardised, weighted), leave-one-pack-out scores. Tested on a case
  with a closed form.
- **Smoke** job `train-smoke` (24 CPUs): each CNN on 10,000 pool crops
  for 50,000 seen. The loss falls, R2 scores, the export and its parity
  pass. Crops a second fix `SEEN` to fit 4 hours of `short`, written into
  `m4.py`.

**Check:** tests (shapes, the input, a toy loss, parity, Newton); the
smoke. **Commits:** `feat: m4 checker models and training loop`,
`feat: m4 free-signal gate`, `docs: m4 plan, S6's record`

### S7. Training and the volume curve · CPU jobs, then laptop · *submits 2 or 3 CPU jobs*

**Goal:** the CNN arms trained, their checkpoints chosen, the pool's size
chosen by data.

- **Array** `train`: Arm 2 on 30,000, 100,000 and 300,000 crops, seed 0.
  Each run: R2, ONNX, scores on `pool-val`, both ladders and `clips-cal`
  (for S8).
- **R3**: 1,000,000 only if it asks (S5's array again, then one more
  run). Arm 3 at the size kept. Seeds 1 and 2 of both arms if `short` has
  room: their spread is given beside every CNN number, as M3's seeds.
- `experiments/m4-checkers/`:
  - the volume curve, and validation by damage step;
  - **whether each score falls as damage rises** on real-val's and
    store-val's ladders: Spearman's ρ per crop and step, and the share
    under −0.8. This is the focus test SPAQ was meant to be;
  - AUROC on held-out generated crops (a sanity check);
  - wall time and crops a second.

**Check:** every run finished, R2 and R3 recorded, parity passed.
**Commits:** `docs: m4 plan, S7's record`

### S8. Calibration: the gate chosen · laptop; a CPU job for the references · *submits 0 or 1 CPU job*

**Goal:** R4, R5, R6 and H on the calibration packs, recorded before
anything else runs.

- Inputs: S4's frames (labels, the bar's scores, Arm 1's features) and
  S7's CNN scores on `clips-cal`.
- Arm 1: leave-one-pack-out scores, then its final fit on all
  calibration packs (for S9 and S10).
- References: Scanify's blur score; BRISQUE and TOPIQ-NR (job `refs`, in
  `~/venvs/iqa`) if pyiqa installs there in under an hour of trying.
- `scripts/score_gate.py --cal`: every candidate's frame scores, curves,
  right kept; R4, R5, R6; H and the table of hints against conditions.
  The decisions go to `results/runs/m4-decisions.json`.
- `experiments/m4-gate/`, its calibration half.

**Check:** `summarise.py --decide` reproduces the decisions from the
records. **Commits:** `feat: m4 gate rules and scoring`,
`docs: m4 plan, S8's decisions`

### S9. The gate on the phone · laptop, then the phone

**Goal:** every candidate's cost on the phone, and the shipped gate in
the live loop.

- The candidates' ONNX files in the API's manifest, with their hashes.
  The phone gets public crops only (real-val's) for benches.
- **Gate bench** (the Bench page): each candidate's ms a box on
  WebAssembly (float32, 4 threads), one box and three. 5 warm-ups,
  rested, as M2c's speed benches. The bar runs the reader at both turns;
  Arm 1 its features in TypeScript. WebGPU is a side reading for the
  CNNs.
- **Parity**: the browser's scores on 200 real-val crops against
  Python's: |Δ| ≤ 1e-3; Arm 1's features within 1e-3 relative.
- **The live gate**, in the detector's worker after NMS:
  - each date box at BOX_MIN cut from the frame (scaled to 1,600 px, long
    side horizontal);
  - the shipped gate's score and Arm 1's features;
  - on screen: date boxes green at or above R5's threshold, amber below,
    keyword marks as now, and one hint line (H);
  - the live record gains the gate's ms and scores.
  If the bar ships and reading drops the loop under 2 detections a
  second, the gate runs on every other detection (recorded).
- **A 60-second scan and a 5-minute soak** (M2c's protocol) on
  calibration packs: detections a second, the gate's ms, heat. A screen
  recording for the owner's demo stays out of git.
- `experiments/m4-phone/`.

**Check:** Vitest, parity, the scan's numbers. **Commits:**
`feat: m4 gate bench`, `feat: m4 gate in the live loop`,
`docs: m4 plan, S9's record`

### S10. The final test · CPU job (test packs), laptop (v2) · *once*

As [The final test](#the-final-test): the job `test` (the test packs
labelled and every candidate scored, about 1.5 hours on 16 CPUs), then
v2 on the laptop (about a minute of work, one photo a call), then
`score_gate.py --test`. **Commits:** `docs: m4 plan, S10's test`

### S11. Report · laptop

`m4_report.py`, `results/m4_checker.md`, the experiments' READMEs, the
README's section and charts, CLAUDE.md (the owner's OK; SmartDoc-QA's
line only after its paper is read). Each commit's tests run alone in a
worktree with absolute `.env` paths. **Commits:**
`feat: m4 report from the run records`, `docs: m4 results in the readme`,
`docs: m4 plan done`

---

## Order and sessions

```
S1 ─► [CPU: gen-m4, the bar] ─► S2 ─► [CPU: pilot] ─► R1's tops ──────────┐
S3 Record page ─► the owner films ─► S4 ─► [CPU: calibration clips] ──────┤
                                                                          ▼
S6 checker code ─► [CPU: smoke]          S5 ─► [CPU: pool] ─► S7 ─► [CPU: training] ─► R2, R3
                                                                          ▼
                                         S8 (R4, R5, R6, H) ─► S9 phone ─► S10 [CPU: test; laptop: v2] ─► S11
```

| Session | Slices | Where | Ends with |
|---|---|---|---|
| 1 | S1 | campus | gen-m4 made; the bar on M3's suites |
| 2 | S2 | laptop, campus for the job | the damage chain; the ladders; R1's tops |
| 3 | S3 | home, phone | the Record page; the owner films afterwards |
| 4 | S4 | campus | the clip set frozen and split; what fails on live frames |
| 5 | S5 | campus | the pool |
| 6 | S6 | home, campus for the smoke | the checkers' code, smoked |
| 7 | S7 | campus | the CNNs trained; R2, R3 |
| 8 | S8 | home | the gate chosen |
| 9 | S9 | home, phone | the gate on the phone |
| 10 | S10 | campus, laptop | the final test |
| 11 | S11 | home | M4's results |

S3 and S6 need no cluster and can fill home days anywhere before S4 and
S7. S4 needs the owner's filming. S5 needs S2's pilot and S4's
statistics. The phone sits after the choice (S8), so the live gate is the
one R6 ships, and before the test (S10), so the test is the last thing
run.

## Compute budget

| CPU work (`short`) | Estimate |
|---|---|
| S1 gen-m4: 52,500 photos and their crops | about 30 minutes on 16 CPUs (171 ms a photo a worker) |
| S1 the bar: 5,293 crops at both turns | minutes (M3 S9: 95 s on 4 CPUs) |
| S2 the pilot: about 130,000 crops at both turns | under an hour on 16 CPUs |
| S4 calibration clips: about 4,650 frames | about 1.5 hours on 16 CPUs (M3 S12: about 1 s a frame for one reader) |
| S5 the pool, validation and ladders: about 340,000 crops at both turns | about 2 hours: 4 tasks of 8 CPUs, 2 at a time |
| S6 smoke | under an hour on 24 CPUs |
| S7 training: 3 to 7 runs of `SEEN` crops | under 4 hours a run by S6's rule; 2 at a time |
| S8 references (optional) | TOPIQ-NR about 1 s a frame on a CPU: hours; cut first |
| S10 the test packs | about 1.5 hours on 16 CPUs |

**No GPU time.** **Laptop:** the web app and the phone; S10's v2 pass
(99 photos, about a minute of work); analysis from pulled records.
Nothing else heavy.

**Storage** on the cluster: gen-m4's photos about 10 GB, its crops under
1 GB, the pool 1.2 GB (4 GB at 1,000,000), the clips about 5 GB,
checkpoints under 0.1 GB: about 17 GB of 950. On the laptop: the clips,
about 5 GB.

**Optimisations, fixed now:**

- The detector runs once per frame; every box is read once at both
  turns; every candidate scores the same boxes.
- Damage applied once and labelled once into LMDB: training reads only.
- The pool grows only if the curve asks (R3).
- Inference and labelling through ONNX Runtime on CPUs with
  `OMP_WAIT_POLICY=PASSIVE` and threads set (CLAUDE.md's lessons).
- Test packs labelled once, in S10.

## Files at the end of M4

```
docs/              m4-readability-checker.md; datasets.md gains the timm weights and gen-m4
src/bestbefore/    m4.py, m4_results.py, checker/ (confidence, labels, damage, pool, clips, signals,
                   model, train, export, gate); changed: reader/onnx_run.py, reader/piles.py,
                   synth/spec.py
scripts/           score_bar.py, damage_sheet.py, make_pool.py, clips.py, label_clips.py,
                   fetch_m4_models.py, train_checker.py, export_checker.py, score_gate.py,
                   m4_report.py; changed: generate.py, live_api.py, pull_cluster_results.sh
slurm/             m4_cpu.sbatch
web/src/           pages/Record.tsx, record/, gate/; changed: the detector's worker, LiveBoxes,
                   Bench, the live record
experiments/       m4-confidence/, m4-damage/, m4-clips/, m4-checkers/, m4-gate/, m4-phone/
tests/             the files under Code layout
results/           m4_clips.md, m4_checker.md (committed; runs/ is not)
```

## Risks

- **The reader rarely fails, even on bad frames.** Then the calibration
  packs hold few wrong reads, and R5's none cap sets most thresholds. The
  bar likely wins and the CNNs become a measured negative, a result
  written up as one. The plan still trains them: a gate without the
  reader on the phone still needs them.
- **The CNNs learn generated print and synthetic damage**, while Arm 1 is
  fitted on real frames. That comparison isn't even, and the table says
  so. Fine-tuning on calibration crops is in Later.
- **Frames of one pack are alike.** Bounds count clips and packs, not
  frames. 30 test packs bound little; more packs is the only cure, and
  it is in Later.
- **The owner's packs aren't the store's.** Household packs carry other
  print than pet supplies: results by print kind, designs seen or unseen.
- **Recorded frames are JPEG 95; live frames aren't.** Both the labels
  and the gate see the same JPEG, so the comparison is fair. The live
  gate's inputs differ slightly, and S9's scan shows whether that
  matters.
- **Scripted conditions aren't staff's habits.** How often staff meet
  them is unknown, so results are given by condition, and no single
  number mixes them.
- **The label is one reader's.** A new reader, an int8 one included,
  needs new labels (decision 3).
- **Hard labels near the break are noisy.** S2 measures the flip rate;
  soft labels are in Later.
- **The phone can't encode 5 frames a second.** S3 measures it and lowers
  the rate.
- **The cluster**: only from campus, `short` at times full, 2 running
  jobs. Jobs ask what the queue gives (8 to 16 CPUs), as arrays by pack
  or by size.
- **pyiqa fights its venv**: the references are dropped, as the time box
  cuts them first anyway.
- **Privacy**: packs and the owner's hand, no faces. Kinds, never
  brands, in anything committed (decision 19).
- **Scope**: eleven sessions, then the cut order (decision 21).

## Later

- **A wrong-read guarantee at capture time** (the research's first idea):
  conformal risk control over packs, needing about 300 independent clips
  for 1%.
- **A public clip benchmark of packaging dates**, if the owner chooses to
  publish the clip set, kept visibly apart from the retailer.
- **How reader-specific readability is**: labels from the CRNN and the
  VLM's crop arm; a checker trained on one reader's labels, tested on
  another's.
- **Learned "why not" heads** from the damage records (scale, blur,
  light, glare), checked on the clips' conditions.
- **Distance-to-failure labels**: how much more damage a crop takes
  before the reader breaks, learned from the ladders with a ranking loss,
  shown as a readability bar.
- **Voting against gating**: several frames agreeing against the gate
  alone, wrong reads apart from no reads (M3's frame voting, M2c's scan
  and read).
- **The CNNs fine-tuned on calibration crops**, fitted across folds of
  packs so R5 never reads a pack a model saw.
- **Soft labels** (a share read right over re-renders), if S2's flip
  rate calls for them.
- **A readability class in the detector** (yolo11n): a GPU retrain at
  1,280 px; it might cost recall.
- **MobileNetV4-Conv-M**, if Arm 2 clearly beats Arm 1.
- **SmartDoc-QA**, relabelled by the project's own reader on text-line
  crops, as an outside test.
- **Perspective and curvature** in the damage chain; a measured phone
  denoise in place of the mild one.
- **More packs** for a tighter bound; **a staff-like Android phone**
  (M2c's Later; M5).
- **int8** for the gate (M5); **the gate in Scanify**, with the retailer.
