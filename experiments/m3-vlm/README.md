# M3 / S11: Qwen3-VL-2B in two arms, untrained and fine-tuned

## Question

Does fine-tuning Qwen3-VL-2B (LoRA, one run an arm) make it read dates
better, in each of its two arms: on **whole photos** (the photo arm,
answering `{expiry, mfg}` itself) and on **the CTC readers' crops** (the
crop arm, transcribing the date as printed)? And on the crops, how does it
read against the two small readers, CRNN and PP-OCRv6, and at what cost?

## Why it matters

The VLM is M3's heavy comparison, never the phone's reader (decision 26):
about 2.6 GB on disk against PP-OCRv6's 20 MB. Its rows are the upper bound
the small readers are measured against, and its cost. The two arms answer
two questions apart (decision 23): the crop arm holds the pipeline fixed
and swaps only the reader, so it asks **which model reads print best**; the
photo arm drops the detector and the rules, so beside the pipeline (S12) it
asks **which understands the pack better**. This experiment holds the
first, and the photo arm's own rows for the second.

## Method

[`docs/m3-date-reader.md`](../../docs/m3-date-reader.md), "Qwen3-VL-2B",
decisions 15 to 17 and 23 to 26, slices S7, S7b, S9 and S11.

- **One recipe, two adapters** (decision 24): LoRA r 16, α 32 on the
  language model's 196 attention and MLP projections, the vision tower
  frozen; AdamW lr 1e-4, cosine with 3% warmup; bf16 on one H100 (GPU job
  `74592`, 2026-12-02, at `4697863`). The photo arm: one epoch of the VLM
  set (23,685 examples, 24,325 listed: store photos in 4 turns, ExpDate's,
  gen-v2 panels, negatives), micro-batches of 4 × 4, the last adapter kept.
  The crop arm: 100,000 crops of the CTC readers' own stream (`all`),
  micro-batches of 16, checkpoints every 20% scored on real-val's and
  synth-val-v2's crops pooled, the best kept (decision 17).
- **Scored as it ships** (decision 16): each adapter merged into the base
  in float32 and saved in bf16, converted by llama.cpp `b12017` to Q8_0,
  and read by `llama-server` on the cluster's CPUs, greedy, with S7's one
  F16 projector for every model (decision 24, checked tensor by tensor).
  Training's own validation (the HF model in bf16 on the GPU) is a hint
  only.
- **The GGUF path checked again for each fine-tune** (`m3_cpu.sbatch
  vlm-ft`): the merged HF model in float32 on the CPU against its Q8_0 and
  bf16 GGUFs, on S7's 50 real-val photos (photo arm) and all 187 real-val
  crops read both ways (crop arm); `train_vs_gguf.py` sets training's last
  validation against the GGUF's free answers on every photo.
- **The photo arm** (`vlm-val ft`, `vlm-val ft grammar`): every real-val
  (165, 158 scored) and store-val (34) photo, its answer free and held to
  the grammar (decision 25: the constrained answer is the arm's scored
  row). Each field right, wrong or none against its truth; on a photo with
  no expiry in view, `null` or a date `claimed`.
- **The crop arm** (`vlm-crops crop-ft 4`): every crop suite, each crop
  read at decision 14's two turns, the frozen parser judging, scored by
  `crop_scores` exactly as the CTC readers are (S10): exact text, CER,
  dates right / wrong / none, by stratum, tag and shape.
- **The turn, checked after the runs** (`turns.py`, added once the
  fine-tuned arm's rows showed it keeping its upside-down read on 40 of
  real-val's 187 crops): decision 14's kept read against the crop's
  right-way-up read alone, for both crop arms on every suite, from the
  reads each run kept. The right way up comes from the crop's tag, which no
  reader has: an upper bound on what the turn costs, not a rule.
- **R4, written in `m3.py` before any run** (`m3.threshold`): the lowest
  confidence at which, on real-val and on store-val each, wrong reads among
  those kept are at most max(1, 0.02 × the set's dates). The confidence
  (decision 15): the photo arm's lowest token probability inside the
  expiry's value, the crop arm's least sure token. Here for the two
  fine-tuned arms only, as S11 lists: the photo arm on its constrained
  answers (a date claimed where none is in view counts as a wrong read),
  the crop arm on real-val's and store-val's crops. The CTC readers' R4 is
  S12's ([`m3-pipeline`](../m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation)).
- **Seconds** on the cluster's CPUs (each run's machine and threads
  named), and a crop read on the laptop (Apple M2: its CPU at 4 threads,
  and Metal) for the cost column. One seed an arm: its spread is unknown.

**What we expected, written before any run** (the plan's table; the photo
arm's crop columns mean its validation photos):

| Reader | real-val | store-val | store sideways | store dot-matrix | derived expiries | `other-face` wrong reads |
|---|---|---|---|---|---|---|
| on photos, untrained, free | high on clean print | middling | middling | low | some right | **more** (calls an mfg the expiry) |
| on photos, untrained, grammar | right up from free, wrong up too | the same | middling | low | some right | more |
| on photos, fine-tuned | high | high | up | middling | the most right | few |
| on crops, untrained | high | above PP-OCRv6 untrained on month words and rare formats, about it elsewhere | up with turning (it may read some as cut) | middling | the strip reads the phrase | few |
| on crops, fine-tuned | high | about PP-OCRv6 fine-tuned | up | up | the strip reads most | few |

And on reading (2026-11-30, before any crop-arm run): the fine-tuned crop
arm reads about as well as fine-tuned PP-OCRv6, better on month words and
rare formats, no better on dot-matrix, and with more wrong reads on worn
print, where a language model fills a digit in.

## Result

Rebuild with:

```bash
scripts/pull_cluster_results.sh
python experiments/m3-vlm/summarise.py --write
```

after, on the cluster's login node (the photo answers and the store's
reads are there, owner-only; each writes a run record of counts that the
pull brings):

```bash
python experiments/m3-vlm/train_vs_gguf.py
python experiments/m3-vlm/turns.py
```

<!-- results:start -->
### The fine-tunes

| Arm | Run | Commit | Steps | Examples | Tokens | Minutes | Examples a second | Tokens a second | Peak GiB | Adapter kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| photo | `20261202-170744-m3-vlm-ft-s0` | 4697863 | 1,521 | 24,325 | 12.3M | 114 | 3.55 | 1,791 | 18.7 | the last, step 1,521 |
| crop | `20261202-190353-m3-vlm-crop-ft-s0` | 4697863 | 6,250 | 100,000 | 11.0M | 44 | 38.12 | 4,186 | 9.1 | step 6,250 (best pooled) |

The photo arm's validation in training (HF, bf16 on the GPU, free answers: a hint), the expiry right / wrong / none:

| Step | real-val (158 scored) | store-val (34) | real-val mfg claimed |
|---|---:|---:|---:|
| 304 | 150 / 5 / 2; claimed 1 | 27 / 3 / 0; null 3, claimed 1 | 11 |
| 608 | 150 / 5 / 2; claimed 1 | 28 / 2 / 0; null 4, claimed 0 | 5 |
| 913 | 150 / 5 / 2; claimed 0 | 27 / 3 / 0; null 4, claimed 0 | 7 |
| 1,217 | 152 / 4 / 1; claimed 1 | 27 / 3 / 0; null 4, claimed 0 | 5 |
| 1,521 | 152 / 5 / 0; claimed 1 | 27 / 3 / 0; null 4, claimed 0 | 3 |

The crop arm's checkpoints (HF, bf16 on the GPU, batches of 32; decision 17 keeps the best pooled exact text):

| Step | real-val exact (of 187) | synth-val-v2 exact (of 2,400) | pooled |
|---|---:|---:|---:|
| 1,250 | 0.909 (170) | 0.774 (1,858) | 0.7839 |
| 2,500 | 0.909 (170) | 0.775 (1,859) | 0.7843 |
| 3,750 | 0.914 (171) | 0.781 (1,875) | 0.7909 |
| 5,000 | 0.914 (171) | 0.783 (1,879) | 0.7924 |
| 6,250 | 0.914 (171) | 0.784 (1,881) | 0.7932 |

### The GGUF path

| Arm | Q8_0 tensors moved | largest move | Unchanged | Projector tensors identical | Q8_0 bytes | Keys differing |
|---|---:|---:|---:|---:|---:|---:|
| photo | 196 of 310 | 0.0099 | 114 | 316 of 316 | 1,834,427,520 | general.name, general.size_label |
| crop | 196 of 310 | 0.0210 | 114 | 316 of 316 | 1,834,427,520 | general.name, general.size_label |

**The merged HF model (float32, CPU) against its GGUF files**, greedy, the same pixels:

| Arm | Pair | Same text | Photos: same expiry; crops: texts apart, by turn | Confidence moves at most (same text) |
|---|---|---:|---:|---:|
| photo, untrained (S7): 50 real-val photos | HF (float32) vs Q8_0 | 46 of 50 | 49 | 0.142 |
|  | HF (float32) vs bf16 | 50 of 50 | 50 | 0.023 |
|  | Q8_0 vs bf16 | 46 of 50 | 49 | 0.132 |
|  | seconds a photo, 24 threads | HF (float32) 5.3, Q8_0 7.1, bf16 6.7 |  |  |
| **photo, fine-tuned**: the same 50 | HF (float32) vs Q8_0 | 49 of 50 | 50 | 0.039 |
|  | HF (float32) vs bf16 | 50 of 50 | 50 | 0.009 |
|  | Q8_0 vs bf16 | 49 of 50 | 50 | 0.030 |
|  | seconds a photo, 8 threads | HF (float32) 10.0, Q8_0 16.9, bf16 16.1 |  |  |
| crop, smoke (S7b): 20 real-val crops, both reads | HF (float32) vs Q8_0 | 39 of 40 | 0 upright, 1 turned | 0.037 |
|  | HF (float32) vs bf16 | 40 of 40 | 0 upright, 0 turned | 0.007 |
|  | Q8_0 vs bf16 | 39 of 40 | 0 upright, 1 turned | 0.039 |
|  | seconds a read, 8 threads | HF (float32) 1.4, Q8_0 1.5, bf16 1.5 |  |  |
| **crop, fine-tuned**: all 187, both reads | HF (float32) vs Q8_0 | 367 of 374 | 0 upright, 7 turned | 0.077 |
|  | HF (float32) vs bf16 | 372 of 374 | 0 upright, 2 turned | 0.014 |
|  | Q8_0 vs bf16 | 367 of 374 | 0 upright, 7 turned | 0.086 |
|  | seconds a read, 8 threads | HF (float32) 1.4, Q8_0 1.4, bf16 1.4 |  |  |

**Training's last validation (HF, bf16 on the GPU, the adapter unmerged) against the Q8_0 GGUF's free answers**, every photo (`train_vs_gguf.py`):

| Set | Photos | Same text | Same answer | Same expiry | Training: right / wrong / none | GGUF: right / wrong / none |
|---|---:|---:|---:|---:|---:|---:|
| real-val | 165 | 163 | 163 | 163 | 152 / 5 / 0 | 151 / 5 / 1 |
| store-val | 34 | 34 | 34 | 34 | 27 / 3 / 0 | 27 / 3 / 0 |

### The photo arm

| Set | Photo arm | Photos scored | Expiry right / wrong / none | No expiry in view: null / claimed | Mfg right / wrong / none; none in view: null / claimed | Seconds a photo: mean, max (threads) |
|---|---|---:|---:|---:|---:|---:|
| real-val | untrained, free (S7) | 158 | 124 / 9 / 24 | 0 / 1 | 9 / 1 / 4; 41 / 103 | 7.0, 14.5 (24) |
|  | untrained, constrained (S7b) | 158 | 140 / 17 / 0 | 0 / 1 | 11 / 3 / 0; 5 / 139 | 34.1, 76.0 (4) |
|  | fine-tuned, free | 158 | 151 / 5 / 1 | 0 / 1 | 6 / 0 / 8; 140 / 4 | 16.6, 37.1 (8) |
|  | **fine-tuned, constrained** | 158 | 151 / 5 / 1 | 0 / 1 | 6 / 0 / 8; 140 / 4 | 17.0, 80.9 (8) |
| store-val | untrained, free (S7) | 34 | 10 / 9 / 11 | 3 / 1 | 16 / 5 / 10; 0 / 3 | 12.2, 14.7 (24) |
|  | untrained, constrained (S7b) | 34 | 13 / 17 / 0 | 2 / 2 | 22 / 9 / 0; 0 / 3 | 62.3, 76.7 (4) |
|  | fine-tuned, free | 34 | 27 / 3 / 0 | 4 / 0 | 29 / 1 / 1; 3 / 0 | 30.8, 37.6 (8) |
|  | **fine-tuned, constrained** | 34 | 27 / 3 / 0 | 4 / 0 | 29 / 1 / 1; 3 / 0 | 31.1, 38.1 (8) |

store-val's expiry by tag (right / wrong / none; `other-face` shows no expiry):

| Tag | untrained, free (S7) | untrained, constrained (S7b) | fine-tuned, free | **fine-tuned, constrained** |
|---|---:|---:|---:|---:|
| clean | 3 / 3 / 7 | 7 / 6 / 0 | 13 / 0 / 0 | 13 / 0 / 0 |
| dot-matrix | 2 / 0 / 1 | 2 / 1 / 0 | 2 / 1 / 0 | 2 / 1 / 0 |
| sideways | 2 / 3 / 2 | 1 / 6 / 0 | 5 / 2 / 0 | 5 / 2 / 0 |
| small-print | 3 / 3 / 1 | 3 / 4 / 0 | 7 / 0 / 0 | 7 / 0 / 0 |
| other-face | null 3, claimed 1 | null 2, claimed 2 | null 4, claimed 0 | null 4, claimed 0 |

**What the grammar changed** in the fine-tuned answers (`grammar-diff`, free → constrained): real-val: 0 answers changed; store-val: 0 answers changed.

**R4 for the photo arm's constrained answers: threshold 0.621**: the lowest confidence at which, on each set alone, wrong reads kept are at most max(1, 0.02 × its dates).

| Set | Scored (a claimed date counts, as a wrong read) | No threshold: right / wrong / none | At R4 | Wrong allowed |
|---|---:|---:|---:|---:|
| real-val | 158 | 151 / 6 / 1 | 151 / 3 / 4 | 3.16 |
| store-val | 30 | 27 / 3 / 0 | 26 / 0 / 4 | 1 |

### The crop arm

| Suite | Crop arm | Crops | Exact text | CER | Right / wrong / none (no date) | Kept read right way up | Seconds a crop, both reads (servers × threads) |
|---|---|---:|---:|---:|---:|---:|---:|
| real-val | untrained (S7b) | 187 | 164 | 0.039 | 166 / 11 / 6 (4) | 172 | 5.35 (2 × 4, cn3) |
|  | **fine-tuned** | 187 | 170 | 0.037 | 170 / 13 / 0 (4) | 147 | 4.94 (4 × 4, cn3) |
| real-val-rot | untrained (S7b) | 187 | 162 | 0.041 | 166 / 11 / 6 (4) | 173 | 4.89 (2 × 4, cn3) |
|  | **fine-tuned** | 187 | 172 | 0.035 | 171 / 12 / 0 (4) | 146 | 4.93 (4 × 4, cn3) |
| real-val-rot180 | untrained (S7b) | 187 | 166 | 0.034 | 168 / 7 / 8 (4) | 177 | 5.27 (2 × 4, cn3) |
|  | **fine-tuned** | 187 | 172 | 0.036 | 172 / 11 / 0 (4) | 148 | 4.93 (4 × 4, cn3) |
| synth-val | untrained (S7b) | 2,100 | 1,574 | 0.249 | 1,591 / 177 / 332 (0) | 1,811 | 5.11 (2 × 4, cn3) |
|  | **fine-tuned** | 2,100 | 1,739 | 0.077 | 1,726 / 367 / 7 (0) | 1,882 | 4.77 (4 × 4, cn3) |
| synth-val-v2 | untrained (S7b) | 2,400 | 1,703 | 0.426 | 1,725 / 196 / 479 (0) | 2,060 | 5.33 (2 × 4, cn3) |
|  | **fine-tuned** | 2,400 | 1,884 | 0.112 | 1,872 / 514 / 14 (0) | 2,099 | 4.78 (4 × 4, cn3) |
| store-val | untrained (S7b) | 63 | 61 | 0.005 | 58 / 1 / 1 (3) | 60 | 4.71 (2 × 4, cn3) |
|  | **fine-tuned** | 63 | 62 | 0.002 | 59 / 1 / 0 (3) | 63 | 4.66 (4 × 4, cn3) |
| store-train | untrained (S7b) | 169 | 150 | 0.032 | 131 / 3 / 4 (31) | 158 | 5.21 (2 × 4, cn3) |
|  | **fine-tuned** | 169 | 162 | 0.013 | 137 / 1 / 0 (31) | 163 | 4.78 (4 × 4, cn3) |

By stratum: the reading table below.

The store by tag (exact text; right / wrong / none):

| Suite | Group | untrained (S7b) | **fine-tuned** |
|---|---|---:|---:|
| store-val | all | 61 of 63; 58 / 1 / 1 | 62 of 63; 59 / 1 / 0 |
|  | clean | 27 of 27; 26 / 0 / 0 | 27 of 27; 26 / 0 / 0 |
|  | dot-matrix | 6 of 7; 5 / 1 / 0 | 6 of 7; 5 / 1 / 0 |
|  | sideways | 12 of 13; 12 / 0 / 1 | 13 of 13; 13 / 0 / 0 |
|  | small-print | 14 of 14; 14 / 0 / 0 | 14 of 14; 14 / 0 / 0 |
|  | other-face | 2 of 2; 1 / 0 / 0 | 2 of 2; 1 / 0 / 0 |
|  | tall | 10 of 11; 10 / 0 / 1 | 11 of 11; 11 / 0 / 0 |
| store-train | all | 150 of 169; 131 / 3 / 4 | 162 of 169; 137 / 1 / 0 |
|  | clean | 50 of 54; 46 / 0 / 2 | 54 of 54; 48 / 0 / 0 |
|  | dot-matrix | 30 of 40; 30 / 2 / 2 | 35 of 40; 33 / 1 / 0 |
|  | sideways | 38 of 43; 31 / 1 / 0 | 41 of 43; 32 / 0 / 0 |
|  | small-print | 26 of 26; 20 / 0 / 0 | 26 of 26; 20 / 0 / 0 |
|  | other-face | 6 of 6; 4 / 0 / 0 | 6 of 6; 4 / 0 / 0 |
|  | tall | 36 of 41; 29 / 1 / 0 | 39 of 41; 30 / 0 / 0 |

**Decision 14's kept read against the right-way-up read alone** (`turns.py`: the crop's `upright` tag, an oracle no reader has; right / wrong / none over the crops with a date):

| Suite | Crop arm | Kept read the wrong way up | Decision 14 | Right way up alone |
|---|---|---:|---:|---:|
| real-val | untrained (S7b) | 15 of 187 | 166 / 11 / 6 | 164 / 8 / 11 |
|  | **fine-tuned** | 40 of 187 | 170 / 13 / 0 | 172 / 11 / 0 |
| real-val-rot | untrained (S7b) | 14 of 187 | 166 / 11 / 6 | 164 / 10 / 9 |
|  | **fine-tuned** | 41 of 187 | 171 / 12 / 0 | 172 / 10 / 1 |
| real-val-rot180 | untrained (S7b) | 10 of 187 | 168 / 7 / 8 | 166 / 7 / 10 |
|  | **fine-tuned** | 39 of 187 | 172 / 11 / 0 | 174 / 9 / 0 |
| synth-val | untrained (S7b) | 289 of 2,100 | 1,591 / 177 / 332 | 1,582 / 148 / 370 |
|  | **fine-tuned** | 218 of 2,100 | 1,726 / 367 / 7 | 1,733 / 333 / 34 |
| synth-val-v2 | untrained (S7b) | 340 of 2,400 | 1,725 / 196 / 479 | 1,707 / 163 / 530 |
|  | **fine-tuned** | 301 of 2,400 | 1,872 / 514 / 14 | 1,874 / 470 / 56 |
| store-val | untrained (S7b) | 3 of 63 | 58 / 1 / 1 | 58 / 1 / 1 |
|  | **fine-tuned** | 0 of 63 | 59 / 1 / 0 | 59 / 1 / 0 |
| store-train | untrained (S7b) | 11 of 169 | 131 / 3 / 4 | 129 / 4 / 5 |
|  | **fine-tuned** | 6 of 169 | 137 / 1 / 0 | 137 / 1 / 0 |

**R4 for the fine-tuned crop arm (real-val's and store-val's crops): threshold 0.6537**: the lowest confidence at which, on each set alone, wrong reads kept are at most max(1, 0.02 × its dates).

| Set | Scored (a claimed date counts, as a wrong read) | No threshold: right / wrong / none | At R4 | Wrong allowed |
|---|---:|---:|---:|---:|
| real-val | 183 | 170 / 13 / 0 | 167 / 3 / 13 | 3.66 |
| store-val | 60 | 59 / 1 / 0 | 58 / 1 / 1 | 1.2 |

### Reading: every reader on the crop suites

Exact text, CER and right / wrong / none, no threshold (R4's columns wait for the CTC readers' R4, S12; the VLM's is under its arm above); CTC readers' seeds averaged (CRNN and PP-OCRv6 fine-tuned: 3 seeds; each VLM arm: one run). real-val-rot's crops are all tall:

| Suite | Reader | Exact text | CER | Right / wrong / none |
|---|---|---:|---:|---:|
| real-val | CRNN `all` | 179.7 | 0.012 | 177.3 / 4 / 1.7 |
|  | PP-OCRv6 off the shelf | 172 | 0.022 | 175 / 5 / 3 |
|  | PP-OCRv6 fine-tuned | 181.3 | 0.006 | 179 / 2.3 / 1.7 |
|  | VLM crop arm, untrained | 164 | 0.039 | 166 / 11 / 6 |
|  | VLM crop arm, fine-tuned | 170 | 0.037 | 170 / 13 / 0 |
| real-val-rot | CRNN `all` | 180 | 0.009 | 178 / 3.3 / 1.7 |
|  | PP-OCRv6 off the shelf | 172 | 0.017 | 176 / 4 / 3 |
|  | PP-OCRv6 fine-tuned | 181.7 | 0.005 | 179.3 / 2 / 1.7 |
|  | VLM crop arm, untrained | 162 | 0.041 | 166 / 11 / 6 |
|  | VLM crop arm, fine-tuned | 172 | 0.035 | 171 / 12 / 0 |
| real-val-rot180 | CRNN `all` | 179.3 | 0.011 | 177.3 / 3.7 / 2 |
|  | PP-OCRv6 off the shelf | 173 | 0.018 | 175 / 4 / 4 |
|  | PP-OCRv6 fine-tuned | 181.7 | 0.004 | 179 / 2 / 2 |
|  | VLM crop arm, untrained | 166 | 0.034 | 168 / 7 / 8 |
|  | VLM crop arm, fine-tuned | 172 | 0.036 | 172 / 11 / 0 |
| synth-val | CRNN `all` | 1,846.7 | 0.034 | 1,838 / 205.7 / 56.3 |
|  | PP-OCRv6 off the shelf | 1,591 | 0.105 | 1,622 / 106 / 372 |
|  | PP-OCRv6 fine-tuned | 1,894 | 0.029 | 1,877 / 135.3 / 87.7 |
|  | VLM crop arm, untrained | 1,574 | 0.249 | 1,591 / 177 / 332 |
|  | VLM crop arm, fine-tuned | 1,739 | 0.077 | 1,726 / 367 / 7 |
| synth-val-v2 | CRNN `all` | 2,090.3 | 0.036 | 2,070.7 / 278 / 51.3 |
|  | PP-OCRv6 off the shelf | 1,732 | 0.118 | 1,759 / 123 / 518 |
|  | PP-OCRv6 fine-tuned | 2,115.7 | 0.034 | 2,088.7 / 184 / 127.3 |
|  | VLM crop arm, untrained | 1,703 | 0.426 | 1,725 / 196 / 479 |
|  | VLM crop arm, fine-tuned | 1,884 | 0.112 | 1,872 / 514 / 14 |
| store-val | CRNN `all` | 62.3 | 0.002 | 59.7 / 0 / 0.3 |
|  | PP-OCRv6 off the shelf | 58 | 0.015 | 58 / 0 / 2 |
|  | PP-OCRv6 fine-tuned | 63 | 0.000 | 60 / 0 / 0 |
|  | VLM crop arm, untrained | 61 | 0.005 | 58 / 1 / 1 |
|  | VLM crop arm, fine-tuned | 62 | 0.002 | 59 / 1 / 0 |
| store-train | CRNN `all` | 159 | 0.013 | 133 / 2 / 3 |
|  | PP-OCRv6 off the shelf | 145 | 0.040 | 122 / 4 / 12 |
|  | PP-OCRv6 fine-tuned | 161.7 | 0.007 | 135.3 / 1.3 / 1.3 |
|  | VLM crop arm, untrained | 150 | 0.032 | 131 / 3 / 4 |
|  | VLM crop arm, fine-tuned | 162 | 0.013 | 137 / 1 / 0 |

**synth-val by stratum** (300 crops each): exact text (wrong, none)

| Stratum | CRNN `all` | PP-OCRv6 off the shelf | PP-OCRv6 fine-tuned | VLM crop arm, untrained | VLM crop arm, fine-tuned |
|---|---:|---:|---:|---:|---:|
| clean | 282.7 (13.3, 3.7) | 262 (10, 23) | 290.7 (7.7, 3.3) | 263 (13, 18) | 281 (22, 0) |
| curved | 270 (31.7, 2) | 257 (10, 33) | 283.3 (19.7, 2.3) | 266 (20, 17) | 285 (22, 0) |
| dot-matrix | 211.7 (77.3, 12.3) | 135 (36, 124) | 229.7 (52.3, 20.7) | 97 (58, 143) | 151 (147, 3) |
| mixed | 235.7 (44, 21) | 172 (24, 97) | 238.7 (27, 37) | 180 (38, 78) | 201 (95, 3) |
| month-word | 284.3 (4.3, 8.3) | 250 (4, 35) | 289.3 (2, 7.7) | 268 (8, 19) | 286 (11, 1) |
| sideways | 289 (11.3, 2.3) | 268 (11, 17) | 292.3 (6.3, 4) | 274 (11, 12) | 288 (15, 0) |
| small | 273.3 (23.7, 6.7) | 247 (11, 43) | 270 (20.3, 12.7) | 226 (29, 45) | 247 (55, 0) |

**synth-val-v2 by stratum** (300 crops each): exact text (wrong, none)

| Stratum | CRNN `all` | PP-OCRv6 off the shelf | PP-OCRv6 fine-tuned | VLM crop arm, untrained | VLM crop arm, fine-tuned |
|---|---:|---:|---:|---:|---:|
| dense-panel | 275.3 (22, 5.7) | 239 (9, 48) | 279.7 (12.7, 9) | 257 (19, 22) | 270 (31, 0) |
| embossed | 273.7 (25.7, 4) | 203 (13, 75) | 271.3 (18.7, 13.3) | 197 (43, 55) | 246 (53, 1) |
| glued | 285.7 (16, 3) | 264 (12, 25) | 290 (10.7, 5.3) | 272 (12, 15) | 285 (21, 0) |
| line-pair | 286 (14.7, 4) | 268 (12, 24) | 292 (8.3, 5.7) | 275 (11, 16) | 285 (17, 1) |
| nozzle-rows | 146 (124.7, 26.3) | 73 (37, 190) | 169.3 (81, 51) | 10 (41, 251) | 24 (262, 12) |
| upside-down | 286 (15.3, 0.7) | 262 (9, 23) | 289.3 (10.3, 2.3) | 268 (10, 18) | 280 (23, 0) |
| window | 296.3 (7.3, 0.3) | 283 (7, 12) | 299 (5, 0) | 269 (14, 16) | 285 (18, 0) |
| worn | 241.3 (52.3, 7.3) | 140 (24, 121) | 225 (37.3, 40.7) | 155 (46, 86) | 209 (89, 0) |

**Wrong reads by synth-val-v2's strata** (300 crops each), where a language model could write a plausible digit for a broken one:

| Stratum | CRNN `all` | PP-OCRv6 off the shelf | PP-OCRv6 fine-tuned | VLM crop arm, untrained | VLM crop arm, fine-tuned |
|---|---:|---:|---:|---:|---:|
| dense-panel | 22 | 9 | 12.7 | 19 | 31 |
| embossed | 25.7 | 13 | 18.7 | 43 | 53 |
| glued | 16 | 12 | 10.7 | 12 | 21 |
| line-pair | 14.7 | 12 | 8.3 | 11 | 17 |
| nozzle-rows | 124.7 | 37 | 81 | 41 | 262 |
| upside-down | 15.3 | 9 | 10.3 | 10 | 23 |
| window | 7.3 | 7 | 5 | 14 | 18 |
| worn | 52.3 | 24 | 37.3 | 46 | 89 |
| **all 2,400** | **278** | **123** | **184** | **196** | **514** |

The store by tag and tall crops (right / wrong / none):

| Suite | Group | CRNN `all` | PP-OCRv6 off the shelf | PP-OCRv6 fine-tuned | VLM crop arm, untrained | VLM crop arm, fine-tuned |
|---|---|---:|---:|---:|---:|---:|
| store-val | clean | 26 / 0 / 0 | 26 / 0 / 0 | 26 / 0 / 0 | 26 / 0 / 0 | 26 / 0 / 0 |
|  | dot-matrix | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 | 5 / 1 / 0 | 5 / 1 / 0 |
|  | sideways | 12.7 / 0 / 0.3 | 12 / 0 / 1 | 13 / 0 / 0 | 12 / 0 / 1 | 13 / 0 / 0 |
|  | small-print | 14 / 0 / 0 | 13 / 0 / 1 | 14 / 0 / 0 | 14 / 0 / 0 | 14 / 0 / 0 |
|  | other-face | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
|  | tall | 10.7 / 0 / 0.3 | 10 / 0 / 1 | 11 / 0 / 0 | 10 / 0 / 1 | 11 / 0 / 0 |
| store-train | clean | 44.7 / 0.7 / 2.7 | 44 / 0 / 4 | 48 / 0 / 0 | 46 / 0 / 2 | 48 / 0 / 0 |
|  | dot-matrix | 32.7 / 1.3 / 0 | 25 / 2 / 7 | 31.3 / 1.3 / 1.3 | 30 / 2 / 2 | 33 / 1 / 0 |
|  | sideways | 31.7 / 0 / 0.3 | 29 / 2 / 1 | 32 / 0 / 0 | 31 / 1 / 0 | 32 / 0 / 0 |
|  | small-print | 20 / 0 / 0 | 20 / 0 / 0 | 20 / 0 / 0 | 20 / 0 / 0 | 20 / 0 / 0 |
|  | other-face | 4 / 0 / 0 | 4 / 0 / 0 | 4 / 0 / 0 | 4 / 0 / 0 | 4 / 0 / 0 |
|  | tall | 29.7 / 0 / 0.3 | 27 / 2 / 1 | 30 / 0 / 0 | 29 / 1 / 0 | 30 / 0 / 0 |

**The fine-tuned crop arm's wrong reads against PP-OCRv6 fine-tuned's**, crop by crop (PP-OCRv6's 3 seeds averaged):

| Suite | Reader | Wrong reads | of them, its text exact (the parser's) | of them, kept the wrong way up | The other's read of the same crops: right / wrong / none |
|---|---|---:|---:|---:|---:|
| real-val | VLM crop arm | 13 | 0 | 5 | 12 / 1 / 0 |
|  | PP-OCRv6 | 2.3 | 0 | 0 | 1.3 / 1 / 0 |
| synth-val | VLM crop arm | 367 | 21 | 128 | 184.7 / 118.7 / 63.7 |
|  | PP-OCRv6 | 135.3 | 24.3 | 4 | 16 / 118.7 / 0.7 |
| synth-val-v2 | VLM crop arm | 514 | 33 | 195 | 240.7 / 166 / 107.3 |
|  | PP-OCRv6 | 184 | 38.7 | 5 | 14 / 166 / 4 |

synth-val-v2 by stratum: a date written where the other reader gave none is the fill-in the risk names:

| Stratum | VLM wrong | PP-OCRv6 wrong (mean) | VLM wrong where PP-OCRv6 none | PP-OCRv6 wrong where VLM none |
|---|---:|---:|---:|---:|
| dense-panel | 31 | 12.7 | 8.7 | 0 |
| embossed | 53 | 18.7 | 10 | 0 |
| glued | 21 | 10.7 | 4 | 0 |
| line-pair | 17 | 8.3 | 5 | 0.3 |
| nozzle-rows | 262 | 81 | 47.7 | 3.7 |
| upside-down | 23 | 10.3 | 2.3 | 0 |
| window | 18 | 5 | 0 | 0 |
| worn | 89 | 37.3 | 29.7 | 0 |

**Size and seconds a crop** (both reads of a crop, decision 14; each machine's threads named, since thread counts reorder readers):

| Reader | On disk | Seconds a crop, both reads, cluster | Seconds a crop, laptop | Laptop's runtime |
|---|---:|---:|---:|---:|
| CRNN `all` (seed 0) | 18 MB | 2.9 ms (24 threads of `cn6`) | 28.2 ms | CPU, 4 threads |
| PP-OCRv6 off the shelf | 21 MB | 4.3 ms (24 threads of `cn6`) | 20.6 ms | CPU, 4 threads |
| PP-OCRv6 fine-tuned (seed 0) | 21 MB | 4.2 ms (24 threads of `cn6`) | 20.9 ms | CPU, 4 threads |
| VLM crop arm, untrained | 2.65 GB | 5.12 s (4 threads a server, `cn3`) | not measured |  |
| VLM crop arm, fine-tuned | 2.65 GB | 4.83 s (4 threads a server, `cn3`) | 1.99 s, 1.24 s | CPU, 4 threads, Metal |

The VLM's cluster seconds: each suite's mean seconds a crop (its two reads, one server's own time), averaged over the suites; the laptop's: twice the median read of 40 (20 real-val crops both ways, one server, the first reads warming up), `score_vlm.py crop-speed`. The CTC readers': S10's (`m3-ppocrv6/laptop_ms.py`), batches of 64 on the laptop.
<!-- results:end -->

## What it means

**The GGUF path held for both fine-tunes** (decision 16). Each adapter
moved 196 of the language model's 310 tensors and left all 316 of the
projector's byte-identical, so one projector file serves both, as decision
24 assumed. On the same pixels the Q8_0 file gave the merged HF model's
text on 49 of 50 photos (every expiry the same) and on 367 of 374 crop
reads. All 7 crop reads apart were upside-down reads (none of the 187
upright ones). The bf16 file matched HF closer still (50 of 50, 372 of 374), so
the gap is Q8_0's rounding, not the conversion. Training's own last
validation (bf16 on the GPU, the adapter unmerged) and the GGUF's free
answers agree on 197 of 199 photos and on every tally but one real-val
expiry (right in training, none through llama.cpp): decision 16's hint
turned out to be the result.

**The photo arm: fine-tuning did what it was for.** Free answers,
untrained → fine-tuned: real-val's expiry 124 / 9 / 24 → 151 / 5 / 1,
store-val's 10 / 9 / 11 → 27 / 3 / 0, and on real-val a manufacture date
named where none is printed fell from 103 photos to 4 (S7's untrained
model gave one date as both). On store-val every clean and small-print
expiry is right (13 and 7), sideways reads 5 / 2 / 0, dot-matrix 2 / 1 /
0, and all 4 `other-face` photos answer null. Store-val's 34 photos were
never trained on; store set v2 (S13) says how far this carries.

**Free against constrained: the grammar changed nothing.** The fine-tuned
model writes the training target's own form, so on all 199 photos its
constrained answer is its free one, and so is its confidence to the last
digit (decision 25 reads the raw softmax). The grammar mattered for the
untrained model (S7b: every none made a read, about half of them wrong);
fine-tuning removed the failure it was there for. It costs no time either:
17.0 s a real-val photo held to it, 16.6 free, on 8 threads of `cn2`.

**R4 for the photo arm is 0.621**, set by store-val, where one wrong read
is allowed: at it store-val keeps 26 / 0 / 4, its 3 wrong reads gone for
1 right one, and real-val 151 / 3 / 4.

**The crop arm: fine-tuning makes it read more, and guess more.** Exact
text rises on every suite (real-val 164 → 170, synth-val-v2 1,703 →
1,884, store-train 150 → 162), but the model stops saying it can't read:
its nones nearly vanish (synth-val-v2 479 → 14) and most of them become
wrong dates (196 → 514). The worst print shows it plainest: nozzle rows
41 → 262 wrong for 14 more right, synth-val's dot-matrix 58 → 147 wrong.
A transcription target never rewards an empty answer, so the fine-tune
learnt to always write a date.

**Against the small readers, the fine-tuned crop arm loses** on every
public suite. Real-val: 170 exact against PP-OCRv6 fine-tuned's 181.3 and
the CRNN's 179.7 (11 crops, well past the 3 that invisible pixel changes
move), wrong reads 13 against 2.3. Synth-val-v2: 1,884 against 2,116,
wrong 514 against 184. The plan's risk, that a language model writes a
plausible digit for a broken one, is real and too mild: of its 514 wrong
reads on synth-val-v2, PP-OCRv6 reads 241 right (the mean of its 3 seeds),
166 wrong too and only 107 as none. So it doesn't only fill in what nobody
can read; it misreads print the small reader gets. On real-val PP-OCRv6
reads 12 of its 13 wrong crops right on every seed. On the store it ties
them: store-val 59 / 1 / 0 against PP-OCRv6's 60 / 0 / 0 (its one wrong
read a dot-matrix crop the untrained arm misread too), store-train 137 /
1 / 0, the most right of any reader, but store-train's crops are in every
trained reader's data.

**Not the turn.** Decision 14 trusts upside-down print to make no date,
so the parser can pick the turn. That holds for the CTC readers, not for
the VLM: it writes a date from an upside-down crop too (untrained as
well), so decision 14 picks between its two reads by confidence alone.
The fine-tuned arm kept the upside-down read on 40 of real-val's 187
crops (untrained 15, PP-OCRv6 fine-tuned 1). With the right-way-up
read alone, which no reader can know, its wrong reads would fall only
from 13 to 11 on real-val and from 514 to 470 on synth-val-v2. The turn
costs a little; the reading is the cause.

**R4 for the crop arm is 0.654**: real-val 167 / 3 / 13, store-val 58 /
1 / 1. A threshold keeps its wrong reads under the cap only by turning 13
of real-val's dates into nones, where PP-OCRv6 fine-tuned reads 179 /
2.3 / 1.7 with none (the CTC readers' R4 is S12's: 0 for each run of
PP-OCRv6 fine-tuned, [`m3-pipeline`](../m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation)).

**Against what we expected.** The photo arm fine-tuned: real-val high
and store-val high, yes (151 of 158, 27 of 30); sideways up, yes (2 → 5
of 7); dot-matrix middling, 2 of 3 as before, its none now a wrong
read; few `other-face` wrong reads, none (all 4 null). Derived expiries aren't split out in the photo arm's records:
S12 scored them. Validation holds one, on store-val, and the fine-tuned
photo arm reads it right; the pipeline doesn't. The crop arm fine-tuned, and the reading guess: store-val
about PP-OCRv6 fine-tuned, yes (59 against 60); sideways up, yes (13 of
13 on store-val). Dot-matrix up: on synth-val 54 more exact texts but 89
more wrong, and on store-val's dot-matrix crops the same 5 / 1 / 0 as
untrained. Better on month words and rare formats: no, month words 286
against PP-OCRv6's 289.3. More wrong reads on worn print: yes, and on
every stratum (worn 89 against 37.3, nozzle rows 262 against 81).

**Cost.** 2.65 GB on disk (the Q8_0 model 1.83 GB, the projector 0.82 GB)
against PP-OCRv6's 21 MB, 126 times; a crop read both ways in 2.0 s on
the laptop's CPU at 4 threads (1.2 s on Metal) against PP-OCRv6's
20.9 ms, about 95 times; 4.8 s on the cluster at 4 threads a server.

**So:** fine-tuning makes the VLM a good reader of whole photos, and the
photo arm is the row S12 sets against the pipeline ([table 2](../m3-pipeline/README.md#s12-the-pipeline-end-to-end-on-validation)).
At its R4 it reads store-val 26 / 0 / 4, against the pipeline's
24 / 1 / 5 at R6. On crops it is not the
upper bound the plan expected: the 21 MB fine-tuned PP-OCRv6 reads print
better, with fewer wrong dates, at a hundredth of the size. One seed an
arm, so neither arm's spread is known.
