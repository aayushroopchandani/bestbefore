# BestBefore

**Reading expiry dates on product packaging, and knowing before the photo
is taken whether the date will be readable.**

BestBefore reads expiry dates from photos of real product packaging, the
dot-matrix print on curved caps, sideways stamps and tiny lines that
off-the-shelf OCR misses. It grows out of Scanify, a stock app built for a
retailer whose inventory system has no expiry dates, and replaces that
app's hand-written rules with trained models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/detector_progress_dark.png">
  <img alt="Line chart of the expiry dates each milestone's detector finds, on photos no model trained on. On store photos: M1 20 of 68, M2 46 of 68, M2b 65 of 68. On the public ExpDate test: M1 637 of 665, M2 662 of 665, M2b 664 of 665. Over three training runs the store counts range from 20 to 30 for M1, 46 to 51 for M2, 62 to 65 for M2b. The price: 0.02, 0.17 and 0.60 false boxes a store photo." src="docs/assets/detector_progress_light.png">
</picture>

<sub>The public benchmark looked nearly solved from the start, but in real
stores the first detector found fewer than a third of the dates. Two
milestones later that gap is nearly closed. The price is more false boxes,
0.60 a photo against 0.02, for the date reader to reject.</sub>

The project covers the full pipeline, from data to deployment:

| | What it is | Where it stands |
|---|---|---|
| **Date detector** | a small YOLO11, trained on public photos, 200,000+ generated ones and real photos of Indian products | **done:** finds 65 of 68 expiry dates in new store photos |
| **Live boxes** | that detector running inside a phone's browser, on the live camera | **working, being tuned:** 4 detections a second on an Android phone |
| **Date reader** | reads each date and tells the expiry from the manufacture date; three are compared: a CRNN written from scratch, PP-OCRv6 small fine-tuned for the phone, and the vision-language model Qwen3-VL-2B | **built, training queued:** before any training, PP-OCRv6 small reads 78 of 81 store expiries from hand-drawn boxes, none wrong; the old app reads 57 of them from the whole photo |
| **Readability checker** | small enough for the live camera, it warns staff before they take a photo that can't be read | **next** |

Models train on a university GPU cluster. Every result is measured on
real store photos held out from training, against baselines, and broken
down by failure type (dot-matrix, sideways, small print):
[the detector's results](#m2b-result-store-photos-find-65-of-68-new-store-expiries-with-more-false-boxes).

![Twelve expiry dates cropped from product photos: dot-matrix print, a curved cap, faint ink, an out-of-focus date, an expiry printed above a production date, a month written as a word, a curved jar, a date under a lot code, low contrast, and three clean prints](docs/assets/expdate_dates.jpg)

<sub>Expiry dates from the ExpDate test set, each hard to read in a
different way. Photos: ExpDate (KIST, CC BY 4.0), cropped.</sub>

### What sets it apart

- **Rules before results.** Each milestone's plan writes its decision
  rules as code, and its predictions in plain words, before any GPU time
  is spent. Validation photos make every choice, the test sets are scored
  once, and predictions that failed are reported as failed.
- **Labels from the ink.** The synthetic generator knows every glyph it
  draws, so each box is the tight rectangle round that text's ink after
  bending, turning and shrinking. No box is estimated.
- **A fair ablation.** M2's six arms each change one thing, the training
  data or the input size, and each trains on the same budget of 2.56
  million images, under one recipe, with three seeds.
- **A GPU queue that runs itself.** Slurm jobs wait in a queue that can
  take days while the code is still being written. Once running, they
  share one task list through atomic claims, stop stalled runs and submit
  their own replacements.
- **Every number traceable.** Each run records its settings, git commit,
  seed and library versions, and each training run the hashes of the data
  it trained on. Each generated photo comes from its own seeded random
  generator, and each report is written by a script from the records
  alone.
- **Leaks hunted down.** A perceptual-hash search over all 13,625 ExpDate
  photos, checked by eye, found one validation photo reused as the
  background of 14 synthetic training photos. They leave training from M2
  on.
- **Private photos stay private.** The retailer's photos are never
  committed or published, and the store test set never leaves the
  laptop. It was frozen by its hash before any training on store photos.

---

## Where this started

During an internship at a pet-supplies retailer, I built **Scanify**, a
stock-taking app. The retailer's inventory system has no expiry dates, so
staff photograph each pack and the app reads two things from the photo:
the barcode (`zxing-cpp`) and the printed expiry date (`RapidOCR`
followed by a hand-written, rule-based date parser). BestBefore's models
are meant to take over that reading.

Measured on the store photos, the rules got a long way, then hit a wall:

| | Photos |
|---|---:|
| Expiry read right | 32 of 44 |
| Expiry missed | 12 |
| Expiry read wrong | 0 |

Every miss came from **reading** the print, not from parsing the text:
the parser extracted every date the OCR returned. The misses were
dot-matrix print on curved caps and jar bottoms, dates stamped sideways,
small print, and a few large, clear "Best Before" lines the OCR skipped
entirely.

A blur score (variance of the Laplacian) was tried as an early warning
and **did not** predict failures: photos that were read and photos that
were missed scored the same. It measured how much fine detail was in the
frame, not whether the date could be read.

BestBefore replaces the hand-written rules with trained models, starting
exactly where the rules ran out.

---

## How it fits together

### In the store

The detector draws its boxes on the live camera preview, and the checker
runs beside it, so staff are told to move closer or turn the pack
**before** taking the photo. Once a photo is taken, the detector finds the
dates and the reader reads them.

```mermaid
flowchart TD
    CAM["Phone camera<br/>live preview"] --> CHK{"Readability<br/>checker"}
    CAM --> LIVE["Live date boxes<br/>on the preview"]
    CHK -- "unlikely to read" --> WARN["Warn: move closer,<br/>turn the pack"]
    WARN --> CAM
    CHK -- "looks readable" --> SHOT["Photo taken"]
    SHOT --> DET["Date detector<br/>finds every date"]
    SHOT --> BAR["Barcode decoder"]
    DET --> READ["Date reader<br/>reads each date,<br/>picks the expiry"]
    READ --> INV["Inventory record"]
    BAR --> INV
    class DET built
    class READ,LIVE now
    class CHK planned
    classDef built fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef now fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
    classDef planned stroke-dasharray:5 4
```

<sub>Green: built and measured. Amber: in progress (M2c and M3). Dashed:
still to build (M4 and M5).</sub>

### How the models are built

Each model starts from public data, adds what this project makes or
collects, and hands its output to the next one.

```mermaid
flowchart TD
    subgraph pub["Public: ExpDate"]
        PROD[("Products<br/>1,767 real +<br/>11,858 synthetic photos")]
    end
    subgraph own["Made or collected here"]
        GEN["Synthetic generator<br/>M2: 52,100 photos<br/>M2b: gen-v2,<br/>200,000 photos"]
        STORE[("Store sets v1 and v3<br/>private, split<br/>by pack design")]
    end
    PROD --> DET["Date detector, YOLO11<br/>M1: ExpDate<br/>M2: + generated dates<br/>at 1,280 px<br/>M2b: + store photos,<br/>larger sizes tried"]
    GEN --> DET
    STORE -- "M2b" --> DET
    DET --> READ["Date reader, M3<br/>CRNN, PP-OCRv6 small<br/>or Qwen3-VL-2B;<br/>expiry told from mfg"]
    PROD -- "date crops,<br/>with their text" --> READ
    GEN -- "676,218 crops,<br/>exact text" --> READ
    STORE -- "410 crops" --> READ
    DET --> LIVE["Live date boxes, M2c<br/>ONNX, in a phone<br/>browser"]
    READ --> DMG["Damaged copies, M4<br/>each labelled: does<br/>the reader still<br/>read it right?"]
    DMG --> CHK["Readability checker, M4"]
    CHK --> PHONE["ONNX, quantised, M5<br/>runs in a phone browser"]
    LIVE -. "the same<br/>camera loop" .-> PHONE
    class DET built
    class READ,LIVE now
    class DMG,CHK,PHONE planned
    class STORE private
    classDef built fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef now fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
    classDef planned stroke-dasharray:5 4
    classDef private fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
```

The reader trains on date crops whose text is known: ExpDate's
transcriptions, the generator's own record of every token it drew, and
the store's dates, each typed in and checked against its photo. ExpDate's
Date and Components sets are left out: they are labelled one part at a
time (day, month, year), not as a printed line.

The checker learns from the reader itself. Each damaged copy is labelled
by whether the reader still gets the date right, so the checker learns
what actually makes reading fail, rather than a proxy like blur.

### The synthetic generator

ExpDate's dates are upright, mostly numeric and fairly large; the
store's are often sideways, spelt out (`December 2026`) and small. So the
generator draws those kinds of date onto real pack photos, one block of
text at a time:

```mermaid
flowchart TD
    subgraph blocks["Each of 1 or 2 blocks"]
        TXT["Text<br/>41 date formats,<br/>keywords, lot codes,<br/>prices as decoys"]
        STY["Print style<br/>solid, dot-matrix,<br/>label or embossed"]
        BIG["Render at 4×<br/>one ink mask per token"]
        WARP["Bend and turn<br/>tilt, sideways,<br/>can or cap"]
        SHR["Shrink to print size<br/>soft, as a camera<br/>sees it"]
        INK["Place and blend<br/>on a plain free spot;<br/>too faint: inked again"]
        TXT --> STY --> BIG --> WARP --> SHR --> INK
    end
    BG[("ExpDate training photo<br/>a real pack surface")] --> INK
    INK --> CAM["Camera effects<br/>on the whole photo<br/>defocus, motion, noise,<br/>glare, dim light, JPEG"]
    CAM --> JPG["the photo"]
    CAM --> LBL["YOLO labels<br/>boxes from the ink"]
    CAM --> SIDE["a JSON line<br/>every choice made,<br/>each date's role<br/>and value"]
```

- **Dot-matrix from any font.** The renderer samples a font on a grid 7 or
  9 dots tall and draws a dot wherever the text covers at least 40% of a
  cell. At 5 rows the digits garbled, so 5 was dropped
  ([`experiments/m2-dot-rows`](experiments/m2-dot-rows/README.md)).
- **Dates among look-alikes.** Panels print the date in the same font as
  prices, weights and batch codes, so the model has to learn what a date
  says rather than how it stands out.
- **Fonts held out.** 16 font families draw the training photos; 4 others
  draw only the validation photos, so a score there can't come from
  memorised fonts.
- **Same photo, however it is split.** Photo `i` of a set is drawn from
  its own generator, seeded `[set_seed, i]`, and every share and range
  lives in one frozen spec whose SHA-256 goes into every manifest. One
  24-CPU job made M2's 52,100 photos in 328 seconds.

### Laptop, cluster and GitHub

Code is written and tested on a laptop, training runs on the university
cluster's H100s, and the retailer's photos stay where the rules allow. A
milestone moves between them like this:

```mermaid
sequenceDiagram
    participant L as Laptop
    participant G as GitHub
    participant C as Cluster (Slurm)
    L->>C: day one: GPU jobs submitted, held
    L->>G: plan, code and tests
    G->>C: pulled on the login node
    Note over C: CPU job: generate and derive the photo sets
    L->>C: from M2b: store training copies,<br/>renamed, metadata stripped
    Note over C: GPU jobs released: the chain<br/>trains, scores and decides
    C->>L: run records and weights
    Note over L: the store test set scored once, on the CPU
    L->>G: report, aggregate numbers only
```

Store photos never went to the cluster until M2b, and the test set (v2)
never does: it is scored on the laptop's CPU. The training copies of v1
and v3 go upright and renamed (`v1-0001.jpg`), in sRGB with every bit of
metadata dropped (20 of v1's photos carried a GPS position), into a
folder only the owner can read. The map back to the photos' names stays
on the laptop. From M3, a small file of each numbered photo's date values
goes beside them, and the store's date crops are cut on the cluster into
folders only the owner can read.

### The GPU work queue

The queue for the cluster's 4 H100s is first come, first served, and
waits of days are normal. So each milestone submits its GPU jobs **held**
on day one, before the code exists: a released job keeps its place in
line, and the job script reads the chain's code only when it starts.
Every GPU job then runs the same loop over one shared task list:

```mermaid
flowchart TD
    START(["GPU job starts"]) --> PICK{"Next task?"}
    PICK -- "ready, not done,<br/>not claimed, and twice<br/>its estimate fits in<br/>the time left" --> CLAIM["Claim it with os.mkdir<br/>atomic: of two jobs,<br/>one wins"]
    CLAIM --> RUN["Train or score it<br/>no progress for 2 hours:<br/>stopped; failed twice:<br/>left for a person"]
    RUN --> DEC["Write each decision<br/>whose inputs are now<br/>complete: loader,<br/>pilot gate, detector"]
    DEC --> PICK
    PICK -- "none" --> LEFT{"Tasks left?"}
    LEFT -- "yes" --> REPL(["Submit its own<br/>replacement, held<br/>if nothing is ready"])
    LEFT -- "no" --> FREE(["Exit, freeing the GPU"])
```

A claim whose job Slurm no longer lists is taken over, even one left by
the same job before a requeue after a node failure. M2's chain took its
three decisions on its own as their inputs arrived: the data loader (8
workers, within 2% of the fastest), the pilot gate (a short run had to box
half of the generated validation dates before about 30 GPU-hours went to
the generated arms; it boxed 97%) and the M2 detector.

Holding a place has a limit, found the hard way: the cluster cancelled
M3's two held jobs after 18 days (why isn't known), so M3's job joined the
queue once its code was ready.

### How a result is earned

```mermaid
flowchart LR
    PLAN["Plan<br/>decision rules as code,<br/>predictions in writing"] --> TRAIN["Train<br/>every run records<br/>commit, seed, data"]
    TRAIN --> CHOOSE["Choose<br/>on validation<br/>photos only"]
    CHOOSE --> TEST["Test once<br/>ExpDate test and the<br/>frozen store set"]
    TEST --> REPORT["Report<br/>by a script, from the<br/>records, by failure tag"]
```

Baselines A and B are scored on the same test photos, and every number in
a report is read from the run records, so a result can't drift from the
runs behind it.

---

## Measuring success

Success is a results table **broken down by failure type**, not one
headline number. Each store photo carries one tag: `dot-matrix`,
`sideways`, `curved`, `small-print`, `other-face` (the date is on another
side of the pack) or `clean`.

| Model | Metric |
|---|---|
| Date detector | recall and mAP@0.5; on store photos, was the expiry found (IoU of at least 0.5)? |
| Date reader | exact day, month and year (month and year when the pack prints no day). **Wrong reads are counted separately from no reads.** |
| Readability checker | AUROC for "will be read right", plus agreement with OCR accuracy on SmartDoc-QA and with sharpness ratings on SPAQ |

A wrong date is worse than no date. Reading `08/2027` as `08/2021` would
mark a whole batch as expired, while a missed date only means typing it in.

### Baselines

Every model has to beat both of these on the same photos:

- **A. RapidOCR off the shelf, plus a simple date regex.** Public and
  reproducible by anyone.
- **B. Scanify's reader**, the rule-based system above, called from its
  own repository.

M3 adds a third, for the reader only:

- **C. The M2b detector feeding PP-OCRv6 small's recogniser, untrained**,
  through M3's own parser and rules. The fine-tuned reader against C is
  what training the reader adds.

---

## Roadmap

```mermaid
flowchart LR
    M0["M0<br/>Data and<br/>test set"] --> M1["M1<br/>Date<br/>detector"]
    M1 --> M2["M2<br/>Synthetic<br/>generator"]
    M2 --> M2b["M2b<br/>Store photos,<br/>bigger detector"]
    M2b --> M3["M3<br/>Date<br/>reader"]
    M2b --> M2c["M2c<br/>Live boxes on<br/>the phone"]
    M3 --> M4["M4<br/>Readability<br/>checker"]
    M4 --> M5["M5<br/>On the<br/>phone"]
    M2c -.-> M5
    class M0,M1,M2,M2b done
    class M2c,M3 now
    class M4,M5 planned
    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef now fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
    classDef planned stroke-dasharray:5 4
```

| | Milestone | Done when | Status |
|---|---|---|---|
| M0 | Data and test set | baseline table on ExpDate and on the store photos, by tag | **done** 2026-10-21 |
| M1 | Date detector | recall and mAP@0.5 on ExpDate test; expiry found on store photos | **done** 2026-10-21 |
| M2 | Synthetic generator | an ablation showing what synthetic data adds on the store photos | **done** 2026-10-28 |
| M2b | Store photos and a bigger detector | the M2b detector scored once on store set v2, by tag, cause and seen or unseen pack design, next to M1 and M2 | **done** 2026-11-21 |
| M2c | Live date boxes on the phone | the app matches the detector it runs, and its speed is measured on a real phone | **in progress** |
| M3 | Date reader | end-to-end date accuracy vs baselines A, B and C, by tag | **in progress** |
| M4 | Readability checker | AUROC on held-out copies; SmartDoc-QA and SPAQ agreement; store photos | planned |
| M5 | On the phone | size, latency per frame, accuracy kept after quantising | planned |

### M0: what the data showed

ExpDate was downloaded, checked, measured and converted to YOLO format.
Looking at the data turned up three things that shaped every milestone
since:

- **The dates are small.** In real photos the median date box covers
  0.45% of the frame, about 16 px tall at YOLO's default 640 px input.
  M1 compared 640 and 1,280 px; from M2 on, the detectors read 1,280.
- **ExpDate has almost no sideways dates** (0% of real date boxes), and
  half its test set uses the Korean `YYYY.MM.DD` format. So the M2
  generator draws sideways dates and the Indian formats seen in stores
  (`April 2031`, `20260518`, `MM/YYYY-MM/YYYY` ranges).
- **The synthetic photos pair PROD and EXP dates at random,** so they
  teach where dates are, not which one is the expiry.

![Three handheld product photos with the expiry date boxed, each date zoomed in below; the dates cover 0.15%, 0.17% and 0.25% of the photo](docs/assets/expdate_small_dates.jpg)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/date_box_sizes_dark.png">
  <img alt="Histogram of date box heights at 640 px input. Real photos peak sharply around 14 to 16 px with a median of 16 px; synthetic photos spread much wider with a median of 27 px. Almost no boxes fall under 8 px." src="docs/assets/date_box_sizes_light.png">
</picture>

<sub>Synthetic dates are bigger, and so easier, than real ones. That is
why M1 keeps the real photos in training and measures what the
synthetic ones add. Photos: ExpDate (KIST, CC BY 4.0), boxes drawn and
cropped.</sub>

Details: [`docs/datasets.md`](docs/datasets.md).

### M0 result: the baselines to beat

Both readers were scored on the frozen store test set (87 photos with an
expiry in frame) and on ExpDate's test split, with one rule: **right** is
the exact date (month and year when the pack prints no day), **wrong** is
any other date, **none** is no date.

| Store photos | n | A right | A wrong | A none | B right | B wrong | B none |
|---|---:|---:|---:|---:|---:|---:|---:|
| sideways | 16 | 6 | 5 | 5 | 9 | 0 | 7 |
| dot-matrix | 21 | 7 | 0 | 14 | 7 | 0 | 14 |
| small-print | 17 | 14 | 2 | 1 | 16 | 0 | 1 |
| clean | 33 | 22 | 5 | 6 | 28 | 2 | 3 |
| **all** | **87** | **49** | **12** | **26** | **60** | **2** | **25** |
| **ExpDate test** | **655** | **502** | **28** | **125** | **57** | **6** | **592** |

A is RapidOCR plus a date regex, taking the latest date found. B is
Scanify's reader; this harness reproduces Scanify's own measurement on
its 44 photos exactly (32 right, 0 wrong, 12 none). Full table and run
records: [`results/m0_baselines.md`](results/m0_baselines.md).

What it shows:

- **On the store photos, Scanify's rules pay off.** B reads 60 of 87
  and gets only 2 wrong (both a `19th December 2026`: its rules skip the
  ordinal and answer the month's last day). A reads 49 and gets 12
  wrong, every one an earlier date taken for the expiry: OCR missed the
  real one, or the pack prints only a mfg date and a shelf life.
- **On ExpDate, the order flips: A reads 502 of 655, B only 57.** B's
  OCR does see the dates: of the 448 photos A read right and B returned
  nothing for, 412 have the true date in B's own OCR text. But B's rules were written for Indian
  packs and expect an "EXP" label or an Indian format, so an unlabelled
  Korean `2021.08.03` gets "none". Hand-written rules fit the photos they
  were written for.
- **Dot-matrix is the wall for both:** 7 of 21, and the 14 others give
  no date at all, because the OCR finds no date text. That is a reading
  problem, which is what M3's trained reader is for.
- **The bar for M3:** beat B's 60 of 87 on the store photos without
  more wrong reads, and beat A on ExpDate.

### M1 result: a detector that finds ExpDate's dates, not yet the stores'

A small YOLO (`yolo11n`, 640 px), fine-tuned on ExpDate on the university
cluster's H100s. The model size, input size, training data and confidence
threshold were all chosen on validation photos; each test set was scored
once, with three training seeds.

| Expiry dates found | ExpDate test | Store photos |
|---|---:|---:|
| the M1 detector (seed 0) | 637 of 665 | 18 of 81 |
| mean of 3 seeds | 97.1% | 26.7% |

By store failure tag (mean of 3 seeds): dot-matrix 73%, clean 23%,
sideways 0 of 15, small print 0 of 15. The boxes it does keep are
nearly all real dates: precision 0.97 to 0.99 on ExpDate, 0.93 to 0.95 in
the stores.

The gap is the finding. ExpDate's dates are numeric, upright and fairly
large, and the detector learned exactly that:

- **Sideways dates:** none in ExpDate, none found.
- **Month written as a word** (`December 2026`): 6% of ExpDate's real
  dates and 48% of its synthetic ones, all three-letter abbreviations
  (`DEC`), against 26 of the 66 upright store expiries, most of them full
  names. The detector finds 3% of the store's.
- **Print size:** numeric store dates are found 87% of the time when
  printed at ExpDate's size, 12% when under 1.5% of the photo.

That sets M2's job: synthetic dates that are sideways, month-named and
small, and a larger input (or tiles) for small print, judged on the store
photos by tag. Full report:
[`results/m1_detector.md`](results/m1_detector.md); the analysis of the
misses: [`experiments/m1-store-misses`](experiments/m1-store-misses/README.md).

### M2 result: generated dates double the store expiries found, but not the sideways ones

The same small YOLO, retrained on six kinds of training data, each with
the same budget of 2.56 million training images and three seeds: M1's
data (`base`); plus ExpDate's photos turned 90° or 270° (`rot`); plus
50,000 photos with generated dates drawn onto ExpDate's training photos
(`gen`); both (`gen-rot`); both at a 1,280 px input (`gen-rot-1280`); and
10,000 generated photos instead of 50,000 (`gen10k`). The generator draws
dates in solid, dot-matrix, label and embossed print, in Indian formats
with the month as a word or a number, small, sideways, tilted and on
curved surfaces, then adds blur, noise, glare and uneven light. Every box
comes from the ink it drew. A rule written before any run chose the M2
detector on validation photos: `gen-rot-1280`, seed 0. ExpDate test and
the store photos were each scored once, afterwards.

```mermaid
flowchart TD
    subgraph pools["Training pools"]
        REAL[("ExpDate real<br/>937 photos")]
        SYN[("ExpDate synthetic<br/>11,844 photos")]
        TURN[("Both, turned<br/>90° or 270°")]
        GEN[("Generated<br/>50,000 photos")]
    end
    pools -- "every arm: the same<br/>2.56 million images<br/>budget, 3 seeds" --> arms
    subgraph arms["6 arms, 18 runs"]
        BASE["base<br/>M1's data<br/>0.560"]
        ROT["rot<br/>+ turned<br/>0.881"]
        GENA["gen<br/>+ generated<br/>0.817"]
        GENROT["gen-rot<br/>+ both<br/>0.956"]
        WIN["gen-rot-1280<br/>+ both, 1,280 px<br/>0.989"]
        G10["gen10k<br/>10,000 generated × 5<br/>0.800, side question"]
        BASE ~~~ GENROT
        ROT ~~~ WIN
        GENA ~~~ G10
    end
    arms --> SUITE["Validation suite<br/>guard: ExpDate<br/>validation<br/>hard: its dates turned,<br/>its dates halved, and<br/>generated dates in<br/>held-out fonts"]
    SUITE --> RULE{{"Rule fixed before any run<br/>no loss on the guard, then<br/>the best mean score on the<br/>hard sets; within 0.01,<br/>the cheapest"}}
    RULE --> PICKED["The M2 detector<br/>gen-rot-1280, seed 0"]
    PICKED --> ONCE["Scored once<br/>ExpDate test: 662 of 665<br/>store photos: 39 of 81<br/>M1's detector: 637 and 18"]
    class WIN,PICKED win
    classDef win fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
```

<sub>Each arm's number is its score: mean mAP@0.5 for dates over the three
hard validation sets (3 seeds). `gen10k` answers a side question, whether
more distinct generated photos help (they do, by 1.6 points), and was
never a candidate.</sub>

| Expiry dates | ExpDate test, found | Store photos, found | Store, boxed at any confidence | Store precision |
|---|---:|---:|---:|---:|
| the M1 detector (seed 0) | 637 of 665 | 18 of 81 | 43 | 0.950 |
| M1, mean of 3 seeds | 646 | 21.7 | 45 | 0.939 |
| the M2 detector (seed 0) | 662 of 665 | 39 of 81 | 69 | 0.902 |
| M2 (`gen-rot-1280`), mean of 3 seeds | 662.7 | 46 (39 to 53) | 70.3 | 0.910 |

By store failure tag (mean of 3 seeds), M1 then M2: sideways 0 then 2.7
of 15, dot-matrix 14.7 then 19 of 20, small print 0 then 5.3 of 15, clean
7 then 19 of 31.

Every arm on the store photos, next to M1:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#3b82f6, #d97706"}}}}%%
xychart-beta
    title "Store expiry dates, of 81 (mean of 3 seeds)"
    x-axis ["M1", "base", "rot", "gen", "gen-rot", "gen10k", "gen-rot-1280"]
    y-axis "Expiry dates" 0 --> 81
    bar [21.7, 27, 26.3, 38.3, 33.7, 37, 46]
    line [45, 43, 45.7, 52.7, 55, 49, 70.3]
```

<sub>Bars: found at each run's own threshold. Line: boxed at any
confidence. The rule, which never saw a store photo, picked the arm that
finds the most. The gap between line and bars is dates the model sees but
doubts; M2b goes after it.</sub>

What it shows:

- **The generated dates are what helps.** With them (`gen` against
  `base`), clean store expiries go from 9.3 to 18.3 of 31, and full month
  names (`December 2026`) from 1 to 6.7 of 19. ExpDate's photos turned
  add nothing on the store photos (`rot` 26.3 of 81, `base` 27).
- **Small print moved only at 1,280 px:** 5.3 of 15 small-print expiries,
  against 0 to 0.7 for every 640 px arm.
- **Nothing was lost on ExpDate:** the M2 detector finds 662 of 665 test
  expiries (M1's: 637), and every arm keeps a validation mAP@0.5 for
  dates of 0.990 to 0.995.
- **The M2 detector is its arm's weakest seed on the store photos:** 39
  of 81, where its arm's seeds range from 39 to 53. The seed was fixed
  before any run, so it stays; the spread says the store set is too small
  to tell seeds apart.

Where it doesn't beat M1:

- **Sideways dates are almost unsolved:** 2.7 of 15 store expiries,
  though ExpDate's validation photos turned sideways are found almost
  every time (`rot`: 183.7 of 187). Neither turned ExpDate photos nor
  generated sideways dates look like the store's sideways dates to the
  model; why is the next thing to find out.
- **More false boxes:** precision 0.910 against M1's 0.939, and 0.11
  false boxes a photo against 0.03. That is the price of a threshold
  chosen for recall.
- **The threshold still cuts many store dates:** 70.3 expiries get a box
  at some confidence, 46 are kept.
- **Predictions written before any run:** turned photos lifting sideways
  dates "a lot" (`rot`) and generated plus turned ones lifting them "the
  most" (`gen-rot`) both failed on the store photos. Month words "up a
  lot" held on generated validation photos (296.3 of 300 for `gen`) but
  only partly on the store (6.7 of 19 full names). Small print "up" with
  the generated photos held only at 1,280 px. "No loss on ExpDate" held
  for every arm.

The store set is small (15 sideways and 15 small-print expiries), and
M1's store result chose what M2 aimed at, so these store numbers are a
somewhat optimistic estimate for a new store. Full report, with every
arm by tag and by cause:
[`results/m2_detector.md`](results/m2_detector.md); the plan and every
slice's record:
[`docs/m2-synthetic-generator.md`](docs/m2-synthetic-generator.md).

### M2b result: store photos find 65 of 68 new store expiries, with more false boxes

The M2 detector finds 39 of the store's 81 expiry dates. Of the other 42,
30 get a box below its threshold and 12 none at all. The store gallery
showed why: a threshold chosen on ExpDate, layouts the generator never
drew, generated dates about 1.7 times bigger than the store's, and a few
pack designs behind many of the photos. Since the retailer's owner
allowed training on the store photos (2026-10-28), M2b went after all of
it at once: it fine-tunes on the store photos themselves, draws the
missing layouts, tries bigger models and picks the threshold on store
photos. Rules written before any run chose on validation photos; then a
new store set, v2 (99 photos, frozen before any training on store photos
and never copied to the cluster), and ExpDate test were each scored once.

```mermaid
flowchart TD
    subgraph step1["Step 1: public data"]
        N1["n1280<br/>M2's winning arm,<br/>reused"]
        S1["s1280<br/>yolo11s,<br/>3 seeds"]
        M1P["m1280<br/>yolo11m probe;<br/>R1 gave it<br/>3 seeds"]
    end
    subgraph step2["Step 2: store photos"]
        MIX["Each epoch:<br/>20% store photos,<br/>design-balanced,<br/>turned 4 ways;<br/>80% replay: ExpDate,<br/>turned copies, gen-v2"]
        RECIPES["Recipes on n:<br/>ft, or ft2 in<br/>two stages; R2: ft<br/>side arm: ft-gen50k"]
    end
    CTRL["Control: no training<br/>M2's weights, with a<br/>threshold set on<br/>store photos; its<br/>seeds set the band"]
    step1 --> step2
    step2 --> RULES{{"Rules R1 to R3<br/>best on v1-val,<br/>nothing forgotten;<br/>within the noise<br/>band, the cheapest"}}
    CTRL --> RULES
    RULES --> ADD["R3 chose n1280-ft;<br/>R4 kept no add-on:<br/>3-seed ensemble,<br/>test-time rotation,<br/>1,536 px input"]
    ADD --> FINAL["The M2b detector<br/>n1280-ft, seed 0,<br/>scored once on<br/>the laptop<br/>store set v2: 65 of 68<br/>ExpDate test: 664 of 665<br/>M2's detector:<br/>46 and 662"]
    class CTRL control
    class FINAL win
    classDef control stroke-dasharray:5 4
    classDef win fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
```

The generator's second version, gen-v2, draws what the store gallery
showed and M2 never drew, and sizes each untilted block from the store's
own date sizes. A tilted block is sized by its digits instead, since the
store has no tilted dates to copy and a box round tilted text measures
the tilt. Every new feature is off in M2's spec, which keeps its hash, so
M2's photos still come out byte for byte (tests check it). Details:
[`docs/datasets.md`](docs/datasets.md).

```mermaid
mindmap
  root((gen-v2))
    Layouts
      Upside-down print
      A keyword glued to its date
      Two dates on one line
      Dense stacked panels
    Print
      Light laser marks on a dark window
      Missing rows of dots
      Worn, half-rubbed ink
    Words around dates
      Import dates and their keywords
      Barcode digits
      Unit prices
    Size
      Drawn from the store's own date sizes
```

Each milestone's detector is seed 0 of its arm, declared before any run,
and each is cut at its own threshold: M1's chosen on ExpDate validation
(M1 also reads 640 px, the others 1,280 px), M2's on ExpDate's real
validation sets, and M2b's on the store's validation photos. The table
compares them on store set v2 and ExpDate test only: store set v1 trained
M2b, so it can't judge it.

| Expiry dates found | Store set v2 | precision | AP | ExpDate test | precision | mAP@0.5 |
|---|---:|---:|---:|---:|---:|---:|
| the M1 detector (`n640`) | 20 of 68 | 0.956 | 0.440 | 637 of 665 | 0.987 | 0.993 |
| the M2 detector (`gen-rot-1280-s0`) | 46 of 68 | 0.871 | 0.703 | 662 of 665 | 0.988 | 0.995 |
| M2's weights at the store threshold | 58 of 68 | 0.418 | 0.703 | not scored | | |
| **the M2b detector** (`n1280-ft-s0`) | **65 of 68** | 0.761 | **0.895** | **664 of 665** | 0.898 | 0.995 |

<sub>Precision is the share of kept boxes that are dates, over all the
dates on the photos. AP@0.5 for dates is the project's own; it agrees with
Ultralytics' mAP within 0.0005 on ExpDate validation, and no threshold
moves it. M2's weights at the store threshold are the M2 detector's own
network cut where M2b's rule cuts, so that row is what the threshold alone
does; it wasn't scored on ExpDate test. Means of 3 seeds on store set v2:
M1 25, M2 48.7, M2's weights at the store threshold 58.3 and M2b 64 of 68;
on ExpDate test 646, 662.7 and 663.7 of 665.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/m2b_v2_by_tag_dark.png">
  <img alt="Horizontal bars of store set v2's expiry dates found by failure tag, mean of 3 seeds for M1 (n640), M2 (gen-rot-1280) and M2b (n1280-ft), each at its own threshold: every expiry M1 25/68, M2 48.7/68, M2b 64/68; sideways M1 0/10, M2 6.3/10, M2b 9.3/10; dot-matrix M1 16.7/28, M2 26.7/28, M2b 28/28; small print M1 0.7/5, M2 3/5, M2b 5/5; clean M1 7.7/24, M2 12.7/24, M2b 20.7/24. The curved group has one or two expiries and isn't charted (M1 0/1, M2 0/1, M2b 1/1)." src="docs/assets/m2b_v2_by_tag_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/m2b_v2_found_precision_dark.png">
  <img alt="Scatter of store set v2's expiry dates found against precision, one point per arm, mean of 3 seeds: M1 (n640) 25/68 at 0.957; M2 at its threshold 48.7/68 at 0.903; M2's weights at the store threshold 58.3/68 at 0.550; n1280-ft, the M2b detector's arm 64/68 at 0.774; s1280-ft 63/68 at 0.884; m1280-ft 60.7/68 at 0.971. Lowering M2's threshold alone moves right and down; fine-tuning moves right and back up." src="docs/assets/m2b_v2_found_precision_light.png">
</picture>

<sub>Both charts are drawn from the run records by
`scripts/readme_figures.py --only m2b`; no store photo is in either.</sub>

What it shows (means of 3 seeds unless a detector is named):

- **It finds what M2 doubted or missed**, on photos no model trained or
  was tuned on: month words 24 of 25 (M2 14), clean print 20.7 of 24 (M2
  12.7), sideways 9.3 of 10 (M2 6.3), dot-matrix all 28, and the one
  upside-down date, which no seed of M1 or M2 found.
- **Fine-tuning, not just the threshold.** M2's own weights cut at the
  store threshold find 58.3 of 68 at precision 0.550: the threshold alone
  closes 63% of the gap, at a cost in precision that fine-tuning doesn't
  pay (64 of 68 at 0.774).
- **It learned print, not packs.** On the 57 expiries of pack designs no
  run trained on, every fine-tuned arm's AP is above every seed of M2's
  weights (0.909 against 0.726 for the M2b detector's arm), the reading
  fixed before any score.
- **Nothing forgotten on ExpDate:** 664 of 665 test expiries, and
  mAP@0.5 0.995, as M2's.

Where it doesn't beat M2, or didn't do what was expected:

- **Precision.** The store threshold keeps more false boxes: 0.60 a photo
  on store set v2 (precision 0.761) against the M2 detector's 0.17
  (0.871), and on ExpDate test precision 0.897 against M2's 0.986. A wrong
  date is worse than none, so M3's reader has to reject them.
- **Numeric dates printed 1.5 to 2.5% of the photo's size didn't move:**
  13 of 15, as M2's weights already found at the store threshold. Two of
  the M2b detector's 3 misses are these; the third is sideways.
- **The noise band couldn't tell the fine-tuned sizes apart.** It is the
  spread of M2's seeds on the store's validation photos, 0.1414 in mAP, so
  `n`, `s` and `m` all tied and the rule took the cheapest, `n`. Yet
  `m1280-ft` scored higher on every seed (validation 0.987 against 0.942,
  store set v2's AP 0.948 against 0.897), at 4.68 times the CPU time a
  photo. It stays M3's fallback.
- **No inference add-on was kept.** The seed ensemble, test-time rotation
  and a 1,536 px input gained 0.0141 to 0.0256 in AP on validation, far
  inside the band.
- **Pack designs seen in training aren't found better than unseen ones**,
  against the prediction: AP 0.864 seen, 0.865 seen only in validation,
  0.909 unseen. M2's detector, with no store training, already finds the
  4 expiries of the trained designs: those few packs are easy ones.
- **Bigger read upside-down print worse at step 1:** on ExpDate's
  validation photos turned 180°, mAP 0.435, 0.295 and 0.234 for `n`, `s`
  and `m`, until store fine-tuning, with turned copies in its replay,
  brought it to 0.953, 0.970 and 0.983.
- **The laptop's memory.** At 16 photos a call, 1,280 px photos
  overflowed its 8 GB, so store set v2 and ExpDate test were predicted one
  photo a call; ExpDate test, planned as a cluster job, ran on the laptop
  too, when the cluster's job slots were full.

Full report, with every run by tag, cause and pack design, the add-ons
and compute: [`results/m2b_detector.md`](results/m2b_detector.md). The
plan and every slice's record:
[`docs/m2b-store-and-size.md`](docs/m2b-store-and-size.md).

### M2c, in progress: live date boxes on the phone

A web page that draws the M2b detector's boxes on a phone's live camera
picture. The model runs in the phone's own browser: nothing is installed,
and no frame leaves the phone. It is a demo and a rehearsal for M5, since
M4's checker will run in the same camera loop. The page stays private,
because its model trained on the retailer's photos.

```mermaid
flowchart LR
    CAM["Phone camera<br/>live picture"] --> GATE{"Held<br/>still?"}
    GATE -- "yes" --> DET["M2b detector<br/>on the phone's GPU,<br/>the newest frame only"]
    DET --> BOX["Boxes smoothed<br/>and drawn on<br/>the picture"]
    GATE -- "no" --> CLR["Old boxes dimmed,<br/>then cleared"]
```

What it shows so far, on one Android phone (a 2025 flagship, so a best
case):

- **The same answers as the cluster.** In the phone's browser the detector
  finds all 187 dates on ExpDate's validation photos, with the same AP as
  in PyTorch (0.9949).
- **Fast enough to aim with.** Held still, it makes 4.0 detections a
  second, 236 ms each, and boxes appear 0.47 s after the hand stops.
- **It rests.** On a picture that doesn't change it slows to one detection
  a second. Over five minutes on one pack every minute's median stayed at
  240 to 243 ms; before it rested properly, it had slowed from 236 to 264.
- **The GPU makes it usable.** In the same bench a detection takes 240 ms
  on the phone's GPU (WebGPU) and 710 on four threads of its CPU
  (WebAssembly).

Rules written before each measurement chose what to keep:

| Tried | Result | Kept? |
|---|---|---|
| float16 weights | 12.8% faster, no date lost | **yes** |
| int8 weights | 57 of the store's 63 validation dates found, where float32 finds 60 | no |
| padding each frame less (42% less work) | 2 of the store's 29 validation expiries lost | no |
| drawing frames on a GPU canvas | 9.0% faster, under the 10% a speed-up must gain | no |
| ONNX Runtime's newer WebGPU engine | 5 to 7% slower | no |
| capturing the GPU's commands once | no faster | no |

**iPhones aren't solved:** on an older one WebGPU crashes the tab, and the
CPU manages about one detection a second. The target is Android. Next:
preparing each frame on the GPU, a step that takes over a third of each
detection, and then the report. Plan and every slice's record:
[`docs/m2c-live-boxes.md`](docs/m2c-live-boxes.md).

### M3, in progress: the date reader

A detector only finds dates. M3 reads them: it cuts each date box the
M2b detector finds, turns it upright, reads it, and picks the expiry
from the dates it read. Three readers are compared, each with its own
job:

| Reader | Its job |
|---|---|
| **CRNN + CTC**, written here from scratch | learn how text reading works, as a fair "from nothing" arm |
| **PP-OCRv6 small**, fine-tuned | the reader for the phone: about 5 million parameters, pretrained on real text |
| **Qwen3-VL-2B**, untrained and LoRA fine-tuned | the heavy comparison, tried two ways: reading the same crops, and answering from the whole photo with no detector and no rules |

```mermaid
flowchart TD
    PHOTO["Photo, upright"] --> DET["M2b detector<br/>date boxes and<br/>keyword boxes"]
    DET --> CUT["Cut each date box<br/>no padding"]
    CUT --> TURN["Read both ways up<br/>wide: 0° and 180°<br/>tall: 90° and 270°"]
    TURN --> READ["Reader<br/>CRNN, PP-OCRv6<br/>or Qwen3-VL-2B"]
    READ --> PARSE["Parser<br/>the dates in<br/>the text, or none"]
    PARSE --> ROLE{{"Expiry: the latest<br/>plausible date, unless<br/>a keyword says mfg"}}
    ROLE --> OUT["Expiry, or none"]
    ROLE -- "only an mfg date" --> LIFE["Shelf life read:<br/>24 MONTHS<br/>FROM MFG"]
    LIFE --> OUT
    PHOTO -. "no detector,<br/>no rules" .-> VLM["Qwen3-VL-2B<br/>answers expiry<br/>and mfg itself"]
    VLM -.-> OUT
```

<sub>The roles matter: on 12 of the 80 store training photos the latest
printed date is not the expiry, because the expiry is on another face or
must be worked out from a shelf life. Plausible: not more than 24 months
before the photo was taken, nor 120 after it. Dashed: the VLM's other
way, from the whole photo.</sub>

**First result: crops don't hurt a recogniser.** Scanify had found that
RapidOCR read fewer dates from hand-drawn crops than from the whole
photo, so cropping looked like a dead end. But Scanify fed loose panels
to RapidOCR's **full pipeline**, whose own text detector enlarges any
image whose short side is under 736 px: a small date box is blown up
about five times past what it was trained on. M3's first experiment,
before any training, gave a **tight** box straight to the **recogniser
alone**. On store set v1's 81 expiries in frame (right / wrong / none):

| v1 expiries | n | A, whole photo | B, whole photo | RapidOCR pipeline, on the box | RapidOCR recogniser, on the box | PP-OCRv6 small recogniser, on the box |
|---|---:|---:|---:|---:|---:|---:|
| sideways | 15 | 6 / 4 / 5 | 9 / 0 / 6 | 2 / 0 / 13 | 15 / 0 / 0 | 15 / 0 / 0 |
| dot-matrix | 20 | 7 / 0 / 13 | 7 / 0 / 13 | 4 / 0 / 16 | 13 / 0 / 7 | 18 / 0 / 2 |
| small-print | 15 | 14 / 0 / 1 | 14 / 0 / 1 | 14 / 0 / 1 | 14 / 0 / 1 | 15 / 0 / 0 |
| clean | 31 | 22 / 3 / 6 | 27 / 2 / 2 | 14 / 2 / 15 | 28 / 0 / 3 | 30 / 0 / 1 |
| **all** | **81** | **49 / 7 / 25** | **57 / 2 / 22** | **34 / 2 / 45** | **70 / 0 / 11** | **78 / 0 / 3** |

<sub>The recognisers read sideways boxes turned both ways and keep the
read that holds a date. Untrained readers on boxes drawn by hand: the
ceiling for a perfect detector, not an end-to-end result. Store set v1
is training data now, so store set v2 judges M3.</sub>

What it shows:

- **The lesson holds for the full pipeline only.** RapidOCR's own
  pipeline reads 34 from the box, fewer than baseline A's 49 from the
  whole photo; its recogniser alone reads 70, none wrong.
- **Turning is what reads sideways dates.** Read as cut, a tall box
  gives nothing (0 of 41 store crops, both readers); turned 90° and 270°,
  34 and 37 of 41.
- **No padding.** A box cut tight and one with a margin of 15% of its
  print height read the same (665 dates each, both readers, all 385
  crops); a 40% margin reaches into neighbouring lines and reads 564.
- **PP-OCRv6 small reads more, RapidOCR is more careful:** 181 of 198
  store crops (4 wrong, all manufacture dates, two of them `FEB` read as
  `FE8`) against 165 (none wrong).
- **A rule overruled, on the record.** The rule written before the run
  dropped turning, because it added 2 wrong reads to 71 right ones. The
  owner kept it: without turning no sideways date is read at all, and a
  misread is for the reader's confidence threshold to catch. The
  departure is recorded beside the run, so a rerun doesn't inherit it.

This sets a third baseline, **C**: the M2b detector feeding PP-OCRv6
small's recogniser, untrained. C against the fine-tuned reader is
exactly what training the reader adds. Details:
[`experiments/m3-crop-reading`](experiments/m3-crop-reading/README.md).

**Second result: reading a date isn't knowing which date it is.**
Qwen3-VL-2B, also untrained, reads the most of those 198 store crops: 189,
with 4 wrong. (On ExpDate's, PP-OCRv6 small still reads more.) Yet shown a
whole pack and asked for its expiry, it is wrong about as often as it is
right:

| Qwen3-VL-2B, untrained, on the store's validation photos | Right | Wrong | None |
|---|---:|---:|---:|
| reading each date's crop (60 dates) | 58 | 1 | 1 |
| asked for the expiry, from the whole photo (30 photos) | 10 | 9 | 11 |
| the same, its answer held to a fixed format | 13 | 17 | 0 |

In the second row, 8 of the 9 wrong answers are the manufacture date. So
the pipeline keeps what the model lacks: boxes round the keywords beside
each date, and rules that use them. Given true boxes and true text, those
rules get 62 of the 64 store training photos that print an expiry right
and none wrong, and claim no date on the 8 that show none
([`experiments/m3-pipeline`](experiments/m3-pipeline/README.md)). And at
over a second a read, against PP-OCRv6's hundredth of one, Qwen3-VL-2B is
there for comparison, never for the phone.

Where it stands (2026-12-02):

- **The crops are ready:** 699,398 of them. 676,218 are cut from gen-v2,
  each with its exact text and turned upright by its block's known turn;
  the rest are ExpDate's, the store's (410) and the validation suites.
  Print too faint to see, 0.17% of the generated crops, is left out of
  training.
- **The readers are ready:** the CRNN (4.55 million parameters),
  PP-OCRv6 small (5.28 million) and both of Qwen3-VL-2B's ways of reading
  each passed a trial run on the cluster's CPUs.
- **The rules came first:** which reader wins, how sure it must be to
  answer, and whether shelf lives are read at all. They were committed as
  code before any reader trained.
- **Training waits for a GPU:** one job of 18 training and 13 scoring
  tasks, about 14 GPU-hours. Then come the results on crops, end to end on
  validation photos, and store set v2 and ExpDate test, once.

Plan and every slice's record:
[`docs/m3-date-reader.md`](docs/m3-date-reader.md).

---

## Lessons carried over from Scanify

These were measured before this project started, and shape its design.
The first was corrected by M3:

- **Cropping hurts RapidOCR's full pipeline, not its recogniser.** In
  Scanify, RapidOCR read fewer dates from hand-drawn crops (25 of 44)
  than from the whole photo (31 of 44). M3 found why: the crops were
  loose panels fed to the full pipeline, whose text detector blows small
  images up far past the text sizes it learned. Given a tight box, the
  recogniser alone reads 70 of 81 store expiries with none wrong (M3's
  crop experiment, above). A detector feeding a recogniser can beat
  Scanify, if it finds the dates.
- **Heavy preprocessing hurts.** Adaptive thresholding made OCR worse;
  mild sharpening helped slightly. Models trained on natural photos want
  natural photos.
- **Resolution has a sweet spot.** For RapidOCR, a longest side of
  1000 px beat 1600, 2200 and the original size.
- **A blur score over the whole frame measures detail, not focus.** If
  blur is scored again, it should cover only the region around the text.

---

## Data

### ExpDate (training)

| Subset | Size | Used for |
|---|---|---|
| Products-Real | 1,767 real photos (1,102 train / 665 test) | finding dates; its date transcriptions train the reader |
| Products-Synth | 11,858 synthetic photos | finding and reading dates, training only |
| Date-Synth / Date-Real | 128,000 synthetic + a real test set | not used: labelled one part at a time (day, month, year), not as a printed line |
| Components-Synth / -Real | 450,000 synthetic + a real test set | not used: single parts, where the readers read whole dates |

Date-Real and Components-Real are also cut from ExpDate's real photos,
possibly its test photos, so training on them could leak into ExpDate
test.

ExpDate is not redistributed here; `scripts/download_expdate.py` fetches
it from the authors' release and checks it against recorded SHA-256
hashes.

### Store photos (private)

Three sets of photos taken in the retailer's stores, each labelled with
the expiry, a tight box around every date, and a failure tag. **They are
never committed and never published:** only aggregate numbers appear in
this repository, never a photo, a photo's name or a picture drawn from
one.

| Set | Photos | Used for |
|---|---:|---|
| v1 | 99 (87 with the expiry in frame) | the test set from M0 to M2; training and validation from M2b |
| v3 | 15 | training and validation, from M2b |
| v2 | 99 | the test set from M2b on: scored once per milestone, on the laptop only |

From M0 to M2, v1 was for testing only, frozen by its hash so it couldn't
change between experiments, and every store number from those
milestones was measured before any training on store photos. On
2026-10-28 the retailer's owner allowed the photos to be used for
training and to be shown to AI tools for analysis; publishing them is
still not allowed. So a new set, v2, became the test set: its photo list
was frozen the same day, before any training on store photos, and its
labels on 2026-11-03. v1 and v3 are split by pack design (80 photos
train, 34 validate), so all of a design's photos fall on one side.

### For testing the readability checker

- **SmartDoc-QA:** smartphone photos of documents with defocus, motion
  blur and bad lighting, each labelled with its OCR accuracy.
- **SPAQ:** 11,125 photos from 66 phones with human sharpness ratings.

---

## Getting started

Requires Python 3.11 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,download]"
cp .env.example .env          # then set the data paths
```

Prepare ExpDate:

```bash
python scripts/download_expdate.py products-real products-synth
python scripts/check_expdate.py               # counts and problems per split
python scripts/contact_sheet.py --set real-test --n 50 --seed 0
python scripts/box_stats.py real-train real-test synth
python scripts/expdate_to_yolo.py             # YOLO dataset under $EXPDATE_DIR/yolo
python scripts/readme_figures.py              # the figures in this README
pytest
```

Reproduce the M0 baselines. Baseline A on ExpDate needs only the steps
above; baseline B needs a checkout of Scanify, and the store runs need the
store photos, both private:

```bash
pip install -e ".[baselines]"                 # RapidOCR 1.2.3, as Scanify uses
python scripts/run_baseline.py --reader a --set real-test
python scripts/run_baseline.py --reader b --set real-test
python scripts/run_baseline.py --reader a --set store
python scripts/run_baseline.py --reader b --set store
python scripts/baseline_table.py              # writes results/m0_baselines.md
```

Train and score the M1 detector. Training runs on a GPU cluster
(Slurm job scripts in `slurm/`; setup and steps in
[`docs/m1-date-detector.md`](docs/m1-date-detector.md)). Scoring runs on
the laptop's CPU, from the trained weights:

```bash
pip install -e ".[train]"
python scripts/eval_detector.py --set real-test --runs n640 n640-seed1 n640-seed2
python scripts/eval_detector.py --set store --runs n640 n640-seed1 n640-seed2
python scripts/m1_report.py                   # writes results/m1_detector.md
```

Generate, train and score M2. The derived sets, the 52,100 generated
photos and the 18 training runs are made on the cluster by Slurm jobs
(steps in
[`docs/m2-synthetic-generator.md`](docs/m2-synthetic-generator.md), S1 to
S6): `slurm/m2_derive.sbatch`, `slurm/m2_generate.sbatch`, then two
`slurm/m2_gpu.sbatch` jobs that share one work queue
(`scripts/m2_chain.py`), train every run and score each on the
validation suite. Back on the laptop, with each run's `last.pt` copied
into `$CHECKPOINT_DIR/m2/<run>/weights/`:

```bash
pip install -e ".[train,synth]"
python scripts/fetch_fonts.py                 # the generator's 20 fonts, checked by SHA-256
python scripts/render_sheet.py                # every print style, to look at
scripts/pull_cluster_results.sh               # run records, suites, the chain's decisions
python scripts/eval_detector.py --set store --runs m2-{base,rot,gen,gen-rot,gen10k,gen-rot-1280}-s{0,1,2}
python scripts/eval_detector.py --set real-test --runs m2-gen-rot-1280-s{0,1,2}
python experiments/m2-ablation/summarise.py   # and the other m2-* experiments
python scripts/m2_report.py                   # writes results/m2_detector.md
```

M2b runs on the cluster the same way: `slurm/m2b_generate.sbatch` makes
gen-v2 and the 180° sets, then two `slurm/m2b_gpu.sbatch` jobs share one
work queue (`scripts/m2b_chain.py`), train step 1 and step 2, score every
run on the M2b validation suite and apply the rules (steps in
[`docs/m2b-store-and-size.md`](docs/m2b-store-and-size.md)). Back on the
laptop, with the scored runs' `last.pt` copied and checked against their
hashes, the add-ons (`scripts/m2b_inference.py`, the plan's S13) and the
final test: store set v2 is scored once (`scripts/eval_detector.py --set
store-v2` refuses a second score), on the laptop only.

```bash
pip install -e ".[train,synth,ensemble]"
scripts/pull_cluster_results.sh               # run records, suites, the chain's decisions
python experiments/m2b-final-test/summarise.py   # and the other m2b-* experiments
python scripts/m2b_report.py                  # writes results/m2b_detector.md
python scripts/readme_figures.py --only m2b   # this README's charts of the detectors' results
```

M2c's web app is in `web/` (React, TypeScript, Vite and ONNX Runtime
Web). Its tests need neither a phone nor the model:

```bash
cd web
npm ci
npm test
```

Running it needs the M2b detector, which isn't published.
`scripts/export_live.py` exports it to ONNX (the `live` extra),
`scripts/live_api.py` serves it, and `npm run build` then
`npm run preview` serve the page to a phone on the same Wi-Fi (steps in
[`docs/m2c-live-boxes.md`](docs/m2c-live-boxes.md)).

M3 runs on the cluster: its job scripts are `slurm/m3_*.sbatch`, and
its steps are in its plan. M3's crop experiment is summarised on the laptop by
`experiments/m3-crop-reading/summarise.py`, once its run folder is
copied from the cluster (its README has the steps). The readers need
two more extras: `pip install -e ".[read,vlm]"`.

Every script run writes a record (settings, git commit, seed, library
versions, and for the baselines a hash of the reader's code) to
`results/runs/`, so any number can be traced and reproduced. Runs on the
store photos write theirs to `data/store/runs/`, which never enters git.

---

## Repository layout

```
bestbefore/
├── docs/            milestone plans, dataset notes, learning guides, figures
├── src/bestbefore/  datasets, format conversion, synthesis, models, evaluation
├── scripts/         command-line entry points
├── slurm/           cluster job scripts (from M1)
├── experiments/     one folder per question: script + README (from M1)
├── web/             the live-boxes app for the phone (M2c)
├── tests/
├── data/            not in git: ExpDate, converted labels, store photos
└── results/         summary tables in git; per-run outputs are not
```

How the code is layered: job scripts call thin entry points, the logic
lives in one library, and every run leaves a record that the reports are
built from.

```mermaid
flowchart TD
    SLURM["slurm/<br/>cluster job scripts"] --> CLI["scripts/<br/>command-line<br/>entry points"]
    CLI --> lib
    subgraph lib["src/bestbefore/"]
        DATA["Data<br/>expdate, yolo, derived,<br/>store, store_train,<br/>store_text"]
        SYNTH["synth/<br/>spec, text, render,<br/>warp, compose,<br/>camera, make"]
        MODEL["Model and scoring<br/>detector,<br/>detection_eval,<br/>baselines/, live"]
        READER["reader/<br/>crops, crnn, ppocr,<br/>vlm, parse, roles,<br/>pipeline"]
        RULES["Milestones<br/>m1, m2, m2b, m3:<br/>arms, mixes,<br/>decision rules"]
        INFRA["Infrastructure<br/>chain, slurm,<br/>runs, config"]
        DATA ~~~ RULES
        SYNTH ~~~ INFRA
        MODEL ~~~ INFRA
        READER ~~~ RULES
    end
    CLI -- "the detector,<br/>as ONNX" --> WEB["web/<br/>React app on<br/>the phone"]
    lib --> REC[("results/runs/<br/>one record per run")]
    WEB -- "phone<br/>benches" --> REC
    REC --> REP["results/<br/>reports, written<br/>from the records"]
    TESTS["tests/<br/>pytest"] -.-> lib
```

## Documentation

- [`docs/m0-data-and-test-set.md`](docs/m0-data-and-test-set.md): the M0
  plan slice by slice
- [`docs/datasets.md`](docs/datasets.md): what is actually in ExpDate
- [`results/m0_baselines.md`](results/m0_baselines.md): the baseline
  table, with the runs it came from
- [`results/m1_detector.md`](results/m1_detector.md): the M1 detector's
  results, from validation to the store photos
- [`docs/learnings/m0.md`](docs/learnings/m0.md): the ideas behind each
  step, explained simply
- [`docs/m1-date-detector.md`](docs/m1-date-detector.md): the M1 plan,
  from cluster setup to the final evaluation
- [`docs/learnings/m1.md`](docs/learnings/m1.md): the cluster, Slurm,
  fine-tuning, precision, recall and mAP, explained simply
- [`docs/m2-synthetic-generator.md`](docs/m2-synthetic-generator.md): the
  M2 plan: the generator, the ablation and every slice's record
- [`results/m2_detector.md`](results/m2_detector.md): the M2 ablation's
  results, from the validation suite to the store photos
- [`docs/m2b-store-and-size.md`](docs/m2b-store-and-size.md): the M2b
  plan: store fine-tuning, gen-v2, model size and every slice's record
- [`results/m2b_detector.md`](results/m2b_detector.md): the M2b results,
  from the validation suite and its rules to store set v2 and ExpDate test
- [`experiments/m2b-final-test`](experiments/m2b-final-test/README.md):
  store set v2 scored once, by tag, cause and pack design, beside
  `m2b-fine-tune`, `m2b-gen-v2`, `m2b-model-size`, `m2b-inference` and
  `m2b-store-look`
- [`results/store_designs.md`](results/store_designs.md): store pack
  designs and the v1 split, as counts only
- [`results/store_test_set_v2.md`](results/store_test_set_v2.md) and
  [`results/store_set_v3.md`](results/store_set_v3.md): what was frozen
  for store sets v2 and v3, by hash and counts
- [`docs/m2c-live-boxes.md`](docs/m2c-live-boxes.md): the M2c plan: the
  detector on a phone's live camera, its speed and every slice's record
- [`docs/m3-date-reader.md`](docs/m3-date-reader.md): the M3 plan: three
  readers, the crops they train on, and every slice's record
- [`experiments/m3-crop-reading`](experiments/m3-crop-reading/README.md):
  untrained readers on tight date boxes, and why Scanify's crops failed
- [`experiments/m3-pipeline`](experiments/m3-pipeline/README.md): the rules
  that pick the expiry, measured with perfect reading

---

## Acknowledgements

This project uses the **ExpDate** dataset by the Korea Institute of
Science and Technology (KIST), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> Seker, A. C. & Ahn, S. C. (2022). *A generalized framework for
> recognition of expiration dates on product packages using fully
> convolutional networks.* Expert Systems with Applications, 203, 117310.

Dataset page: <https://felizang.github.io/expdate/index_expdate.html>

M2's generated photos are drawn onto ExpDate's training photos, so they
are ExpDate derivatives and are not redistributed either. The
generator's 20 font families are under the SIL Open Font License,
fetched from the Google Fonts repository at a pinned commit and checked
by SHA-256; they aren't redistributed here.
