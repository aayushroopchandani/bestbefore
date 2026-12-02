# M3 / chain rehearsal: does the chain's CRNN path run end to end?

## Question

S9's tests checked the chain's pieces one at a time, on small made-up
data, and the cluster's dry run showed its first tasks ready. Do the pieces
work together on the cluster's real piles? That means the chain's own code
training the CRNN smoke under its watchdog, judging it with
`m3.ctc_smoke`, and scoring the run with `score_reader.py` on every crop
suite.

## Why it matters

GPU job 74592 runs the chain and waits in the queue (Slurm's estimate:
2026-12-04). A bug in the CRNN path would fail the job's first task twice
and block all 12 CTC runs until a fix and another wait of days. Found now,
a fix can be pulled before the job starts. None of this needs a GPU. What
only a GPU can show (bf16 on the H100, the VLM's memory and speed) waits
for the job.

## Method

`rehearse_crnn_smoke.py` loads `scripts/m3_chain.py` and calls its own
`run_task` on a copy of its CRNN smoke task with the run name
`crnn-smoke-rehearsal`. No task of the chain has that name, and the script
claims nothing, saves no decision and records no failure, so the GPU job
takes nothing from it. The command is the one the GPU job builds, plus
`--device cpu --threads <CPUs - 2> --no-amp` (bf16 gave NaN on these
CPUs, S5). The chain's `measure` is wrapped to log each change the
watchdog reads. Then the script runs the chain's own scoring task on that
run and prints what the rules and the chain read of it.

`rehearse.sbatch` runs it in a `short` job of 16 CPUs, with the GPU job's
environment (`OMP_WAIT_POLICY=PASSIVE`, models offline, `umask 077`). Both
files ran exactly as they are here, from an owner-only copy in
`~/bestbefore-data/m3-rehearsal/`, outside the checkout: the GPU job's
checkout had to stay clean and unpulled. A plan check on the login node
first (`--plan`, which runs nothing) caught one bug in the script: a
script loaded by path must be in `sys.modules` before it runs, for its
dataclasses.

To run it again, copy both files there, give `RUN` a new name (the script
refuses one that exists), and
`cd ~/bestbefore && sbatch ~/bestbefore-data/m3-rehearsal/rehearse.sbatch`.

## Result

Job 74600, 16 CPUs of `cn3`, commit `768f152`, 2026-12-02, 21 min 52 s:

| Step | What happened |
|---|---|
| Training | 390 steps of 256 in float32, 16 loader workers, 14 threads: 1,217 s; 116 crops a second over its training steps (evaluations left out); the loader waited 38% of the time by step 50, 8% by the end |
| Watchdog | a reading a minute from `progress.json`: step 0, 1, 23, 45 ... 376; the trainer's last write, 390 of 390 |
| Smoke check | passed: finite, export parity 1.0 on 374 reads (4.33 ms a read), loss 5.245 to 3.177 (the first and last of 8 windows) |
| Scoring | every suite in 34 s, 3.1 to 4.0 ms a crop; `m3.scored` gives the rules' keys; the chain's `done` takes both tasks |
| The chain's own state | the GPU smoke's attempts: none before, none after; the checkout clean after |
| Privacy | store rows only in the run's owner-only checkpoint folder (700 and 600, none open to others), none under `results/runs/` |

**The smoke reads nothing.** At all 21 evaluations and on every suite:
exact 0, CER 1.0, no date read. At 390 steps the CRNN still writes only
blanks: CTC's plateau, which S9 expected ("the smoke is 1% of a run").
Every evaluation tied at 0 and a tie keeps the earlier checkpoint, so the
exported file is step 19's, and its parity of 1.0 compares empty reads
with empty reads.

## Decision

The chain's wiring stands: nothing to fix before 74592 starts. The GPU
smoke can show that the H100 trains the CRNN without NaN and that its loss
falls, not that it reads. The first sign of reading is `crnn-all-s0`'s own
evaluations, and the chain started the CRNN's other 8 runs once that run
finished, whether it read or not. The owner chose that they wait: since
`4697863` they start only once seed 0 reads (`m3.ctc_reads`: one crop of
the checkpoint suites read exactly at any evaluation), pulled on the
cluster before 74592 started (`docs/m3-date-reader.md`, S9's record).
