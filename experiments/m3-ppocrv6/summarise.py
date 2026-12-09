"""Rebuild PP-OCRv6's results and R3 (M3 S10) from the run records.

    scripts/pull_cluster_results.sh                              # runs -> laptop
    python experiments/m3-ppocrv6/laptop_ms.py                   # once: results/runs/m3-laptop-ms.json (R3's input)
    python experiments/m3-ppocrv6/summarise.py                   # print
    python experiments/m3-ppocrv6/summarise.py --write           # and update README.md

Reads PP-OCRv6's fine-tunes (3 seeds) and its off-the-shelf record, and
CRNN R2's arm beside them: each run's run.json and suites.json
(scripts/score_reader.py: ONNX Runtime on the GPU job's CPUs, both reads,
R1's padding, no threshold), and the newest laptop_ms.py record. Works R3
out again with m3.py's own functions (m3.decide_reader, its guard against
CRNN `exp`'s mean) and checks it against results/runs/m3-decisions.json:
if it differs, the block says so and the script exits with 1. Counts only:
the store suites' records hold tallies by tag, never a crop's key or text.
"""
from __future__ import annotations

from pathlib import Path
from statistics import mean

from bestbefore import m2_results, m3, runs

SUITES = m3.SCORE_SUITES
STRATA = {"synth-val": ("clean", "curved", "dot-matrix", "mixed", "month-word", "sideways", "small"),
          "synth-val-v2": ("dense-panel", "embossed", "glued", "line-pair", "nozzle-rows", "upside-down",
                           "window", "worn")}
TAGS = ("clean", "dot-matrix", "sideways", "small-print", "other-face")


def seeds_of(name: str, runs_dir: Path, seeds=m3.SEEDS) -> list[dict] | None:
    out = []
    for s in seeds:
        d = m3.finished_run(name.format(s=s), runs_dir)
        suites = runs.read_json(d / m3.SUITES_FILE) if d else None
        if suites is None:
            return None
        out.append({"run": d.name, "record": runs.read_json(d / "run.json"), "suites": suites["suites"]})
    return out


def load(runs_dir: Path) -> dict[str, list[dict]] | None:
    decisions = runs.read_json(runs_dir / m3.DECISIONS_PATH.name) or {}
    if "R2" not in decisions:
        return None
    arm = decisions["R2"]["arm"]
    readers = {"off": seeds_of("ppocrv6-off", runs_dir, seeds=(None,)), "ft": seeds_of("ppocrv6-ft-s{s}", runs_dir),
               "crnn": seeds_of(f"crnn-{arm}-s{{s}}", runs_dir), "exp": seeds_of("crnn-exp-s{s}", runs_dir)}
    return None if None in readers.values() else {**readers, "arm": arm}


def tally(seeds: list[dict], suite: str, group: str = "all") -> dict:
    rows = [s["suites"][suite]["tally"][group] for s in seeds]
    return {k: mean(r[k] for r in rows) for k in ("n", "exact", "cer", "right", "wrong", "none", "no_truth")}


def num(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.1f}"


def rwn(t: dict) -> str:
    return f"{num(t['right'])} / {num(t['wrong'])} / {num(t['none'])}"


def table(head: list[str], rows: list[list[str]], left: int = 1) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def laptop_record(runs_dir: Path) -> dict | None:
    found = sorted(runs_dir.glob("*-m3-laptop-ms"))
    return runs.read_json(found[-1] / "run.json") if found else None


def rules_block(r: dict, runs_dir: Path) -> str:
    decisions = runs.read_json(runs_dir / m3.DECISIONS_PATH.name) or {}
    band = decisions["band"]["band"]
    summary = {k: [m3.crop_summary({"suites": s["suites"]}) for s in r[k]] for k in ("crnn", "ft", "exp")}
    ref = m3.seeds_mean(summary["exp"])
    ms = runs.read_json(runs_dir / m3.LAPTOP_MS_PATH.name)
    rows = []
    for key, label in (("crnn", f"CRNN `{r['arm']}`"), ("ft", "PP-OCRv6 fine-tuned")):
        reader = "crnn" if key == "crnn" else "ppocrv6"
        mean_ = m3.seeds_mean(summary[key])
        rows.append([label, ", ".join(str(x["store_val_right"]) for x in summary[key]), f"{mean_['store_val_right']:.2f}",
                     ", ".join(str(round(x["real_val_exact"] * 187)) for x in summary[key]),
                     f"{mean_['real_val_exact']:.4f}", "yes" if m3.guard(mean_, ref) else "**no**",
                     f"{ms[reader]:.1f}" if ms else "not yet"])
    out = [table(["Reader", "store-val right, seeds 0 to 2", "mean", "real-val exact, seeds", "mean (share)", "guard",
                  "ms a crop, laptop"], rows)]
    if not ms:
        return "\n".join(out + ["", "**R3 waits** for `results/runs/m3-laptop-ms.json` (`laptop_ms.py`)."])
    reader = m3.decide_reader({"crnn": summary["crnn"], "ppocrv6": summary["ft"]}, band, ms, ref)
    out = [f"**R3: {'PP-OCRv6 fine-tuned' if reader == 'ppocrv6' else reader}.** Eligible: CRNN `{r['arm']}` (R2's "
           f"arm) and PP-OCRv6 fine-tuned that pass the guard against CRNN `exp`'s mean real-val exact text "
           f"({ref['real_val_exact']:.4f}, at most {m3.GUARD} under it); then the highest mean right reads on store-val; "
           f"within the band ({band}), the fewer milliseconds a crop on the laptop's CPU:", "", *out]
    chain = decisions.get("R3", {}).get("reader")
    out.append("")
    out.append("The decisions record (`results/runs/m3-decisions.json`) agrees." if chain == reader else
               f"**Warning:** the decisions record's R3 is {chain}, not {reader}.")
    return "\n".join(out)


def runs_block(r: dict) -> str:
    rows = []
    for s in r["ft"]:
        rec = s["record"]
        res, ex = rec["result"], rec["export"]
        rows.append([s["run"], rec["git_commit"][:7] + (" dirty" if rec["git_dirty"] else ""),
                     "bf16" if rec["config"]["amp"] else "fp32", f"{res['best']['step']:,} of {res['steps']:,}",
                     f"{res['best']['pooled']:.3f}", f"{res['seconds'] / 60:.0f}", f"{res['crops_per_second']:,.0f}",
                     f"{res['waiting_share']:.0%}", f"{res['infeasible'] / res['crops']:.1%}", f"{ex['parity']:.4f}"])
    off = r["off"][0]["record"]
    return (table(["Run", "Commit", "Precision", "Kept step", "Its pooled exact", "Minutes", "Crops a second",
                   "Waiting for the loader", "Infeasible crops", "ONNX parity"], rows)
            + f"\n\nOff the shelf: `{r['off'][0]['run']}`, a record, no training, at "
              f"{off['git_commit'][:7]}: the official ONNX file (SHA-256 {off['export']['sha256'][:12]}…).")


def suites_block(r: dict) -> str:
    rows = []
    cols = (("off", "off the shelf"), ("ft", "fine-tuned"), ("crnn", f"CRNN `{r['arm']}`"))
    for suite in SUITES:
        for key, label in cols:
            t = tally(r[key], suite)
            rows.append([suite if key == "off" else "", label, num(t["n"]), num(t["exact"]), f"{t['cer']:.4f}", rwn(t),
                         num(t["no_truth"])])
    return table(["Suite", "Reader", "Crops", "Exact text", "CER", "Right / wrong / none", "No date to score"],
                 rows, left=2)


def strata_block(r: dict) -> str:
    out = []
    for suite, strata in STRATA.items():
        rows = [[st, *(f"{num(tally(r[k], suite, f'stratum:{st}')['exact'])} "
                       f"({num(tally(r[k], suite, f'stratum:{st}')['wrong'])}, "
                       f"{num(tally(r[k], suite, f'stratum:{st}')['none'])})" for k in ("off", "ft", "crnn"))]
                for st in strata]
        out += [f"**{suite}** (300 crops a stratum): exact text (wrong reads, none)", "",
                table(["Stratum", "off the shelf", "fine-tuned", f"CRNN `{r['arm']}`"], rows), ""]
    return "\n".join(out).strip()


def tags_block(r: dict) -> str:
    rows = []
    for suite in ("store-val", "store-train"):
        for group in ("all", *(f"tag:{t}" for t in TAGS)):
            ts = {k: tally(r[k], suite, group) for k in ("off", "ft", "crnn")}
            rows.append([suite if group == "all" else "", group.removeprefix("tag:"),
                         f"{num(ts['off']['n'])} ({num(ts['off']['n'] - ts['off']['no_truth'])})",
                         *(f"{num(ts[k]['exact'])}; {rwn(ts[k])}" for k in ("off", "ft", "crnn"))])
    return table(["Suite", "Tag", "Crops (with a date)", "off the shelf: exact; right / wrong / none",
                  "fine-tuned", f"CRNN `{r['arm']}`"], rows, left=2)


def speed_block(r: dict, runs_dir: Path) -> str:
    lap = laptop_record(runs_dir)
    if lap is None:
        return "Speed on the laptop: not measured yet (`laptop_ms.py`)."
    res = lap["result"]
    rows = []
    for key, label, params in (("crnn", f"CRNN `{r['arm']}` (seed 0)", r["crnn"][0]["record"]["result"]["parameters"]),
                               ("ppocrv6", "PP-OCRv6 fine-tuned (seed 0)", r["ft"][0]["record"]["result"]["parameters"]),
                               ("ppocrv6-off", "PP-OCRv6 off the shelf", None)):
        x = res["readers"][key]
        four, one = x["laptop"]["4"], x["laptop"]["1"]
        rows.append([label, f"{params / 1e6:.2f}M" if params else "the same network",
                     f"{x['onnx_bytes'] / 1e6:.1f} MB",
                     f"{four['ms_a_crop']:.1f} ({min(four['passes']):.1f} to {max(four['passes']):.1f})",
                     f"{one['ms_a_crop']:.1f}", f"{x['cluster_ms_a_crop']:.2f}",
                     f"{four['reads_as_cluster']} of {res['crops']}"])
    m = res["machine_before"]
    return (table(["Reader", "Parameters", "ONNX file", "Laptop, 4 threads: ms a crop, median (passes)",
                   "Laptop, 1 thread", f"Cluster, {res['readers']['crnn']['cluster_threads']} threads of `cn6`",
                   "Reads as the cluster's"], rows)
            + f"\n\nThe laptop: {m['cpu']}, {m['performance_cores']} performance cores, "
              f"{int(m['memory_bytes']) // 2**30} GB, {'on battery' if m['on_battery'] else 'on power'}, load average "
              f"{m['load_average'][0]:.1f} before and {res['machine_after']['load_average'][0]:.1f} after; "
              f"real-val's {res['crops']} crops, both reads each, batches of {res['batch']}, "
              f"{res['passes']['4']} passes at 4 threads and {res['passes']['1']} at 1 after a warm-up, the readers "
              f"taking turns ({lap['started']}, `{lap['git_commit'][:7]}`"
              f"{' with the script not yet committed' if lap['git_dirty'] else ''}).")


def block(runs_dir: Path) -> str:
    r = load(runs_dir)
    if r is None:
        return "Not yet: R2, PP-OCRv6's three fine-tunes and its off-the-shelf record must all be scored."
    return "\n\n".join([
        "**The rule**, worked out again here:", rules_block(r, runs_dir),
        "**The fine-tunes** (each kept the checkpoint with the best exact text on real-val and synth-val-v2 "
        "pooled, decision 17):", runs_block(r),
        "**The crop suites**, mean of 3 seeds for the fine-tune and the CRNN:", suites_block(r),
        strata_block(r),
        "**The store by tag** (store-val: designs none of training's; store-train: the training crops the "
        "fine-tune and the CRNN saw):", tags_block(r),
        "**Size and speed**:", speed_block(r, runs_dir),
    ])


if __name__ == "__main__":
    m2_results.summarise(block, Path(__file__).with_name("README.md"), __doc__.split("\n")[0])
