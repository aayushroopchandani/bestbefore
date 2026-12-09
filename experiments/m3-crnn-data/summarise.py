"""Rebuild the CRNN's data arms (M3 S10) from the run records.

    scripts/pull_cluster_results.sh                              # runs -> laptop
    python experiments/m3-crnn-data/summarise.py                 # print
    python experiments/m3-crnn-data/summarise.py --write         # and update README.md

Reads each CRNN run's run.json and suites.json (scripts/score_reader.py's
crop suites: ONNX Runtime on the GPU job's CPUs, both reads, R1's padding,
no threshold), the newest finished attempt of each (m3.finished_run).
Works the band and R2 out again with m3.py's own functions and checks them
against results/runs/m3-decisions.json: if either differs, the block says
so and the script exits with 1. Counts only: the store suites' records hold
tallies by tag, never a crop's key or text.
"""
from __future__ import annotations

from pathlib import Path
from statistics import mean

from bestbefore import m2_results, m3, runs

ARMS = m3.R2_ORDER[::-1]            # exp, exp+gen, all: in the order the piles are added
SUITES = m3.SCORE_SUITES
STRATA = {"synth-val": ("clean", "curved", "dot-matrix", "mixed", "month-word", "sideways", "small"),
          "synth-val-v2": ("dense-panel", "embossed", "glued", "line-pair", "nozzle-rows", "upside-down",
                           "window", "worn")}
TAGS = ("clean", "dot-matrix", "sideways", "small-print", "other-face")


def load(runs_dir: Path) -> dict[str, list[dict]]:
    """Arm -> its seeds' {run, record, suites}; an arm short of a seed is left out."""
    out = {}
    for arm in ARMS:
        seeds = []
        for s in m3.SEEDS:
            d = m3.finished_run(f"crnn-{arm}-s{s}", runs_dir)
            suites = runs.read_json(d / m3.SUITES_FILE) if d else None
            if suites is None:
                break
            seeds.append({"run": d.name, "record": runs.read_json(d / "run.json"), "suites": suites["suites"]})
        if len(seeds) == len(m3.SEEDS):
            out[arm] = seeds
    return out


def tally(seeds: list[dict], suite: str, group: str = "all") -> dict:
    """The seeds' mean of each count in one suite's group, and the exact texts' range."""
    rows = [s["suites"][suite]["tally"][group] for s in seeds]
    out = {k: mean(r[k] for r in rows) for k in ("n", "exact", "cer", "right", "wrong", "none", "no_truth")}
    out["exact_range"] = (min(r["exact"] for r in rows), max(r["exact"] for r in rows))
    return out


def num(x: float, digits: int = 1) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.{digits}f}"


def rwn(t: dict) -> str:
    return f"{num(t['right'])} / {num(t['wrong'])} / {num(t['none'])}"


def table(head: list[str], rows: list[list[str]], left: int = 1) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def rules_block(arms: dict, runs_dir: Path) -> str:
    decisions = runs.read_json(runs_dir / m3.DECISIONS_PATH.name) or {}
    summary = {a: [m3.crop_summary({"suites": s["suites"]}) for s in seeds] for a, seeds in arms.items()}
    band = m3.store_band(summary["all"])
    out = [f"**The band: {band} right reads on store-val** (60 crops with a date). CRNN `all`'s three seeds read "
           f"{', '.join(str(r['store_val_right']) for r in summary['all'])}: a spread of "
           f"{max(r['store_val_right'] for r in summary['all']) - min(r['store_val_right'] for r in summary['all'])}, "
           f"so the band is the floor, `NOISE_STORE_MIN` = {m3.NOISE_STORE_MIN}."]
    if decisions.get("band", {}).get("band") != band:
        out.append(f"**Warning:** the chain's band is {decisions.get('band', {}).get('band')}, not {band}.")
    means = {a: m3.seeds_mean(summary[a]) for a in ARMS}
    ref = means["exp"]
    arm = m3.decide_crnn(summary, band)
    rows = []
    for a in ARMS:
        margin = (means[a]["real_val_exact"] - (ref["real_val_exact"] - m3.GUARD)) * 187 * len(m3.SEEDS)
        rows.append([f"`{a}`", ", ".join(str(r["store_val_right"]) for r in summary[a]),
                     f"{means[a]['store_val_right']:.2f}",
                     ", ".join(str(round(r["real_val_exact"] * 187)) for r in summary[a]),
                     f"{means[a]['real_val_exact']:.4f}", "yes" if m3.guard(means[a], ref) else "**no**",
                     f"{margin:+.1f}"])
    out += ["", f"**R2: `{arm}`.** The guard (real-val exact text, the arm's mean at most {m3.GUARD} under `exp`'s "
            f"{ref['real_val_exact']:.4f}), then the highest mean right reads on store-val; within the band, `all`, "
            "then `exp+gen`:", "",
            table(["Arm", "store-val right, seeds 0 to 2", "mean", "real-val exact, seeds", "mean (share)",
                   "guard", "margin, crops over 3 seeds"], rows)]
    if decisions.get("R2", {}).get("arm") != arm:
        out.append(f"\n**Warning:** the chain's R2 is {decisions.get('R2', {}).get('arm')}, not `{arm}`.")
    else:
        out.append("\nThe chain's own record (`results/runs/m3-decisions.json`) agrees on both.")
    return "\n".join(out)


def runs_block(arms: dict) -> str:
    rows = []
    for a, seeds in arms.items():
        for s in seeds:
            rec = s["record"]
            res, ex, cfg = rec["result"], rec["export"], rec["config"]
            rows.append([s["run"], rec["git_commit"][:7] + (" dirty" if rec["git_dirty"] else ""),
                         "bf16" if cfg["amp"] else "fp32", f"{res['best']['step']:,} of {res['steps']:,}",
                         f"{res['best']['pooled']:.3f}", f"{res['seconds'] / 60:.0f}",
                         f"{res['crops_per_second']:,.0f}", f"{res['waiting_share']:.0%}",
                         f"{res['infeasible'] / res['crops']:.2%}", f"{ex['parity']:.4f}"])
    hours = sum(s["record"]["result"]["seconds"] for seeds in arms.values() for s in seeds) / 3600
    return (table(["Run", "Commit", "Precision", "Kept step", "Its pooled exact", "Minutes", "Crops a second",
                   "Waiting for the loader", "Infeasible crops", "ONNX parity"], rows)
            + f"\n\nOver these {sum(len(v) for v in arms.values())} runs: {hours:.2f} h of training, from their "
              "records (setup and the export's parity included).")


def suites_block(arms: dict) -> str:
    rows = []
    for suite in SUITES:
        for a in ARMS:
            t = tally(arms[a], suite)
            lo, hi = t["exact_range"]
            rows.append([suite if a == ARMS[0] else "", f"`{a}`", f"{num(t['n'])}",
                         f"{num(t['exact'])} ({lo:,} to {hi:,})", f"{t['cer']:.4f}", rwn(t),
                         num(t["no_truth"])])
    return table(["Suite", "Arm", "Crops", "Exact text, mean (range)", "CER", "Right / wrong / none",
                  "No date to score"], rows, left=2)


def adds_block(arms: dict) -> str:
    rows = []
    for suite in SUITES:
        cells = [suite]
        for lo, hi in (("exp", "exp+gen"), ("exp+gen", "all")):
            a, b = tally(arms[lo], suite), tally(arms[hi], suite)
            cells += [f"{b['exact'] - a['exact']:+.1f}", f"{b['right'] - a['right']:+.1f}",
                      f"{b['wrong'] - a['wrong']:+.1f}"]
        rows.append(cells)
    return table(["Suite", "gen: exact", "right", "wrong", "store: exact", "right", "wrong"], rows)


def strata_block(arms: dict) -> str:
    out = []
    for suite, strata in STRATA.items():
        rows = []
        for st in strata:
            cells = [st]
            for a in ARMS:
                t = tally(arms[a], suite, f"stratum:{st}")
                cells.append(f"{num(t['exact'])} ({num(t['wrong'])})")
            rows.append(cells)
        out += [f"**{suite}** (300 crops a stratum): exact text, and wrong reads in brackets, mean of 3 seeds", "",
                table(["Stratum", *(f"`{a}`" for a in ARMS)], rows), ""]
    return "\n".join(out).strip()


def tags_block(arms: dict) -> str:
    rows = []
    for suite in ("store-val", "store-train"):
        for group in ("all", *(f"tag:{t}" for t in TAGS)):
            ts = {a: tally(arms[a], suite, group) for a in ARMS}
            dated = ts["all"]["n"] - ts["all"]["no_truth"]
            rows.append([suite if group == "all" else "", group.removeprefix("tag:"),
                         f"{num(ts['all']['n'])} ({num(dated)})",
                         *(f"{num(ts[a]['exact'])}; {rwn(ts[a])}" for a in ARMS)])
    return table(["Suite", "Tag", "Crops (with a date)", *(f"`{a}`: exact; right / wrong / none" for a in ARMS)],
                 rows, left=2)


def gap_block(arms: dict) -> str:
    """The store-train gap: what `all` gains over `exp+gen` on the crops it trained on
    against on store-val's unseen designs, as counts and points of each suite."""
    rows = []
    for suite in ("store-train", "store-val"):
        a, b = tally(arms["exp+gen"], suite), tally(arms["all"], suite)
        dated = b["n"] - b["no_truth"]
        rows.append([suite, num(b["n"]), f"{num(a['exact'])} → {num(b['exact'])}",
                     f"{100 * (b['exact'] - a['exact']) / b['n']:+.1f}",
                     f"{num(b['n'] - a['exact'])}", f"{num(a['right'])} → {num(b['right'])} of {num(dated)}",
                     f"{num(a['wrong'])} → {num(b['wrong'])}"])
    return table(["Suite", "Crops", "Exact, `exp+gen` → `all`", "Gain, points", "Exact left to gain for `exp+gen`",
                  "Right", "Wrong"], rows)


def ms_block(arms: dict) -> str:
    rows = []
    for a in ARMS:
        ms = [s["suites"]["real-val"]["ms_a_crop"] for s in arms[a]]
        rows.append([f"`{a}`", f"{min(ms):.2f} to {max(ms):.2f}"])
    return table(["Arm", "ms a crop, real-val, both reads, 24 threads of `cn6`"], rows)


def block(runs_dir: Path) -> str:
    arms = load(runs_dir)
    missing = [a for a in ARMS if a not in arms]
    if missing:
        return f"Not yet: {', '.join(f'`{a}`' for a in missing)} not all scored."
    return "\n\n".join([
        "**The rules**, applied by the chain as their inputs came in, and worked out again here:",
        rules_block(arms, runs_dir),
        "**The runs** (each kept the checkpoint with the best exact text on real-val and synth-val-v2 pooled, "
        "decision 17):",
        runs_block(arms),
        "**The crop suites by arm**, mean of 3 seeds:",
        suites_block(arms),
        "**What each pile adds**, in mean counts: the generator's crops (`exp+gen` minus `exp`) and the store's "
        "(`all` minus `exp+gen`):",
        adds_block(arms),
        strata_block(arms),
        "**The store by tag**, mean of 3 seeds (store-val: v1-val and v3-val, designs none of training's; "
        "store-train: the training crops `all` saw):",
        tags_block(arms),
        "**The store-train gap** (memorisation): `all`'s gain over `exp+gen` on its own training crops and on "
        "store-val:",
        gap_block(arms),
        "**Speed on the cluster** (the scoring job's own timing):",
        ms_block(arms),
    ])


if __name__ == "__main__":
    m2_results.summarise(block, Path(__file__).with_name("README.md"), __doc__.split("\n")[0])
