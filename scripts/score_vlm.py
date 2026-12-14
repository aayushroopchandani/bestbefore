"""M3 S7, S7b: Qwen3-VL-2B read through llama.cpp as GGUF, checked against
the HF model (docs/m3-date-reader.md, "Qwen3-VL-2B", decisions 16 and 23).

    python scripts/score_vlm.py tensors --pair model=OURS.gguf,OFFICIAL.gguf [--identical model]   # tensor by tensor
    python scripts/score_vlm.py compare --photos 50 --hf DIR --gguf ours=MODEL,MMPROJ --gguf official=MODEL,MMPROJ
    python scripts/score_vlm.py val --gguf untrained=MODEL,MMPROJ [--grammar]    # every real-val and store-val photo
    python scripts/score_vlm.py grammar-diff --free RUN --grammar RUN     # what the grammar changed (decision 25)
    python scripts/score_vlm.py one --gguf ours=MODEL,MMPROJ --gpu-layers 99 --bin DIR   # the laptop (Metal)
  the crop arm (S7b):
    python scripts/score_vlm.py crop-speed --gguf untrained=MODEL,MMPROJ --layout 1x8 --layout 2x4
    python scripts/score_vlm.py crops --gguf untrained=MODEL,MMPROJ --suite real-val --servers 2 [--part 1/3]
    python scripts/score_vlm.py s2 --gguf untrained=MODEL,MMPROJ --servers 2    # S2's hand-drawn crops
    python scripts/score_vlm.py crops-compare --crops 20 --hf DIR --gguf smoke=MODEL,MMPROJ
    python scripts/score_vlm.py crops-report RUN [RUN ...]                      # parts' tallies merged

Every reader sees the same pixels: a photo is opened upright, shrunk to
1,600 px and resized to its model size (vlm.load_photo); the HF model gets
that image, llama-server the same image as PNG (lossless: a JPEG would be
decoded by two different decoders). Every answer is greedy, with each
token's probability from a plain softmax of its logits, and parsed by
vlm.parse_answer. The HF model runs in float32 on a CPU (its bf16 weights
exactly, no bf16 arithmetic: the reference).

compare: on N real-val photos (a sample fixed by SEED), each reader's
answers; then for each pair of readers, how many photos get the same text,
the same answer and the same expiry, and how far the expiry's confidence
moves where the text agrees; and each reader's seconds a photo.
val: every real-val and store-val photo, scored field by field against
its answer (vlm.score_answer). Store photos' answers stay in an owner-only
folder under $CHECKPOINT_DIR/m3/vlm/; results/runs/ gets counts only.

The crop arm (decision 23) reads a crop as the CTC readers do: the box at
R1's padding cut from its pile's record (data.plain_view), at its model
size (vlm.crop_image), read at decision 14's two turns, the read that holds
a date kept (crop_scores.choose_turn), scored by crop_scores.suite_row:
exact text, CER, the parser's date right / wrong / none, by stratum, tag
and shape. Several servers can read side by side, the job's CPUs split
between them (Servers); crop-speed measures which layout reads fastest.
Store crops' reads stay owner-only; results/runs/ gets counts, and each
read's confidence with its outcome (no key, no text) for the curves.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from bestbefore import m3, runs
from bestbefore.config import checkpoint_dir, generated_dir
from bestbefore.reader import crop_scores, parse, piles, shards, vlm

SEED = 0
LLAMA_SRC = Path.home() / "opt" / "llama.cpp"
CROP_CTX = 1024             # a crop's chat: about 100 visual tokens, 30 of prompt, CROP_MAX_NEW_TOKENS
VLM_READER = "qwen3vl"      # the crop arm's name beside S2's readers


def png(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def readers(specs: list[str]) -> dict[str, tuple[Path, Path]]:
    """--gguf NAME=MODEL,MMPROJ, as {name: (model, mmproj)}."""
    out = {}
    for spec in specs:
        name, files = spec.split("=", 1)
        model, mmproj = (Path(f) for f in files.split(","))
        for f in (model, mmproj):
            if not f.exists():
                sys.exit(f"{f} isn't there")
        out[name] = (model, mmproj)
    return out


# --- Our files against the official ones ---------------------------------------------------------------

def compare_files(ours: Path, official: Path) -> dict:
    """Two GGUF files key by key and tensor by tensor: names, types, shapes,
    bytes; where bytes differ, the values dequantized and their largest
    difference."""
    sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    import gguf
    a, b = gguf.GGUFReader(ours), gguf.GGUFReader(official)
    fa = {k: f.contents() for k, f in a.fields.items() if not k.startswith("GGUF.")}
    fb = {k: f.contents() for k, f in b.fields.items() if not k.startswith("GGUF.")}
    keys = {"same": sorted(k for k in fa if k in fb and fa[k] == fb[k]),
            "differ": {k: [str(fa[k])[:80], str(fb[k])[:80]] for k in sorted(fa) if k in fb and fa[k] != fb[k]},
            "ours_only": {k: str(fa[k])[:80] for k in sorted(set(fa) - set(fb))},
            "official_only": {k: str(fb[k])[:80] for k in sorted(set(fb) - set(fa))}}
    ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
    tensors = {"count": [len(ta), len(tb)], "ours_only": sorted(set(ta) - set(tb)),
               "official_only": sorted(set(tb) - set(ta)), "identical": 0, "differ": {}}
    for name in sorted(set(ta) & set(tb)):
        x, y = ta[name], tb[name]
        if x.tensor_type != y.tensor_type or list(x.shape) != list(y.shape):
            tensors["differ"][name] = {"types": [x.tensor_type.name, y.tensor_type.name],
                                       "shapes": [list(map(int, x.shape)), list(map(int, y.shape))]}
            continue
        if np.array_equal(x.data, y.data):
            tensors["identical"] += 1
            continue
        dx = gguf.quants.dequantize(x.data, x.tensor_type).astype(np.float32)
        dy = gguf.quants.dequantize(y.data, y.tensor_type).astype(np.float32)
        tensors["differ"][name] = {"type": x.tensor_type.name, "max_abs": float(np.abs(dx - dy).max()),
                                   "share_of_values": float(np.mean(dx != dy))}
    return {"files": [str(ours), str(official)], "sizes": [ours.stat().st_size, official.stat().st_size],
            "keys": keys, "tensors": tensors}


def tensors_cmd(args) -> None:
    pairs = {}
    for spec in args.pair:
        name, files = spec.split("=", 1)
        pairs[name] = tuple(Path(f) for f in files.split(","))
    record = runs.start_run(args.name, {"pairs": {k: [str(f) for f in v] for k, v in pairs.items()},
                                        "identical": args.identical})
    out = {}
    for name, (ours, official) in pairs.items():
        t0 = time.time()
        out[name] = compare_files(ours, official)
        t = out[name]["tensors"]
        print(f"{name}: {t['identical']} of {t['count']} tensors byte-identical, {len(t['differ'])} differ, "
              f"first only {len(t['ours_only'])}, second only {len(t['official_only'])}; keys differing "
              f"{sorted(out[name]['keys']['differ'])}, first only {sorted(out[name]['keys']['ours_only'])}, "
              f"second only {sorted(out[name]['keys']['official_only'])} ({time.time() - t0:.0f} s)", flush=True)
        runs.update_run(record, compared=out)
    print(f"run record {record}")
    apart = [n for n in args.identical if not same_tensors(out[n])]
    if apart:
        sys.exit(f"not every tensor byte-identical in {', '.join(apart)}")


def same_tensors(compared: dict) -> bool:
    """compare_files found the two files' tensors byte for byte alike (their
    metadata may differ): S11 holds a fine-tuned arm's projector to it,
    decision 24's one projector file for every model."""
    t = compared["tensors"]
    return not (t["differ"] or t["ours_only"] or t["official_only"]) and t["identical"] == t["count"][0]


# --- Reading photos ---------------------------------------------------------------------------------------

def read_hf(model_dir: Path, photos: list[vlm.ValPhoto], threads: int) -> tuple[list[dict], dict]:
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(threads)
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    info = {"load_seconds": round(time.time() - t0, 1), "dtype": "float32", "threads": torch.get_num_threads()}
    rows = []
    for k, photo in enumerate(photos):
        rows.append(vlm.answer_with(model, processor, vlm.load_photo(photo.image)))
        print(f"hf {k + 1}/{len(photos)} {rows[-1]['seconds']:.1f} s {rows[-1]['text']!r}", flush=True)
    del model
    return rows, info


def read_gguf(name: str, files: tuple[Path, Path], photos: list[vlm.ValPhoto], threads: int, logs: Path,
              binary: Path | None = None, gpu_layers: int = 0, grammar: str | None = None) -> tuple[list[dict], dict]:
    rows = []
    with vlm.LlamaServer(*files, threads=threads, log=logs / f"llama-{name}.log", binary=binary,
                         gpu_layers=gpu_layers) as server:
        peak = RssWatch(server.proc.pid)
        for k, photo in enumerate(photos):
            rows.append(server.ask(png(vlm.load_photo(photo.image)), grammar=grammar))
            print(f"{name} {k + 1}/{len(photos)} {rows[-1]['seconds']:.1f} s {rows[-1]['text']!r}", flush=True)
        info = {"load_seconds": server.load_seconds, "threads": threads, "gpu_layers": gpu_layers,
                "files": [str(f) for f in files], "peak_rss_gib": peak.stop()}
    return rows, info


class RssWatch:
    """The largest resident memory a process reaches, sampled every 0.2 s
    with ps (macOS and Linux alike)."""

    def __init__(self, pid: int):
        self.pid, self.peak, self._stop = pid, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True).stdout
            if out.strip():
                self.peak = max(self.peak, int(out.split()[0]))
            self._stop.wait(0.2)

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        return round(self.peak / 2**20, 3)          # ps reports KiB


def sample(photos: list[vlm.ValPhoto], n: int | None) -> list[vlm.ValPhoto]:
    if not n or n >= len(photos):
        return photos
    pick = sorted(np.random.default_rng(SEED).choice(len(photos), size=n, replace=False))
    return [photos[i] for i in pick]


def agreement(a: list[dict], b: list[dict]) -> dict:
    same_text = [x["text"] == y["text"] for x, y in zip(a, b)]
    conf = [abs(x["confidence"] - y["confidence"]) for x, y, s in zip(a, b, same_text)
            if s and x["confidence"] is not None and y["confidence"] is not None]
    probs = [abs(p - q) for x, y, s in zip(a, b, same_text) if s
             for (_, p), (_, q) in zip(x["tokens"], y["tokens"])]
    return {"photos": len(a), "same_text": sum(same_text), "same_answer": sum(x["answer"] == y["answer"] for x, y in zip(a, b)),
            "same_expiry": sum(x["answer"]["expiry"] == y["answer"]["expiry"] for x, y in zip(a, b)),
            "expiry_confidence_max_diff": round(max(conf), 5) if conf else None,
            "token_prob_mean_diff": round(float(np.mean(probs)), 6) if probs else None,
            "token_prob_max_diff": round(float(np.max(probs)), 5) if probs else None,
            "differ": [i for i, s in enumerate(same_text) if not s]}


def summary(rows: list[dict], photos: list[vlm.ValPhoto]) -> dict:
    tally: dict[str, Counter] = {}
    for row, photo in zip(rows, photos):
        for f, s in vlm.score_answer(photo.answer, row["answer"]).items():
            tally.setdefault(f, Counter())[s] += 1
    seconds = [r["seconds"] for r in rows]
    return {"photos": len(rows), "scored": sum(p.answer is not None for p in photos),
            **{f: dict(sorted(c.items())) for f, c in tally.items()},
            "problems": dict(Counter(p for r in rows for p in r["problems"])),
            "seconds_a_photo": {"mean": round(float(np.mean(seconds)), 2), "median": round(float(np.median(seconds)), 2),
                                "max": round(max(seconds), 2)} if seconds else None,
            "prompt_tokens": {"min": min(r["prompt_tokens"] or 0 for r in rows),
                              "max": max(r["prompt_tokens"] or 0 for r in rows)} if rows else None}


def compare_cmd(args) -> None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    photos = sample(vlm.val_photos("real-val"), args.photos)
    arms = readers(args.gguf)
    record = runs.start_run(args.name, {"photos": [p.key for p in photos], "hf": str(args.hf) if args.hf else None,
                                        "gguf": {k: [str(f) for f in v] for k, v in arms.items()},
                                        "threads": args.threads, "seed": SEED, "prompt": vlm.LLAMA_PROMPT,
                                        "code_sha256": runs.code_sha256(vlm, parse, sys.modules[__name__])})
    answers, info = {}, {}
    if args.hf:
        answers["hf"], info["hf"] = read_hf(args.hf, photos, args.threads)
        runs.update_run(record, info=info)
        runs.write_json(record / "answers.json", {"photos": [p.key for p in photos], **answers})
    for name, files in arms.items():
        answers[name], info[name] = read_gguf(name, files, photos, args.threads, record)
        runs.update_run(record, info=info)
        runs.write_json(record / "answers.json", {"photos": [p.key for p in photos], **answers})
    result = {"info": info, "by_reader": {k: summary(v, photos) for k, v in answers.items()},
              "agreement": {f"{x} vs {y}": agreement(answers[x], answers[y]) for x, y in combinations(answers, 2)}}
    runs.write_json(record / "answers.json", {"photos": [p.key for p in photos], **answers})
    runs.update_run(record, **result)
    for pair, a in result["agreement"].items():
        print(f"{pair}: same text {a['same_text']}/{a['photos']}, same answer {a['same_answer']}, "
              f"same expiry {a['same_expiry']}, expiry confidence moves at most {a['expiry_confidence_max_diff']}")
    for name, s in result["by_reader"].items():
        print(f"{name}: expiry {s.get('expiry')}, mfg {s.get('mfg')}, {s['seconds_a_photo']} s a photo")
    print(f"run record {record}")


def val_cmd(args) -> None:
    """Every validation photo, free or, with --grammar, held to
    vlm.ANSWER_GRAMMAR (decision 25: the arm's scored row)."""
    os.umask(0o077)                 # store-val's answers: owner-only
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    (name, files), = readers(args.gguf).items()
    grammar = vlm.ANSWER_GRAMMAR if args.grammar else None
    record = runs.start_run(f"m3-vlm-val-{name}" + ("-grammar" if grammar else ""),
                            {"gguf": [str(f) for f in files], "threads": args.threads, "prompt": vlm.LLAMA_PROMPT,
                             "grammar": grammar,
                             "code_sha256": runs.code_sha256(vlm, parse, sys.modules[__name__])})
    private = checkpoint_dir() / "m3" / "vlm" / record.name
    private.mkdir(parents=True)
    out = {}
    for set_name in vlm.VAL_SETS:
        photos = vlm.val_photos(set_name)
        rows, info = read_gguf(name, files, photos, args.threads, private, grammar=grammar)
        out[set_name] = {**summary(rows, photos), "server": info,
                         "by_tag": by_tag(rows, photos) if set_name == "store-val" else None,
                         "confidences": confidences(rows, photos)}
        runs.write_json(private / f"{set_name}.json", [{"key": p.key, "truth": None if p.answer is None else p.answer.as_dict(),
                                                        "tags": p.tags, **r} for p, r in zip(photos, rows)])
        runs.update_run(record, results=out, answers=str(private))
        print(f"{set_name}: {out[set_name]}", flush=True)
    print(f"run record {record}")


def confidences(rows: list[dict], photos: list[vlm.ValPhoto]) -> list[list]:
    """Each answer's expiry confidence (decision 15; None when it gives no
    date) and the expiry's score against the truth (vlm.score_answer: right,
    wrong, none, claimed or null; None with nothing to score), in the set's
    order: what R4 and the curves read, with no key and no text, as the crop
    arm's records keep a store read (S7b)."""
    return [[r["confidence"], vlm.score_answer(p.answer, r["answer"]).get("expiry")] for r, p in zip(rows, photos)]


def by_tag(rows: list[dict], photos: list[vlm.ValPhoto]) -> dict:
    out: dict[str, Counter] = {}
    for row, photo in zip(rows, photos):
        for f, s in vlm.score_answer(photo.answer, row["answer"]).items():
            out.setdefault(f"{f}: {photo.tags.get('tag')}", Counter())[s] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def one_cmd(args) -> None:
    (name, files), = readers(args.gguf).items()
    photos = [p for p in vlm.val_photos("real-val") if p.key == args.photo] if args.photo else \
        sample(vlm.val_photos("real-val"), 1)
    record = runs.start_run(f"m3-vlm-one-{name}", {"gguf": [str(f) for f in files], "photo": photos[0].key,
                                                   "threads": args.threads, "gpu_layers": args.gpu_layers,
                                                   "bin": str(args.bin)})
    rows, info = read_gguf(name, files, photos * args.repeat, args.threads, record, args.bin, args.gpu_layers)
    runs.write_json(record / "answers.json", rows)
    runs.update_run(record, info=info, answers=[{k: r[k] for k in ("text", "answer", "seconds", "timings")}
                                                for r in rows])
    print(json.dumps({"info": info, "answers": [{k: r[k] for k in ("text", "seconds", "timings")} for r in rows]},
                     indent=1))
    print(f"run record {record}")


# --- The crop arm (S7b, decision 23) -------------------------------------------------------------------

class Servers:
    """`count` llama-servers side by side, each with `threads` threads and
    CROP_CTX of context, the same files; `map` spreads reads over them, one
    at a time each, and returns them in order. Use as a context manager."""

    def __init__(self, files: tuple[Path, Path], count: int, threads: int, logs: Path, tag: str = "crops"):
        gpu = int(os.environ.get("LLAMA_GPU_LAYERS", "0"))        # the laptop's Metal, for a check there
        self.servers = [vlm.LlamaServer(*files, threads=threads, log=logs / f"llama-{tag}-{i}.log", ctx=CROP_CTX,
                                        gpu_layers=gpu) for i in range(count)]
        self.count, self.threads = count, threads

    def __enter__(self) -> Servers:
        t0 = time.time()
        started = []
        try:
            for s in self.servers:
                s.__enter__()
                started.append(s)
        except Exception:
            for s in started:
                s.__exit__(None, None, None)
            raise
        self.load_seconds = round(time.time() - t0, 1)
        self.peaks = [RssWatch(s.proc.pid) for s in self.servers]
        return self

    def __exit__(self, *exc) -> None:
        self.peak_rss_gib = [p.stop() for p in self.peaks]
        for s in self.servers:
            s.__exit__(*exc)

    def map(self, fn, items: list, say=None) -> list:
        """fn(server, item) for every item, the servers working at once."""
        import queue
        from concurrent.futures import ThreadPoolExecutor
        free: queue.Queue = queue.Queue()
        for s in self.servers:
            free.put(s)
        done = [0]
        lock = threading.Lock()

        def one(item):
            server = free.get()
            try:
                return fn(server, item)
            finally:
                free.put(server)
                with lock:
                    done[0] += 1
                    if say and (done[0] % 100 == 0 or done[0] == len(items)):
                        say(done[0])

        with ThreadPoolExecutor(self.count) as pool:
            return list(pool.map(one, items))

    def info(self) -> dict:
        return {"servers": self.count, "threads": self.threads, "ctx": CROP_CTX, "load_seconds": self.load_seconds,
                "peak_rss_gib": getattr(self, "peak_rss_gib", None)}


def transcribe_views(servers: Servers, views: list, say=None) -> list[dict]:
    """Every view read at decision 14's two turns (vlm.turned_views), each
    read with its view's index and turn; in turned_views' order."""
    turned = vlm.turned_views(views)

    def read(server, t):
        k, q, view = t
        return {**server.transcribe(png(vlm.crop_image(view))), "crop": k, "k": q}
    return servers.map(read, turned, say)


def layout(spec: str) -> tuple[int, int]:
    """'2x4': 2 servers of 4 threads."""
    count, threads = (int(x) for x in spec.lower().split("x"))
    return count, threads


def job_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def crop_root() -> Path:
    return generated_dir() / "m3" / "crops"


def crop_pad() -> float:
    decisions = runs.read_json(m3.DECISIONS_PATH)
    if decisions is None:
        sys.exit(f"no {m3.DECISIONS_PATH}: S2's crop recipe (R1) is needed for the padding")
    return m3.crop_recipe_used(decisions)["pad"]


def suite_crops(root: Path, name: str, part: tuple[int, int] | None = None,
                limit: int | None = None) -> list[shards.Crop]:
    """A suite's records in key order; part (k, n): the k-th of n runs of
    them (1-based), so a long suite splits into jobs."""
    env = shards.open_pile(root / name)
    try:
        found = list(shards.records(env, name))
    finally:
        env.close()
    if part:
        k, n = part
        size = -(-len(found) // n)
        found = found[(k - 1) * size:k * size]
    return found[:limit] if limit else found


def views_of(found: list[shards.Crop], pad: float) -> list:
    from bestbefore.reader import data
    return [data.plain_view(np.asarray(c.image()), c.box, pad) for c in found]


def crop_speed_cmd(args) -> None:
    """S7b's sizing: the first reads/2 real-val crops read both ways, once a
    layout (servers x threads), the wall time over the reads: seconds a
    read. The texts are compared across layouts (threads shouldn't change
    a greedy read; floating point may)."""
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    (name, files), = readers(args.gguf).items()
    layouts = [layout(x) for x in args.layout]
    cpus = job_cpus()
    if any(c * t > cpus for c, t in layouts):
        sys.exit(f"a layout asks for more than the job's {cpus} CPUs")
    pad = crop_pad()
    found = suite_crops(crop_root(), "real-val", limit=args.reads // 2)
    views = views_of(found, pad)
    record = runs.start_run(f"m3-vlm-crop-speed-{name}", {
        "gguf": [str(f) for f in files], "layouts": args.layout, "cpus": cpus, "reads": 2 * len(views),
        "pad": pad, "prompt": vlm.LLAMA_CROP_PROMPT, "host": os.uname().nodename,
        "code_sha256": runs.code_sha256(vlm, crop_scores, sys.modules[__name__])})
    results, texts = {}, {}
    for spec, (count, threads) in zip(args.layout, layouts):
        with Servers(files, count, threads, record, tag=spec) as servers:
            t0 = time.perf_counter()
            reads = transcribe_views(servers, views)
            wall = time.perf_counter() - t0
        texts[spec] = [r["text"] for r in reads]
        each = [r["seconds"] for r in reads]
        results[spec] = {**servers.info(), "wall_seconds": round(wall, 1),
                         "seconds_a_read": round(wall / len(reads), 3),
                         "read_seconds": {"mean": round(float(np.mean(each)), 3),
                                          "median": round(float(np.median(each)), 3), "max": round(max(each), 3)},
                         "prompt_tokens": {"min": min(r["prompt_tokens"] for r in reads),
                                           "max": max(r["prompt_tokens"] for r in reads)},
                         "predicted": {"mean": round(float(np.mean([r["timings"]["predicted_n"] for r in reads])), 1),
                                       "max": max(r["timings"]["predicted_n"] for r in reads)},
                         "prompt_ms_mean": round(float(np.mean([r["timings"]["prompt_ms"] for r in reads])), 1),
                         "predicted_ms_mean": round(float(np.mean([r["timings"]["predicted_ms"] for r in reads])), 1),
                         "same_text_as_first": sum(a == b for a, b in zip(texts[spec], texts[args.layout[0]]))}
        runs.update_run(record, results=results)
        runs.write_json(record / f"reads-{spec}.json", [{k: r[k] for k in ("crop", "k", "text", "score", "seconds",
                                                                              "prompt_tokens", "timings")}
                                                         for r in reads])
        print(f"{spec}: {results[spec]['seconds_a_read']} s a read ({len(reads)} reads in "
              f"{results[spec]['wall_seconds']} s), servers ready in {servers.load_seconds} s, "
              f"same text as {args.layout[0]}: {results[spec]['same_text_as_first']}", flush=True)
    print(f"run record {record}")


def crops_cmd(args) -> None:
    """One crop suite (or a part of it) through llama-server, scored."""
    os.umask(0o077)                 # store crops' reads: owner-only
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    (name, files), = readers(args.gguf).items()
    part = tuple(int(x) for x in args.part.split("/")) if args.part else None
    threads = args.threads or job_cpus() // args.servers
    pad = crop_pad()
    digest = m3.check_parser()
    for suite in args.suite:
        found = suite_crops(crop_root(), suite, part, args.limit)
        views = views_of(found, pad)
        private = suite in piles.PRIVATE
        tag = f"-part{part[0]}of{part[1]}" if part else ""
        record = runs.start_run(f"m3-vlm-crops-{name}-{suite}{tag}", {
            "gguf": [str(f) for f in files], "suite": suite, "part": args.part, "limit": args.limit,
            "crops": len(found), "first": found[0].key if found else None, "last": found[-1].key if found else None,
            "pad": pad, "parse_sha256": digest, "prompt": vlm.LLAMA_CROP_PROMPT,
            "max_new_tokens": vlm.CROP_MAX_NEW_TOKENS, "servers": args.servers, "threads": threads,
            "host": os.uname().nodename, "manifest_sha256": piles.sha256_file(crop_root() / suite / "manifest.json"),
            "code_sha256": runs.code_sha256(vlm, crop_scores, parse, sys.modules[__name__])})
        folder = checkpoint_dir() / "m3" / "vlm" / record.name if private else record
        folder.mkdir(parents=True, exist_ok=True)
        with Servers(files, args.servers, threads, folder) as servers:
            t0 = time.perf_counter()            # the servers are up: reading only
            reads = transcribe_views(servers, views, say=lambda n: print(
                f"{suite}: {n} of {2 * len(views)} reads, {time.perf_counter() - t0:.0f} s", flush=True))
            wall = time.perf_counter() - t0
        chosen = vlm.choose_reads(reads, len(views))
        rows = [crop_scores.suite_row(suite, c, r, "tall" if v.shape[0] > v.shape[1] else "wide")
                for c, r, v in zip(found, chosen, views)]
        with open(folder / "reads.jsonl", "w") as f:
            for r in reads:
                f.write(json.dumps({**r, "key": found[r["crop"]].key}, ensure_ascii=False) + "\n")
        runs.write_json(folder / "rows.json", rows)
        tally = crop_scores.suite_tally(rows)
        runs.update_run(record, tally=tally, server=servers.info(), wall_seconds=round(wall, 1),
                        seconds_a_read=round(wall / len(reads), 3), reads=len(reads),
                        confidences=[[round(r["score"], 4), r["outcome"], r["exact"]] for r in rows],
                        reads_folder=str(folder), ended=time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"{suite}{tag}: {json.dumps(tally['all'])}; {wall / len(reads):.2f} s a read\nrun record {record}",
              flush=True)


def crops_report_cmd(args) -> None:
    """The parts' tallies, merged suite by suite (crop_scores.merge_tallies)."""
    by_suite: dict[str, list] = {}
    for run in args.runs:
        record = runs.read_json(Path(run) / "run.json")
        by_suite.setdefault(record["config"]["suite"], []).append(record)
    out = {}
    for suite, records in by_suite.items():
        out[suite] = {"tally": crop_scores.merge_tallies([r["tally"] for r in records]),
                      "parts": len(records), "reads": sum(r["reads"] for r in records),
                      "wall_seconds": round(sum(r["wall_seconds"] for r in records), 1)}
        a = out[suite]["tally"]["all"]
        print(f"{suite}: {a['n']} crops, exact {a['exact']}, cer {a['cer']}, right / wrong / none "
              f"{a['right']} / {a['wrong']} / {a['none']} (no truth {a['no_truth']}), right way up {a['upright']}, "
              f"{a['seconds']} s a crop ({len(records)} part(s))")
    if args.out:
        runs.write_json(Path(args.out), out)


def s2_cmd(args) -> None:
    """S2's hand-drawn crops (its own PNGs, real-val's and the store's) at
    R1's pad, read as cut and at decision 14's turns: S2's reads' format,
    scored by crop_scores as S2 scored its readers, into an owner-only
    folder beside S2's run. R1 isn't touched: it counts m3.CROP_READERS."""
    os.umask(0o077)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    from PIL import Image
    from bestbefore.reader import crops as crops_mod
    (name, files), = readers(args.gguf).items()
    decisions = runs.read_json(m3.DECISIONS_PATH) or {}
    s2_run = decisions["crop_recipe"]["run"]
    s2 = generated_dir() / "m3" / "crop-experiment" / s2_run
    info = json.loads((s2 / "crops.json").read_text())
    pad = m3.crop_recipe_used(decisions)["pad"]
    digest = m3.check_parser()
    threads = args.threads or job_cpus() // args.servers
    record = runs.start_run(f"m3-crop-vlm-{name}", {
        "gguf": [str(f) for f in files], "s2_run": s2_run, "pad": pad, "parse_sha256": digest,
        "prompt": vlm.LLAMA_CROP_PROMPT, "servers": args.servers, "threads": threads, "host": os.uname().nodename,
        "code_sha256": runs.code_sha256(vlm, crop_scores, sys.modules[__name__])})
    folder = generated_dir() / "m3" / "crop-experiment" / record.name
    folder.mkdir(parents=True)
    os.chmod(folder, 0o700)
    jobs = []
    for c in info["crops"][:args.limit]:
        with Image.open(s2 / c["files"][f"{pad:g}"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        for k in ((0, *crops_mod.turns(True)) if c["shape"] == "tall" else crops_mod.turns(False)):
            jobs.append((c["key"], k, np.ascontiguousarray(np.rot90(rgb, k))))
    with Servers(files, args.servers, threads, folder, tag="s2") as servers:
        t0 = time.perf_counter()                # the servers are up: reading only
        got = servers.map(lambda server, j: server.transcribe(png(vlm.crop_image(j[2]))), jobs,
                          say=lambda n: print(f"{n} of {len(jobs)} reads, {time.perf_counter() - t0:.0f} s",
                                              flush=True))
        wall = time.perf_counter() - t0
    reads = [{"key": key, "reader": VLM_READER, "mode": "alone", "pad": float(pad), "k": k, "text": r["text"],
              "lines": 1, "scores": [r["score"]], "score": r["score"], "ms": round(1000 * r["seconds"], 2),
              "prompt_tokens": r["prompt_tokens"], "timings": r["timings"]}
             for (key, k, _), r in zip(jobs, got)]
    with open(folder / "reads.jsonl", "w") as f:
        for r in reads:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    crops_used = info["crops"][:args.limit]
    rows = crop_scores.score_rows(crops_used, reads, readers=(VLM_READER,), modes=("alone", "turned"), pads=(pad,))
    with open(folder / "scored.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"parse_sha256": digest, "counts": crop_scores.tally(rows), "ms": crop_scores.mean_ms(rows),
               "server": servers.info(), "reads": len(reads), "wall_seconds": round(wall, 1),
               "seconds_a_read": round(wall / len(reads), 3)}
    (folder / "crops.json").write_text(json.dumps({"run": str(record), "s2_run": s2_run, "crops": crops_used}))
    runs.write_json(folder / "summary.json", summary)
    runs.update_run(record, folder=str(folder), **summary)
    for cfg, groups in summary["counts"].items():
        print(f"{cfg}: " + "; ".join(f"{g} {t['right']} / {t['wrong']} / {t['none']}"
                                     for g, t in groups.items()) + f"; {summary['ms'][cfg]} ms a crop")
    print(f"run record {record}")


def crops_compare_cmd(args) -> None:
    """The merged HF model (float32 on the CPU, one crop at a time) against
    GGUF files, on the first N real-val crops read both ways: the same text,
    and how far the tokens' probabilities move where it agrees."""
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    arms = readers(args.gguf)
    pad = crop_pad()
    found = suite_crops(crop_root(), "real-val", limit=args.crops)
    turned = vlm.turned_views(views_of(found, pad))
    images = [vlm.crop_image(v) for _, _, v in turned]
    record = runs.start_run(args.name, {"crops": [c.key for c in found], "hf": str(args.hf),
                                        "gguf": {k: [str(f) for f in v] for k, v in arms.items()},
                                        "threads": args.threads, "pad": pad, "prompt": vlm.LLAMA_CROP_PROMPT,
                                        "code_sha256": runs.code_sha256(vlm, sys.modules[__name__])})
    torch.set_num_threads(args.threads)
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.hf, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(args.hf)
    load = round(time.time() - t0, 1)
    answers = {"hf": [vlm.transcribe_with(model, processor, [im])[0] for im in images]}
    info = {"hf": {"load_seconds": load, "threads": torch.get_num_threads(),
                   "seconds_a_read": round(float(np.mean([r["seconds"] for r in answers["hf"]])), 3)}}
    del model
    for name, files in arms.items():
        with Servers(files, 1, args.threads, record, tag=name) as servers:
            answers[name] = servers.map(lambda server, im: server.transcribe(png(im)), images)
        info[name] = {**servers.info(),
                      "seconds_a_read": round(float(np.mean([r["seconds"] for r in answers[name]])), 3)}
    runs.write_json(record / "reads.json", {"reads": [[k, q] for k, q, _ in turned], **{
        n: [{"text": r["text"], "score": r["score"], "tokens": r["tokens"]} for r in rs] for n, rs in answers.items()}})
    pairs = {}
    for x, y in combinations(answers, 2):
        a, b = answers[x], answers[y]
        same = [p["text"] == q["text"] for p, q in zip(a, b)]
        probs = [abs(u - v) for p, q, s in zip(a, b, same) if s for (_, u), (_, v) in zip(p["tokens"], q["tokens"])]
        pairs[f"{x} vs {y}"] = {"reads": len(a), "same_text": sum(same),
                                "score_max_diff": round(max((abs(p["score"] - q["score"]) for p, q, s in
                                                             zip(a, b, same) if s), default=0.0), 5),
                                "token_prob_max_diff": round(max(probs), 5) if probs else None,
                                "differ": [{"crop": found[turned[i][0]].key, "k": turned[i][1], x: a[i]["text"],
                                            y: b[i]["text"]} for i, s in enumerate(same) if not s]}
        print(f"{x} vs {y}: same text {sum(same)}/{len(a)}, least-sure token moves at most "
              f"{pairs[f'{x} vs {y}']['score_max_diff']}", flush=True)
    runs.update_run(record, info=info, agreement=pairs)
    print(f"run record {record}")



def grammar_diff_cmd(args) -> None:
    """Decision 25's check: the photo arm's free answers (S7's run) against
    its constrained ones, photo by photo. Each field's score before and
    after (none -> right, none -> wrong, ...); every photo whose answer
    changed, both texts, into an owner-only file beside the constrained
    answers; counts into the constrained run's record."""
    os.umask(0o077)
    free_run, held_run = runs.read_json(Path(args.free) / "run.json"), runs.read_json(Path(args.grammar) / "run.json")
    free_dir, held_dir = Path(free_run["answers"]), Path(held_run["answers"])
    out, changed = {}, {}
    for set_name in vlm.VAL_SETS:
        free = {r["key"]: r for r in json.loads((free_dir / f"{set_name}.json").read_text())}
        held = {r["key"]: r for r in json.loads((held_dir / f"{set_name}.json").read_text())}
        if set(free) != set(held):
            sys.exit(f"{set_name}: the two runs read other photos")
        moves: dict[str, Counter] = {f: Counter() for f in vlm.FIELDS}
        rows = []
        for key, a in free.items():
            b = held[key]
            truth = None if a["truth"] is None else vlm.Answer(*(vlm.to_expiry(a["truth"][f]) for f in vlm.FIELDS))
            sa, sb = vlm.score_answer(truth, a["answer"]), vlm.score_answer(truth, b["answer"])
            for f in sa:
                moves[f][f"{sa[f]} -> {sb[f]}"] += 1
            if a["answer"] != b["answer"]:
                rows.append({"key": key, "truth": a["truth"], "tag": a["tags"].get("tag"), "free": a["text"],
                             "constrained": b["text"], "free_scores": sa, "constrained_scores": sb,
                             "constrained_confidence": b["confidence"]})
        out[set_name] = {f: dict(sorted(c.items())) for f, c in moves.items()}
        out[set_name]["answers_changed"] = len(rows)
        changed[set_name] = rows
        print(f"{set_name}: {len(rows)} answers changed; expiry {out[set_name]['expiry']}", flush=True)
        for r in rows:
            print(f"  {r['key']} ({r['tag']}): truth {r['truth']}; free {r['free']!r} {r['free_scores']}; "
                  f"constrained {r['constrained']!r} {r['constrained_scores']}, confidence "
                  f"{r['constrained_confidence']}", flush=True)
    runs.write_json(held_dir / "grammar-diff.json", changed)
    runs.update_run(Path(args.grammar), grammar_diff={"free_run": Path(args.free).name, **out})
    print(f"changed answers in {held_dir / 'grammar-diff.json'}")


def confidences_cmd(args) -> None:
    """R4's input for a photo pass recorded before records kept it (S7b's
    untrained, constrained: S12): its owner-only answers read again, each
    answer's expiry confidence and score (`confidences`, as val keeps them
    since S11), into a record of its own, m3-vlm-val-<model>-confidences:
    counts and confidences, no key, no text. Each set's photos and truths
    must be the ones val_photos gives now."""
    found = None
    for d in reversed(m3.run_dirs(f"vlm-val-{args.model}")):
        rec = runs.read_json(d / "run.json")
        if rec and all(s in (rec.get("results") or {}) for s in vlm.VAL_SETS):
            found = d, rec
            break
    if found is None:
        sys.exit(f"no finished run m3-vlm-val-{args.model}")
    run_dir, rec = found
    answers = Path(rec["answers"])
    out = {}
    for set_name in vlm.VAL_SETS:
        rows = json.loads((answers / f"{set_name}.json").read_text())
        photos = vlm.val_photos(set_name)
        if [r["key"] for r in rows] != [p.key for p in photos] or any(
                r["truth"] != (None if p.answer is None else p.answer.as_dict()) for r, p in zip(rows, photos)):
            sys.exit(f"{set_name}: {run_dir.name} read other photos or truths than val_photos gives now")
        out[set_name] = {"photos": len(rows), "confidences": confidences(rows, photos)}
        print(f"{set_name}: {len(rows)} answers", flush=True)
    record = runs.start_run(f"m3-vlm-val-{args.model}-confidences",
                            {"from": run_dir.name, "code_sha256": runs.code_sha256(vlm, sys.modules[__name__])})
    runs.update_run(record, results=out)
    print(f"run record {record}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tensors")
    t.add_argument("--pair", action="append", required=True, help="NAME=OURS,OTHER: two GGUF files")
    t.add_argument("--name", default="m3-vlm-gguf-files")
    t.add_argument("--identical", action="append", default=[],
                   help="NAME: a pair whose tensors must all be byte-identical, or it exits 1")
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    for name in ("compare", "val", "one", "crop-speed", "crops", "s2", "crops-compare"):
        p = sub.add_parser(name)
        p.add_argument("--gguf", action="append", default=[], help="NAME=MODEL,MMPROJ")
        p.add_argument("--threads", type=int, default=None if name in ("crops", "s2") else threads,
                       help="threads a server (crops, s2: the job's CPUs over --servers)")
    sub.choices["val"].add_argument("--grammar", action="store_true", help="answers held to vlm.ANSWER_GRAMMAR")
    sp = sub.choices["crop-speed"]
    sp.add_argument("--reads", type=int, default=100)
    sp.add_argument("--layout", action="append", required=True, help="SERVERSxTHREADS, e.g. 2x4")
    for name in ("crops", "s2"):
        p = sub.choices[name]
        p.add_argument("--servers", type=int, default=1)
        p.add_argument("--limit", type=int, help="the first N crops (a smoke)")
    cr = sub.choices["crops"]
    cr.add_argument("--suite", action="append", required=True,
                    choices=piles.SUITES + piles.STORE_SUITES)
    cr.add_argument("--part", help="K/N: the K-th of N runs of the suite's crops")
    cc = sub.choices["crops-compare"]
    cc.add_argument("--crops", type=int, default=20)
    cc.add_argument("--hf", type=Path, required=True, help="an HF model folder, read in float32 on the CPU")
    cc.add_argument("--name", default="m3-vlm-crop-smoke-gguf")
    cf = sub.add_parser("confidences")
    cf.add_argument("--model", required=True, help="the photo pass, as vlm-val-<model>: untrained-grammar, ...")
    gd = sub.add_parser("grammar-diff")
    gd.add_argument("--free", required=True, help="the free answers' run record (S7's vlm-val)")
    gd.add_argument("--grammar", required=True, help="the constrained answers' run record")
    rp = sub.add_parser("crops-report")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--out", help="write the merged tallies here (JSON)")
    c = sub.choices["compare"]
    c.add_argument("--photos", type=int, default=50)
    c.add_argument("--hf", type=Path, help="an HF model folder, read in float32 on the CPU")
    c.add_argument("--name", default="m3-vlm-gguf-check")
    o = sub.choices["one"]
    o.add_argument("--photo", help="a real-val key, e.g. real-val/img_00003.jpg (default: the sample's first)")
    o.add_argument("--gpu-layers", type=int, default=99)
    o.add_argument("--bin", type=Path, help="llama.cpp's bin folder")
    o.add_argument("--repeat", type=int, default=2, help="read it this many times (the first warms up)")
    args = parser.parse_args()
    {"tensors": tensors_cmd, "compare": compare_cmd, "val": val_cmd, "one": one_cmd, "crop-speed": crop_speed_cmd,
     "crops": crops_cmd, "s2": s2_cmd, "crops-compare": crops_compare_cmd,
     "crops-report": crops_report_cmd, "grammar-diff": grammar_diff_cmd,
     "confidences": confidences_cmd}[args.command](args)


if __name__ == "__main__":
    main()
