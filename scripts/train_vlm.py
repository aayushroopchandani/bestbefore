"""M3 S7, S7b: Qwen3-VL-2B fine-tuned with LoRA, our own loop on transformers
and peft (docs/m3-date-reader.md, "Qwen3-VL-2B", decisions 18, 23 and 24).

    python scripts/train_vlm.py train --seed 0                                  # the photo arm's GPU run (S9's chain)
    python scripts/train_vlm.py train --task crops --seed 0                     # the crop arm's GPU run
    python scripts/train_vlm.py train --smoke --device cpu --threads 22         # S7's CPU smoke
    python scripts/train_vlm.py train --task crops --smoke --device cpu         # S7b's CPU smoke
    python scripts/train_vlm.py merge --adapter DIR --out DIR                   # the LoRA folded in, for GGUF

What supervised fine-tuning is, here: each example is the prompt with its
image, then the answer it should give ({"expiry": ..., "mfg": ...} and
<|im_end|>). The model reads it all at once, predicting every next token,
and the loss is the cross-entropy on the answer's tokens only
(vlm.model_inputs labels everything else IGNORE): it learns what to say,
not to repeat the prompt.

The recipe (RECIPE): the base model in bf16 (float32 on a CPU); LoRA r 16,
alpha 32, dropout 0.05 on the language model's attention and MLP
projections, the vision tower and its merger frozen; AdamW, lr 1e-4,
cosine to 0 after a 3% linear warmup, weight decay 0 (the plan names none),
gradients clipped at 1.0; micro-batches of 4, 4 accumulated a step;
gradient checkpointing; one epoch over the VLM set (vlm.epoch: every
example once, the store's 3 times, shuffled by the seed). Validated EVALS
times (every 20%) on the real-val and store-val photos, the model
answering greedily (vlm.answer_with); its adapter saved each time. The run
keeps its last adapter: one epoch, no checkpoint chosen.

--smoke (S7's CPU check): SMOKE's few steps of the same loop, micro-batches
of 1, the loss on PROBE examples (held apart from the steps) before and
after, and 2 photos of each validation set answered; then `merge` and the
GGUF path (m3_cpu.sbatch vlm-smoke) prove a trained adapter converts.
On a GPU (the chain's smoke, S9: the loop's first GPU run) --smoke keeps
the fine-tune's own micro-batches, 4 x 4 (the crop arm's 16), and its first
step takes the set's largest photos, the store's, so it meets the
fine-tune's peak memory and speed in bf16; its run is named apart from the
CPU smoke's (run_name: -gpu).

--task crops, the crop arm (decision 23): the same loop and recipe, each
example a crop of the CTC readers' own stream (data.Stream's draw and cut:
data.Mix over `all` by m3.PILE_WEIGHT, the store by design, S5's
visibility cut-off, data.augmented_view at R1's padding), seeded per run
and loader worker as that stream is; the crop at its model size
(vlm.crop_image), CROP_PROMPT, and its text as printed then <|im_end|> the
only labelled tokens. m3.BUDGET["vlm-crop"] crops in micro-batches of 16,
no accumulation (the photo arm's effective batch). Scored m3.VLM_EVALS
times (every 20%) on m3.CHECKPOINT_SUITES' crops pooled (exact text, read
both ways, decision 14, in left-padded batches: vlm.transcribe_with); each
adapter saved, the best kept as `adapter` (decision 17). Its --smoke:
CROP_SMOKE's steps on a CPU in float32, the loss on probe crops drawn apart
(plain views, another seed) before and after, a few crops of each suite
read, then merge and convert (m3_cpu.sbatch vlm-crop-smoke).

The adapter has seen store photos: the checkpoint folder is owner-only
(umask 077), and per-photo answers on store-val stay in it. results/runs/
gets counts only, and progress.json (runs.Progress), which the chain's
watchdog reads.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch

from bestbefore import m3, runs
from bestbefore.config import checkpoint_dir, generated_dir
from bestbefore.reader import data, metrics, parse, piles, shards, vlm

RECIPE = {"lr": 1e-4, "warmup": 0.03, "micro": 4, "accum": 4, "weight_decay": 0.0, "clip": 1.0, "epochs": 1}
EVALS = 5                       # validated every 20%
SMOKE = {"steps": 6, "micro": 1, "accum": 2, "probe": 8, "val": 2}
WORKERS = 8                     # loader workers on a GPU node
# The crop arm (decision 23): the photo arm's recipe, its effective batch of
# 16 as micro-batches of 16 with no accumulation, a budget of crops seen.
CROP_RECIPE = {**{k: v for k, v in RECIPE.items() if k != "epochs"}, "micro": 16, "accum": 1,
               "budget": m3.BUDGET["vlm-crop"], "arm": "all"}
CROP_SMOKE = {"steps": 6, "micro": 16, "probe": 32, "val": 8}
CROP_EVAL_BATCH = 32            # crops read at once at a checkpoint (left-padded)
PROBE_SEED = 1000               # added to the run's seed, as reader/train.py's: the probe isn't the stream's draw


def run_name(task: str, smoke: bool, seed: int, device: str) -> str:
    """A run's name: the fine-tune's m3-vlm-ft-s<seed> (the crop arm's
    m3-vlm-crop-ft-s<seed>); S7's and S7b's CPU smokes m3-vlm-smoke and
    m3-vlm-crop-smoke; the chain's GPU smokes the same with -gpu, so the
    chain never takes a CPU smoke for its own (S9)."""
    base = "m3-vlm-crop" if task == "crops" else "m3-vlm"
    if not smoke:
        return f"{base}-ft-s{seed}"
    return f"{base}-smoke" + ("-gpu" if device == "cuda" else "")


def recipe_for(task: str, smoke: bool, device: str) -> dict:
    """The recipe a run trains with: the arm's own; a CPU smoke with
    SMOKE's (CROP_SMOKE's) micro-batches; a GPU smoke with the fine-tune's,
    whose memory and speed it is there to meet (S9)."""
    recipe = dict(CROP_RECIPE if task == "crops" else RECIPE)
    if smoke and device == "cpu":
        recipe.update({"micro": CROP_SMOKE["micro"]} if task == "crops"
                      else {"micro": SMOKE["micro"], "accum": SMOKE["accum"]})
    return recipe


def largest_first(order: list[int], kinds: list[str], n: int) -> list[int]:
    """`order` with its first n store examples moved to the front, the
    rest in their order: the store's photos are the set's largest (the
    cap's 1,850 visual tokens, S7), so a GPU smoke's first step meets the
    fine-tune's peak memory."""
    store = [k for k, i in enumerate(order) if kinds[i] == "store"][:n]
    return [order[k] for k in store] + [i for k, i in enumerate(order) if k not in set(store)]


def base_dir() -> Path:
    return checkpoint_dir() / "pretrained" / "Qwen3-VL-2B-Instruct"


def set_dir() -> Path:
    return generated_dir() / "m3" / "vlm-set"


# --- Data ---------------------------------------------------------------------------------------

class Examples:
    """The set's records in a given order, as model inputs (a torch
    Dataset by duck typing). Each loader worker opens the LMDB itself."""

    def __init__(self, root: Path, order: list[int], processor):
        self.root, self.order, self.processor = root, order, processor
        self.env = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int) -> dict:
        if self.env is None:
            self.env = shards.open_pile(self.root)
        ex = vlm.get(self.env, self.order[i])
        return vlm.model_inputs(self.processor, ex.image(), ex.answer)

    def close(self) -> None:
        """Close the LMDB. One the main process leaves open is inherited by
        every loader worker forked after it, and LMDB then refuses the
        worker's own open ("already open in this process")."""
        if self.env is not None:
            self.env.close()
            self.env = None


def loader(dataset: Examples, micro: int, workers: int, pad_id: int):
    return torch.utils.data.DataLoader(dataset, batch_size=micro, shuffle=False, num_workers=workers,
                                       collate_fn=partial(vlm.collate, pad_id=pad_id),
                                       persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())


# --- The crop arm's data (decision 23) ------------------------------------------------------------

def crop_root() -> Path:
    return generated_dir() / "m3" / "crops"


def crop_pad() -> tuple[float, dict]:
    """R1's padding, as every M3 crop uses it (m3.crop_recipe_used)."""
    decisions = runs.read_json(m3.DECISIONS_PATH)
    if decisions is None:
        sys.exit(f"no {m3.DECISIONS_PATH}: S2's crop recipe (R1) is needed for the padding")
    recipe = m3.crop_recipe_used(decisions)
    return recipe["pad"], recipe


class Crops(torch.utils.data.IterableDataset):
    """The CTC readers' own stream (data.Stream's draw and cut), one crop at
    a time, each as the crop arm's inputs: the view at its model size,
    CROP_PROMPT and its text (vlm.model_inputs), with the pile it came from.
    Each loader worker opens its own piles and draws with its own
    generator, seeded by (seed, worker) as data.Stream's: for one seed it
    draws the records that stream draws, in the order it draws them (the
    stream then sorts each pool by width; here nothing is sorted)."""

    def __init__(self, root: Path, mix: data.Mix, pad: float, seed: int, processor, augment: bool = True):
        self.stream = data.Stream(root, mix, 1, pad, seed, augment=data.Augment() if augment else None)
        self.processor = processor

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.stream.seed, info.id if info else 0])
        envs: dict = {}
        try:
            while True:
                view, text, p, _ = self.stream.sample(rng, envs)
                item = vlm.model_inputs(self.processor, vlm.crop_image(view), text, prompt=vlm.CROP_PROMPT)
                item["pile"] = p
                yield item
        finally:
            for env in envs.values():
                env.close()


def collate_crops(items: list[dict], pad_id: int) -> dict:
    """vlm.collate, with each crop's pile (its number in the mix) beside the batch."""
    batch = vlm.collate([{k: v for k, v in it.items() if k != "pile"} for it in items], pad_id)
    batch["piles"] = torch.tensor([it["pile"] for it in items])
    return batch


def crop_loader(dataset: Crops, micro: int, workers: int, pad_id: int):
    return torch.utils.data.DataLoader(dataset, batch_size=micro, num_workers=workers,
                                       collate_fn=partial(collate_crops, pad_id=pad_id),
                                       persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
                                       worker_init_fn=data.worker_init if workers else None)


def take(dataset: Crops, n: int) -> list[dict]:
    """The first n crops of a stream, read in this process; its piles closed
    after, so no loader forked later inherits them (S7, job 74162)."""
    it = iter(dataset)
    try:
        return [{k: v for k, v in next(it).items() if k != "pile"} for _ in range(n)]
    finally:
        it.close()


def read_suites(model, processor, suites: dict[str, tuple[list, list[str]]], batch: int) -> dict:
    """Decision 17 for the crop arm: each suite's crops read both ways by the
    model (vlm.transcribe_with), the read decision 14 keeps, its exact text
    and character error rate; `pooled`, exact text over every crop."""
    model.eval()
    out, right, total = {}, 0, 0
    for name, (views, texts) in suites.items():
        turned = vlm.turned_views(views)
        reads = vlm.transcribe_with(model, processor, [vlm.crop_image(v) for _, _, v in turned], batch)
        for r, (_, q, _) in zip(reads, turned):
            r["k"] = q
        chosen = vlm.choose_reads(reads, len(views))
        exact = [metrics.exact(r["text"], t) for r, t in zip(chosen, texts)]
        out[name] = {"exact": sum(exact) / len(exact), "n": len(exact),
                     "cer": float(np.mean([metrics.cer(r["text"], t) for r, t in zip(chosen, texts)])),
                     "seconds_a_read": round(float(np.mean([r["seconds"] for r in reads])), 4)}
        right, total = right + sum(exact), total + len(exact)
    out["pooled"] = right / total
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.train()
    return out


# --- The model ------------------------------------------------------------------------------------

def load_model(device: str, dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(base_dir(), dtype=dtype).to(device)
    return model, AutoProcessor.from_pretrained(base_dir())


def with_lora(model, seed: int):
    """The model with LoRA on vlm.LORA_TARGETS, every other weight frozen;
    refuses if anything else would train."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(target_modules=vlm.LORA_TARGETS, bias="none", **vlm.LORA))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    stray = [n for n in trainable if "lora_" not in n or ".language_model.layers." not in n]
    if stray or not trainable:
        raise RuntimeError(f"weights outside the language model's LoRA would train: {stray[:5]}")
    return model


def lr_at(step: int, steps: int, lr: float, warmup: float) -> float:
    """Linear warmup over the first `warmup` share of the steps, then
    cosine down to 0 (step counts from 0)."""
    w = max(1, round(warmup * steps))
    if step < w:
        return lr * (step + 1) / w
    return lr * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))


def probe_loss(model, items, pad_id: int) -> float:
    """The mean loss on each of `items` (a dataset or a list of model
    inputs), one at a time, in eval mode (no dropout): the smoke's
    held-apart measure. A dataset is closed after."""
    model.eval()
    losses = []
    with torch.inference_mode():
        for i in range(len(items)):
            batch = {k: v.to(model.device) for k, v in vlm.collate([items[i]], pad_id).items()}
            losses.append(model(**batch).loss.item())
    if hasattr(items, "close"):
        items.close()
    model.train()
    return float(np.mean(losses))


def validate(model, processor, limit: int | None, private: Path, step: int) -> dict:
    """real-val and store-val photos answered greedily, scored field by
    field; per-photo answers into the private folder, counts returned."""
    model.eval()
    summary = {}
    for name in vlm.VAL_SETS:
        photos = vlm.val_photos(name)[:limit] if limit else vlm.val_photos(name)
        rows, tally = [], {}
        for photo in photos:
            said = vlm.answer_with(model, processor, vlm.load_photo(photo.image))
            scores = vlm.score_answer(photo.answer, said["answer"])
            rows.append({"key": photo.key, "truth": None if photo.answer is None else photo.answer.as_dict(),
                         "tags": photo.tags, **{k: said[k] for k in ("text", "answer", "problems", "confidence",
                                                                     "prompt_tokens", "seconds")}, "scores": scores})
            for f, s in scores.items():
                tally.setdefault(f, {}).setdefault(s, 0)
                tally[f][s] += 1
            tally.setdefault("problems", 0)
            tally["problems"] += bool(said["problems"])
        runs.write_json(private / f"val-{name}-step{step}.json", rows)
        summary[name] = {"photos": len(photos), "scored": sum(bool(r["scores"]) for r in rows), **tally,
                         "seconds_a_photo": round(float(np.mean([r["seconds"] for r in rows])), 2) if rows else None}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.train()
    return summary


# --- Training -------------------------------------------------------------------------------------

@dataclass
class Task:
    """What differs between the arms; the loop is one. `evaluate(model,
    processor, step, folder)` scores a checkpoint (store answers into the
    owner-only folder); `keep`: "last" (the photo arm,
    one epoch) or "best" (the crop arm, by `pooled`, decision 17)."""
    name: str
    steps: int
    micro: int
    accum: int
    evals_at: list[int]
    batches: object
    evaluate: object
    keep: str
    config: dict
    probe: object = None
    close: object = None
    timings: dict = field(default_factory=dict)


def photo_task(args, recipe: dict, processor, pad_id: int, device: str) -> Task:
    root = args.set or set_dir()
    t0 = time.time()
    kinds = vlm.kinds(root, workers=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4)
    kinds_seconds = round(time.time() - t0, 1)
    order = vlm.epoch(kinds, np.random.default_rng(args.seed))
    per_step = recipe["micro"] * recipe["accum"]
    probe = None
    if args.smoke:
        probe_order, order = order[:SMOKE["probe"]], order[SMOKE["probe"]:]
        if device == "cuda":            # the GPU smoke: the fine-tune's peak memory first (S9), and none
            held = set(probe_order)     # of the probe's records among its steps (the store's repeat)
            order = largest_first([i for i in order if i not in held], kinds, per_step)
        order = order[:SMOKE["steps"] * per_step]
        probe = Examples(root, probe_order, processor)
    steps = SMOKE["steps"] if args.smoke else math.ceil(len(order) / per_step)
    evals = sorted({round(steps * k / EVALS) for k in range(1, EVALS + 1)}) if not args.smoke else [steps]
    manifest = runs.read_json(root / "manifest.json") or {}
    dataset = Examples(root, order, processor)
    batches = loader(dataset, recipe["micro"], args.workers if args.workers is not None else
                     (2 if device == "cpu" else WORKERS), pad_id)
    return Task(run_name("photos", args.smoke, args.seed, device), steps, recipe["micro"], recipe["accum"],
                evals, batches,
                lambda model, proc, step, out: validate(model, proc, SMOKE["val"] if args.smoke else None, out, step),
                "last", {"examples_listed": len(order), "set": str(root), "set_made": manifest.get("made"),
                         "set_count": manifest.get("count"), "prompt": vlm.PROMPT, "max_pixels": vlm.MAX_PIXELS},
                probe=probe, close=dataset.close, timings={"kinds_seconds": kinds_seconds})


def crop_task(args, recipe: dict, processor, pad_id: int, device: str) -> Task:
    root = args.crops or crop_root()
    pad, used = crop_pad()
    mix = data.Mix.for_arm(root, recipe["arm"], m3.VISIBLE_MIN)
    steps = CROP_SMOKE["steps"] if args.smoke else math.ceil(recipe["budget"] / recipe["micro"])
    evals = [steps] if args.smoke else sorted({round(steps * k / m3.VLM_EVALS) for k in range(1, m3.VLM_EVALS + 1)})
    limit = CROP_SMOKE["val"] if args.smoke else None
    suites = {}
    for name in m3.CHECKPOINT_SUITES:
        views, texts = data.suite(root, name, pad)
        suites[name] = (views[:limit], texts[:limit]) if limit else (views, texts)
    probe = take(Crops(root, mix, pad, args.seed + PROBE_SEED, processor, augment=False),
                 CROP_SMOKE["probe"]) if args.smoke else None
    stream = Crops(root, mix, pad, args.seed, processor)
    batches = crop_loader(stream, recipe["micro"], args.workers if args.workers is not None else
                          (2 if device == "cpu" else WORKERS), pad_id)
    hashes = {}
    for name in (*mix.names, *m3.CHECKPOINT_SUITES):
        hashes[name] = {"manifest": piles.sha256_file(root / name / "manifest.json")}
        if name in piles.VISIBILITY_FILTERED:
            hashes[name]["visibility"] = piles.sha256_file(root / name / data.VISIBILITY_RECORD)
    return Task(run_name("crops", args.smoke, args.seed, device), steps, recipe["micro"],
                recipe["accum"], evals, batches,
                lambda model, proc, step, out: read_suites(model, proc, suites, CROP_EVAL_BATCH),
                "best", {"crops": str(root), "pad": pad, "crop_recipe": used, "visible_min": m3.VISIBLE_MIN,
                         "mix": mix.describe(), "mix_names": mix.names, "piles": hashes,
                         "suites": {n: len(v[0]) for n, v in suites.items()}, "prompt": vlm.CROP_PROMPT,
                         "max_new_tokens": vlm.CROP_MAX_NEW_TOKENS, "eval_batch": CROP_EVAL_BATCH,
                         "parse_sha256": m3.check_parser()},
                probe=probe)


def train(args) -> None:
    os.umask(0o077)                     # the adapter and its answers have seen store photos
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(args.threads or os.cpu_count())
    dtype = torch.float32 if device == "cpu" or args.fp32 else torch.bfloat16
    crops = args.task == "crops"
    recipe = recipe_for(args.task, args.smoke, device)

    t0 = time.time()
    model, processor = load_model(device, dtype)
    pad_id = processor.tokenizer.pad_token_id
    load_seconds = round(time.time() - t0, 1)
    task = (crop_task if crops else photo_task)(args, recipe, processor, pad_id, device)
    record = runs.start_run(task.name, {"task": args.task, "recipe": recipe, "lora": vlm.LORA,
                                        "lora_targets": vlm.LORA_TARGETS, "steps": task.steps,
                                        "evals_at": task.evals_at, "keep": task.keep, "device": device,
                                        "dtype": str(dtype), "threads": torch.get_num_threads(), "smoke": args.smoke,
                                        **task.config,
                                        "code_sha256": runs.code_sha256(vlm, parse, data, sys.modules[__name__])},
                            seed=args.seed)
    out = checkpoint_dir() / "m3" / "vlm" / record.name
    out.mkdir(parents=True)
    progress = runs.Progress(record)    # the chain's watchdog reads it (S9)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = with_lora(model, args.seed)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    runs.update_run(record, load_seconds=load_seconds, trainable_parameters=n_train, **task.timings)
    print(f"{task.name}: {task.steps} steps of {task.micro} x {task.accum}, {n_train:,} trainable, "
          f"on {device} in {dtype}", flush=True)

    probe = {}
    if task.probe is not None:
        probe["before"] = probe_loss(model, task.probe, pad_id)
        print(f"probe loss before: {probe['before']:.4f}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    model.train()
    log, evaluated, batches = [], {}, iter(task.batches)
    seen = tokens = 0
    drawn: Counter = Counter()
    best = None
    t_train, wait = time.time(), 0.0
    progress(0, task.steps)
    for step in range(task.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, task.steps, recipe["lr"], recipe["warmup"])
        step_loss = 0.0
        for _ in range(task.accum):
            t_wait = time.time()
            batch = next(batches, None)
            wait += time.time() - t_wait
            if batch is None:
                break
            if "piles" in batch:
                drawn.update(batch.pop("piles").tolist())
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                runs.update_run(record, failed={"non_finite": True, "step": step})
                sys.exit(f"step {step}: the loss isn't finite")
            (loss / task.accum).backward()
            step_loss += loss.item() / task.accum
            seen += batch["input_ids"].shape[0]
            tokens += int(batch["attention_mask"].sum())
        norm = torch.nn.utils.clip_grad_norm_(params, recipe["clip"]).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        progress(step + 1, task.steps)
        log.append({"step": step + 1, "loss": round(step_loss, 5), "lr": opt.param_groups[0]["lr"],
                    "grad_norm": round(norm, 4)})
        if (step + 1) % (1 if args.smoke else 20) == 0:
            took = time.time() - t_train
            print(f"step {step + 1}/{task.steps}: loss {np.mean([r['loss'] for r in log[-20:]]):.4f}, "
                  f"{seen / took:.2f} examples/s, {tokens / took:.0f} tokens/s, loader wait {wait / took:.0%}",
                  flush=True)
        if step + 1 in task.evals_at:
            last = step + 1 == task.steps
            adapter = out / ("adapter" if last and task.keep == "last" else f"adapter-step{step + 1}")
            model.save_pretrained(adapter)
            t_val = time.time()
            evaluated[step + 1] = task.evaluate(model, processor, step + 1, out)
            evaluated[step + 1]["seconds"] = round(time.time() - t_val, 1)
            if task.keep == "best" and (best is None or evaluated[step + 1]["pooled"] > evaluated[best]["pooled"]):
                best = step + 1
            print(f"validated at step {step + 1}: {evaluated[step + 1]}", flush=True)
            runs.update_run(record, log=log, evals=evaluated, best_step=best)
    took = time.time() - t_train
    del batches
    if task.close is not None:
        task.close()                    # held by this process only when the loader has no workers
    if task.keep == "best":             # decision 17: the best checkpoint is the run's adapter
        shutil.copytree(out / f"adapter-step{best}", out / "adapter", copy_function=shutil.copyfile)
    if task.probe is not None:
        probe["after"] = probe_loss(model, task.probe, pad_id)
        print(f"probe loss after: {probe['after']:.4f}", flush=True)
    memory = {"cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)} if device == "cuda" else {}
    names = task.config.get("mix_names")
    runs.update_run(record, log=log, evals=evaluated, best_step=best, probe=probe, checkpoint=str(out),
                    adapter=str(out / "adapter"), examples_seen=seen, tokens_seen=tokens,
                    drawn={names[p]: n for p, n in sorted(drawn.items())} if names else None,
                    train_seconds=round(took, 1), examples_a_second=round(seen / took, 3),
                    tokens_a_second=round(tokens / took, 1), loader_wait=round(wait / took, 3), **memory,
                    ended=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(f"{task.name}: {seen} examples in {took:.0f} s -> {out / 'adapter'}\nrun record {record}")


# --- Merging, for the GGUF path -------------------------------------------------------------------

def merge(args) -> None:
    """The base model in float32 with the adapter folded in, saved in
    bf16 as safetensors with Qwen's processor and tokenizer files beside
    it: what convert_hf_to_gguf.py reads (scripts/vlm_gguf.sh)."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    os.umask(0o077)
    if args.out.exists():
        sys.exit(f"{args.out} exists")
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(base_dir(), dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(base_dir()).save_pretrained(args.out)
    for name in ("chat_template.json", "generation_config.json"):     # as the base ships them
        if (base_dir() / name).exists():        # copyfile: the umask sets the mode, not the source's 664
            shutil.copyfile(base_dir() / name, args.out / name)
    print(f"merged {args.adapter} into the base in {time.time() - t0:.0f} s -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--device", choices=("cuda", "cpu"))
    t.add_argument("--threads", type=int, help="torch's threads on a CPU")
    t.add_argument("--workers", type=int, help="loader workers (default 8 on a GPU, 2 on a CPU)")
    t.add_argument("--fp32", action="store_true", help="train in float32 on the GPU too")
    t.add_argument("--set", type=Path, help="the VLM set (default $GENERATED_DIR/m3/vlm-set)")
    t.add_argument("--task", choices=("photos", "crops"), default="photos", help="the arm (decision 23)")
    t.add_argument("--crops", type=Path, help="the crop piles (default $GENERATED_DIR/m3/crops)")
    m = sub.add_parser("merge")
    m.add_argument("--adapter", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
