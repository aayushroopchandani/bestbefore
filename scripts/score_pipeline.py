"""M3: photos end to end, the detector, a reader, the parser and the rules
(docs/m3-date-reader.md, "End to end (photos)"; reader/pipeline.py; S8
writes it, S12 runs it).

    python scripts/score_pipeline.py --set store-val --reader ppocrv6
    python scripts/score_pipeline.py --set real-val --reader onnx:PATH:crnn --min-score 0.6
    python scripts/score_pipeline.py --set store-val --reader vlm:MODEL.gguf,MMPROJ.gguf --servers 2
    python scripts/score_pipeline.py --set store-val --reader run:ppocrv6-ft-s0 --reader run:crnn-all-s0 --r4
    python scripts/score_pipeline.py --set real-val --reader vlm:crop-ft=MODEL.gguf,MMPROJ.gguf --servers 4 --r4
    options: --detector m2-gen-rot-1280-s0 | m2b-n1280-ft-s0   --thresholds 0.05,0.1,...
             --no-strip   --limit N (a smoke)   --threads N

The detector runs once per photo at its lowest confidence (decision 2),
on the photo upright at most 1,600 px on its long side (decision 3); every
date box at or above the lowest threshold asked for is cut at R1's padding
and read once at decision 14's two turns; each threshold then only filters
(R6's sweep costs nothing), the strip read only where a threshold's rules
ask for it, once. Per photo and threshold: the expiry or none, its score
and where it was lost (pipeline.trace); per threshold, the counts
(pipeline.summarise).

Sets: real-val (ExpDate's 165 validation photos; the truth by the keyword
rule, vlm.expdate_roles, as the VLM's photo arm is scored; no month, so the
window is off) and store-val, store-train (the store export's photos; the
truth from the frozen labels, vlm.store_answer; each photo's EXIF month).
Never store set v2 nor ExpDate test: S13 scores them once, with its guard.

Readers: ppocrv6 (PP-OCRv6 small off the shelf, baseline C's reader),
run:NAME (a CTC run m3-NAME, its ONNX file and layout from its record, as
scripts/score_reader.py scores it: m3.CTC_CONFIGS), onnx:PATH:crnn or
onnx:PATH:ppocrv6 (an exported CTC reader with its layout),
vlm:[NAME=]MODEL,MMPROJ (the VLM's crop arm through llama-server, decision
23; scripts/score_vlm.py's servers; NAME untrained or crop-ft, as R4 names
the arm: m3.VLM_CROP). --reader may be given again: the detector then runs
once per photo for every reader, each reading the same boxes, and each
reader gets its own run record, m3-pipeline-<detector>-<reader>-<set>
(m3.pipeline_name). --r4 reads each reader at its own R4 threshold
(m3.r4(), from the crop suites' records: S12), --min-score at one given.

Each photo's answer at each threshold is kept before and after the strip
(R5's two sides) from one pass: the strip only acts on the rules' answer.

Store photos' per-photo rows (reads, answers, traces) stay owner-only under
$CHECKPOINT_DIR/m3/pipeline/<run>/; results/runs/ gets counts only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bestbefore import m2, m2b, m3, runs, store
from bestbefore.config import checkpoint_dir
from bestbefore.reader import crops, parse, pipeline, roles

SETS = ("real-val", "store-val", "store-train")
STAND_IN = "m2-gen-rot-1280-s0"     # decision 21: M2's detector until M2b's is chosen
IMGSZ = 1280
# The thresholds a run sweeps (R6 chooses among them, S12); the lowest is
# the floor every date box is read down to. M2b's detector also sweeps the
# threshold M2b chose for it on store photos (its R3, F2), unrounded: R6
# may choose it like any other (S12; S8 left S12 free to pass others).
THRESHOLDS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def default_thresholds(detector: str) -> tuple[float, ...]:
    """THRESHOLDS, and for M2b's chosen detector M2b's own threshold for it."""
    chosen = (runs.read_json(m2b.decisions_path()) or {}).get("R3") or {}
    if detector == f"m2b-{chosen.get('run')}" and chosen.get("threshold") is not None:
        return tuple(sorted({*THRESHOLDS, float(chosen["threshold"])}))
    return THRESHOLDS
MAX_SIDE = 1600                     # decision 3


@dataclass(frozen=True)
class SetPhoto:
    """A photo to score: its key (a store photo by number only), its file,
    its month (None: the window off), its truth (boxes in 0..1 of the photo
    upright) and its tags."""
    key: str
    image: Path
    month: str | None
    truth: pipeline.Truth
    tags: dict = field(default_factory=dict)


def store_photos(part: str) -> list[SetPhoto]:
    """The store export's photos of one part: the expiry from the frozen
    labels (vlm.store_answer: printed, derived or none), the printed
    expiry's boxes, the photo's EXIF month."""
    from bestbefore.reader import piles, vlm
    if why := piles.store_missing():
        raise SystemExit(f"the store export can't be read: {why}")
    out = []
    for p in piles.store_layouts(part):
        answer, how = vlm.store_answer(p.entry)
        w, h = p.size
        boxes = tuple((b.xyxy[0] / w, b.xyxy[1] / h, b.xyxy[2] / w, b.xyxy[3] / h)
                      for b in p.boxes if b.label == "expiry") if how == "printed" else ()
        out.append(SetPhoto(f"store-{part}/{p.name}", p.image, p.entry["month"],
                            pipeline.Truth(answer.expiry, how, boxes, p.meta["tag"]),
                            {"design": p.meta["design"], "part": part}))
    return out


def real_val_photos() -> tuple[list[SetPhoto], Counter]:
    """ExpDate's validation photos with the keyword rule's expiry (printed,
    or none where the rule finds an mfg date only or no date), the boxes of
    the dates holding it; photos the rule drops are counted, not scored."""
    from bestbefore import expdate
    from bestbefore.reader import piles, vlm
    ann = expdate.read_annotations("real-train")
    folder = expdate.split_dir("real-train") / "images"
    out, dropped = [], Counter()
    for photo in sorted(piles.val_ids()):
        entry = ann[photo]
        rule = vlm.expdate_roles(entry)
        if rule.answer is None:
            dropped[rule.why] += 1
            continue
        expiry = rule.answer.expiry
        w, h = entry["width"], entry["height"]
        boxes = tuple((b[0] / w, b[1] / h, b[2] / w, b[3] / h) for b, value, _ in rule.dates
                      if expiry is not None and value == expiry)
        out.append(SetPhoto(f"real-val/{photo}", folder / photo, None,
                            pipeline.Truth(expiry, "printed" if expiry else "none", boxes, None), {"rule": rule.why}))
    return out, dropped


def set_photos(name: str) -> tuple[list[SetPhoto], Counter]:
    if name == "real-val":
        return real_val_photos()
    if name in ("store-val", "store-train"):
        return store_photos(name.removeprefix("store-")), Counter()
    raise SystemExit(f"--set is one of {', '.join(SETS)}: store set v2 and ExpDate test are S13's, once")


def detector_weights(name: str) -> tuple[Path, str]:
    """A detector run's last.pt, checked against its recorded SHA-256:
    m2-<run> (M2's, decision 21's stand-in) or m2b-<run>."""
    if name.startswith("m2b-"):
        path, _ = m2b.last_pt(name.removeprefix("m2b-"))
        return path, m2b.LAST_PT_SHA256[name.removeprefix("m2b-")]
    if name.startswith("m2-"):
        run = name.removeprefix("m2-")
        if run not in m2.LAST_PT_SHA256:
            raise SystemExit(f"no SHA-256 recorded for {name}'s last.pt (m2.LAST_PT_SHA256)")
        found = sorted((checkpoint_dir() / "m2").glob(f"*-m2-{run}/weights/last.pt"))
        if not found:
            raise SystemExit(f"{name}'s last.pt isn't under {checkpoint_dir() / 'm2'}")
        if (digest := store.sha256(found[-1])) != m2.LAST_PT_SHA256[run]:
            raise SystemExit(f"{found[-1]} isn't {name}'s last.pt ({digest[:8]}…)")
        return found[-1], digest
    raise SystemExit(f"--detector is m2-<run> or m2b-<run>, not {name}")


def make_reader(spec: str, threads: int, servers: int, stack: list):
    """The Reader a --reader names, what to record of it, and its name as
    R4 and the run's name know it (m3.CTC_CONFIGS, m3.VLM_CROP; "onnx" for
    a bare file)."""
    from bestbefore.reader import onnx_run, ppocr, train
    if spec == "ppocrv6":
        return (pipeline.ctc_reader(ppocr.onnx_reader(threads), ppocr.spec()), {"reader": "ppocrv6-off-the-shelf"},
                "ppocrv6-off")
    if spec.startswith("run:"):
        name = spec.removeprefix("run:")
        run_dir = m3.finished_run(name)
        if run_dir is None:
            raise SystemExit(f"no finished run m3-{name}")
        record = runs.read_json(run_dir / "run.json")
        onnx = Path(record["export"]["onnx"])
        return (pipeline.ctc_reader(onnx_run.OnnxReader(onnx, threads), train.reader_spec(record["config"]["reader"])),
                {"reader": f"run-{record['config']['reader']}", "run": run_dir.name, "onnx": str(onnx),
                 "onnx_sha256": store.sha256(onnx)}, name)
    if spec.startswith("onnx:"):
        path, layout = spec.removeprefix("onnx:").rsplit(":", 1)
        if layout not in ("crnn", "ppocrv6"):
            raise SystemExit("--reader onnx:PATH:crnn or onnx:PATH:ppocrv6")
        layout_spec = onnx_run.M3_SPEC if layout == "crnn" else ppocr.spec()
        return (pipeline.ctc_reader(onnx_run.OnnxReader(Path(path), threads), layout_spec),
                {"reader": f"onnx-{layout}", "onnx": path, "onnx_sha256": store.sha256(path)}, "onnx")
    if spec.startswith("vlm:"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import score_vlm
        from bestbefore.reader import vlm
        named = spec.removeprefix("vlm:")
        model, _, paths = named.rpartition("=")
        config = next((c for c, m in m3.VLM_CROP.items() if m == model), None) if model else "vlm-crop"
        if config is None:
            raise SystemExit(f"vlm:NAME=...: NAME is one of {', '.join(m3.VLM_CROP.values())}, not {model}")
        files = tuple(Path(f) for f in paths.split(","))
        group = score_vlm.Servers(files, servers, max(1, threads // servers), run_logs(), tag="pipeline")
        stack.append(group.__enter__())

        def read(views):
            return group.map(lambda server, v: server.transcribe(score_vlm.png(vlm.crop_image(v))), list(views))
        return read, {"reader": "vlm-crop", "model": model or None, "gguf": [str(f) for f in files],
                      "gguf_sha256": [store.sha256(f) for f in files], "servers": servers}, config
    raise SystemExit("--reader is ppocrv6, run:NAME, onnx:PATH:crnn|ppocrv6 or vlm:[NAME=]MODEL,MMPROJ")


def run_logs() -> Path:
    folder = checkpoint_dir() / "m3" / "pipeline" / "logs"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    return folder


def load(photo: SetPhoto):
    """The photo as M3 reads it: upright, at most MAX_SIDE on its long side."""
    from bestbefore.images import load_upright
    from bestbefore.store_train import shrink
    return shrink(load_upright(photo.image), MAX_SIDE)


def score_photo(photo: SetPhoto, image, predictions, reader, pad: float, thresholds, min_score, strip: bool) -> dict:
    """One photo through the pipeline at every threshold: its reads once,
    then per threshold its answer and trace."""
    size = image.size
    found = pipeline.found_boxes(predictions, size)
    t0 = time.perf_counter()
    reads = pipeline.read_boxes(image, found, reader, pad, min(thresholds))
    read_strip = pipeline.strip_reader(image, reader) if strip else None
    truth = pipeline.Truth(photo.truth.expiry, photo.truth.how,
                           tuple(crops.to_pixels(b, size) for b in photo.truth.boxes), photo.truth.tag)
    answers = {}
    for t in thresholds:
        result = pipeline.expiry_of(reads, found, size, photo.month, t, min_score, read_strip)
        # the rules' answer before the strip acted: R5's other side, from the same pass
        bare = dataclasses.replace(result, expiry=result.choice.expiry, why=result.choice.why, strip_texts=())
        answers[str(t)] = {"expiry": str(result.expiry) if result.expiry else None, "why": result.why,
                           "strip_texts": list(result.strip_texts), "roles": list(result.roles),
                           **pipeline.trace(result, truth),
                           "no_strip": {"expiry": str(bare.expiry) if bare.expiry else None, "why": bare.why,
                                        **pipeline.trace(bare, truth)}}
    return {"key": photo.key, "tag": photo.truth.tag, "how": photo.truth.how, "month": photo.month,
            "truth": str(photo.truth.expiry) if photo.truth.expiry else None, "tags": photo.tags,
            "size": list(size), "boxes": [{"label": f.label, "conf": round(f.conf, 5),
                                           "xyxy": [round(v, 2) for v in f.xyxy]} for f in found],
            "reads": [{"conf": round(r.box.conf, 5), "xyxy": [round(v, 2) for v in r.box.xyxy], "text": r.text,
                       "score": r.score, "k": r.turn, "other": r.other} for r in reads],
            "strips_read": len(read_strip.cache) if read_strip else 0,
            "read_seconds": round(time.perf_counter() - t0, 3), "answers": answers}


def summaries(rows: list[dict], thresholds, strip: bool = True) -> dict:
    """Per threshold, pipeline.summarise over the photos' rows: the answers
    after the strip ("strip", when it was read) and before it ("no_strip")."""
    def at(t, variant: str) -> dict:
        def answer(r: dict) -> dict:
            a = r["answers"][str(t)]
            return a if variant == "strip" else a["no_strip"]
        return pipeline.summarise([{"how": r["how"], "tag": r["tag"], **answer(r)} for r in rows])
    return {v: {str(t): at(t, v) for t in thresholds} for v in m3.STRIP_VARIANTS if strip or v == "no_strip"}


def min_scores(configs: list[str], r4: bool, given: float | None) -> list[float | None]:
    """Each reader's confidence threshold: its R4 (m3.r4()), one given, or none."""
    if r4 and given is not None:
        raise SystemExit("--r4 or --min-score, not both")
    if given is not None and len(configs) > 1:
        raise SystemExit("--min-score is one reader's: with several, --r4")
    if not r4:
        return [given] * len(configs)
    found = m3.r4()
    missing = [c for c in configs if c not in found]
    if missing:
        raise SystemExit(f"no R4 for {', '.join(missing)}: its crop suites aren't scored here")
    return [found[c]["threshold"] for c in configs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=SETS)
    ap.add_argument("--reader", required=True, action="append", help="repeatable: each reads the same boxes")
    ap.add_argument("--detector", default=STAND_IN)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--thresholds", default=None, help="comma-separated (default: default_thresholds)")
    ap.add_argument("--min-score", type=float, default=None, help="R4's confidence threshold for this reader")
    ap.add_argument("--r4", action="store_true", help="each reader at its own R4 threshold (m3.r4())")
    ap.add_argument("--no-strip", action="store_true", help="R5 off: no shelf-life strip")
    ap.add_argument("--limit", type=int, default=None, help="the first N photos only (a smoke)")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                    else os.cpu_count())
    ap.add_argument("--servers", type=int, default=1, help="llama-servers side by side (vlm only)")
    args = ap.parse_args()
    os.umask(0o077)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")     # CLAUDE.md: torch's OpenMP must not spin beside ONNX Runtime
    m3.check_parser()
    thresholds = (tuple(sorted(float(t) for t in args.thresholds.split(","))) if args.thresholds
                  else default_thresholds(args.detector))
    decisions = runs.read_json(m3.DECISIONS_PATH)
    if decisions is None:
        raise SystemExit(f"no {m3.DECISIONS_PATH}: R1's padding is needed")
    pad = m3.crop_recipe_used(decisions)["pad"]
    photos, dropped = set_photos(args.set)
    photos = photos[:args.limit] if args.limit else photos
    weights, weights_sha = detector_weights(args.detector)

    from ultralytics import YOLO
    from bestbefore import detector
    model = YOLO(str(weights))
    stack: list = []
    try:
        readers = [make_reader(spec, args.threads, args.servers, stack) for spec in args.reader]
        configs = [config for _, _, config in readers]
        if len(set(configs)) < len(configs):
            raise SystemExit(f"a reader given twice: {', '.join(configs)}")
        scores = min_scores(configs, args.r4, args.min_score)
        common = {
            "set": args.set, "photos": len(photos), "limit": args.limit, "dropped_by_rule": dict(dropped),
            "detector": args.detector, "detector_sha256": weights_sha, "imgsz": args.imgsz,
            "predict_conf": detector.PREDICT_CONF, "thresholds": thresholds, "floor": min(thresholds),
            "strip": not args.no_strip, "pad": pad, "max_side": MAX_SIDE, "threads": args.threads,
            "parse_sha256": m3.PARSE_SHA256, "readers_together": configs,
            "rules": {"line_overlap": roles.LINE_OVERLAP, "line_gap": roles.LINE_GAP,
                      "above_overlap": roles.ABOVE_OVERLAP, "above_gap": roles.ABOVE_GAP, "glue": roles.GLUE,
                      "months_before": roles.MONTHS_BEFORE, "months_after": roles.MONTHS_AFTER,
                      "strip_length": roles.STRIP_LENGTH, "strip_height": roles.STRIP_HEIGHT},
            "code_sha256": runs.code_sha256(pipeline, roles, parse, sys.modules[__name__])}
        records = [runs.start_run("m3-" + m3.pipeline_name(args.detector, config, args.set),
                                  {**common, **info, "reader_config": config, "min_score": score, "r4": args.r4})
                   for (_, info, config), score in zip(readers, scores)]
        private = [checkpoint_dir() / "m3" / "pipeline" / record.name for record in records]
        for folder in private:
            folder.mkdir(parents=True, mode=0o700)
        rows: list[list[dict]] = [[] for _ in readers]
        detect_seconds = 0.0
        for i, photo in enumerate(photos, 1):
            image = load(photo)
            t0 = time.perf_counter()
            [predictions] = detector.predict(model, [image], args.imgsz)
            detect_seconds += time.perf_counter() - t0
            for k, ((reader, _, _), score) in enumerate(zip(readers, scores)):
                rows[k].append(score_photo(photo, image, predictions, reader, pad, thresholds, score,
                                           not args.no_strip))
            if i % 20 == 0 or i == len(photos):
                print(f"{i}/{len(photos)} photos", flush=True)
        for record, folder, reader_rows, config in zip(records, private, rows, configs):
            (folder / "rows.json").write_text(json.dumps(reader_rows, indent=1))
            os.chmod(folder / "rows.json", 0o600)
            results = summaries(reader_rows, thresholds, not args.no_strip)
            n = max(1, len(reader_rows))
            runs.update_run(record, results=results, rows=str(folder),
                            seconds={"detect_per_photo": round(detect_seconds / n, 3),
                                     "read_per_photo": round(sum(r["read_seconds"] for r in reader_rows) / n, 3)},
                            reads=sum(len(r["reads"]) for r in reader_rows),
                            strips_read=sum(r["strips_read"] for r in reader_rows))
            final = results["strip" if not args.no_strip else "no_strip"]
            for t in thresholds:
                s = final[str(t)]
                print(f"{config} threshold {t}: printed {s['printed']['all']}, derived {s['derived']}, "
                      f"no expiry {s['no_expiry']}, lost {s['lost']}")
            print(f"run record {record}; per-photo rows (owner-only) {folder}", flush=True)
    finally:
        for group in stack:
            group.__exit__(None, None, None)

if __name__ == "__main__":
    main()
