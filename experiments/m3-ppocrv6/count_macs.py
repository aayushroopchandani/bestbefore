"""Multiply-adds a read for each CTC reader's ONNX file at one size (M3 S10):
why the CRNN is the faster reader on the cluster's 24 threads and the
slower on the laptop's 4 (README, "What it means").

    python experiments/m3-ppocrv6/count_macs.py [--width 320]

Fixes the input to 1 x 3 x 48 x width, lets ONNX's shape inference size
every tensor, and sums the multiply-adds of each Conv (output size x the
kernel's in-channels x height x width), MatMul and LSTM it can size; the
nodes it can't are counted and printed, never guessed. Reads the laptop's
copies of the files laptop_ms.py times. Light: no inference is run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

from bestbefore.config import checkpoint_dir

FILES = {"crnn-all-s0": Path("m3") / "20261202-161225-m3-crnn-all-s0" / "reader.onnx",
         "ppocrv6-ft-s0": Path("m3") / "20261202-164612-m3-ppocrv6-ft-s0" / "reader.onnx",
         "ppocrv6-off": Path("pretrained") / "PP-OCRv6_small_rec_onnx" / "inference.onnx"}


def macs(path: Path, width: int) -> tuple[dict[str, int], int]:
    model = onnx.load(path)
    for dim, value in zip(model.graph.input[0].type.tensor_type.shape.dim, (1, 3, 48, width)):
        dim.ClearField("dim_param")
        dim.dim_value = value
    model = shape_inference.infer_shapes(model, data_prop=True)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*model.graph.value_info, *model.graph.output, *model.graph.input]}
    weights = {t.name: list(t.dims) for t in model.graph.initializer}
    total, unsized = {"Conv": 0, "MatMul": 0, "LSTM": 0}, 0
    for node in model.graph.node:
        if node.op_type not in total:
            continue
        out = shapes.get(node.output[0])
        if node.op_type == "Conv":
            w = weights.get(node.input[1])
            ok = w and out and 0 not in out
            total["Conv"] += int(np.prod(out[1:])) * int(np.prod(w[1:])) if ok else 0
        elif node.op_type == "MatMul":
            a = shapes.get(node.input[0]) or weights.get(node.input[0])
            ok = a and out and 0 not in out and 0 not in a
            total["MatMul"] += int(np.prod(out)) * a[-1] if ok else 0
        else:
            x, w, r = shapes.get(node.input[0]), weights.get(node.input[1]), weights.get(node.input[2])
            ok = x and w and r and 0 not in x
            total["LSTM"] += x[0] * (int(np.prod(w)) + int(np.prod(r))) if ok else 0
        unsized += not ok
    return total, unsized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--width", type=int, default=320, help="input width, px (48 high)")
    args = parser.parse_args()
    for name, rel in FILES.items():
        total, unsized = macs(checkpoint_dir() / rel, args.width)
        sized = ", ".join(f"{op} {v / 1e6:,.0f}M" for op, v in total.items() if v)
        print(f"{name}: {sized} multiply-adds a read at 48 x {args.width}; {unsized} nodes it couldn't size")


if __name__ == "__main__":
    main()
