#!/usr/bin/env python3
"""Create a batch-1 CCT ONNX for TVM compilation without changing model computation."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def set_batch_one(value_info) -> None:
    dimension = value_info.type.tensor_type.shape.dim[0]
    dimension.ClearField("dim_param")
    dimension.dim_value = 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"model not found: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("output must differ from input; the original model is preserved")

    model = onnx.load(str(args.input))
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError("CCT must have exactly one input and one output")
    set_batch_one(model.graph.input[0])
    set_batch_one(model.graph.output[0])
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    sample = np.random.default_rng(7).uniform(0, 255, (1, 3, 64, 128)).astype(np.float32)
    original = ort.InferenceSession(str(args.input), providers=["CPUExecutionProvider"])
    static = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    left = original.run(None, {original.get_inputs()[0].name: sample})[0]
    right = static.run(None, {static.get_inputs()[0].name: sample})[0]
    maximum_error = float(np.max(np.abs(left - right)))
    if not np.allclose(left, right, rtol=1e-5, atol=2e-6):
        raise RuntimeError(f"static conversion changed inference results (max error {maximum_error})")
    print(f"PASS: wrote {args.output}; numerically equivalent, "
          f"max_error={maximum_error:.3g}, shape={right.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
