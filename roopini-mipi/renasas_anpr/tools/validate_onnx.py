#!/usr/bin/env python3
"""Check the exact three ONNX tensor contracts and execute one CPU inference."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


CONTRACTS = {
    "vehicle": ((1, 3, 640, 640), (1, 13, 8400)),
    "plate": ((1, 3, 224, 224), (1, 5, 1029)),
    "cct": ((1, 3, 64, 128), (1, 15, 37)),
}


def concrete_shape(value_info) -> tuple:
    result = []
    for dim in value_info.type.tensor_type.shape.dim:
        result.append(dim.dim_value if dim.HasField("dim_value") else None)
    return tuple(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=CONTRACTS)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    model = onnx.load(str(args.model))
    onnx.checker.check_model(model, full_check=True)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError("model must expose exactly one input and one output")

    expected_input, expected_output = CONTRACTS[args.kind]
    input_shape = concrete_shape(model.graph.input[0])
    output_shape = concrete_shape(model.graph.output[0])
    if args.kind == "cct" and input_shape[0] is None:
        input_shape = (1,) + input_shape[1:]
    if args.kind == "cct" and output_shape[0] is None:
        output_shape = (1,) + output_shape[1:]
    if input_shape != expected_input or output_shape != expected_output:
        raise RuntimeError(
            f"unexpected {input_shape} -> {output_shape}; expected "
            f"{expected_input} -> {expected_output}"
        )

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    if args.kind == "cct":
        sample = np.zeros(expected_input, dtype=np.float32)
    else:
        sample = np.full(expected_input, 114.0 / 255.0, dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: sample})[0]
    if output.shape != expected_output or not np.isfinite(output).all():
        raise RuntimeError(f"runtime produced invalid output {output.shape}")
    if args.kind == "cct" and not np.allclose(output.sum(axis=2), 1.0, atol=1e-3):
        raise RuntimeError("CCT output is expected to contain per-slot softmax probabilities")
    print(f"PASS {args.kind}: {expected_input} -> {output.shape}, opset={model.opset_import[0].version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
