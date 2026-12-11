#!/usr/bin/env python3
"""Export a YOLO26 checkpoint to the static ONNX contract used by RZ/V2N."""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


VEHICLE_NAMES = [
    "bus", "car", "minivan", "motorcycle", "rickshaw",
    "truck", "bicycle", "person", "others",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=("vehicle", "plate"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=19)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights}")

    model = YOLO(str(args.weights))
    names = [str(name).lower() for _, name in sorted(model.names.items())]
    expected_names = VEHICLE_NAMES if args.kind == "vehicle" else ["plate"]
    if names != expected_names:
        raise RuntimeError(f"{args.kind} checkpoint classes {names}; expected {expected_names}")
    image_size = 640 if args.kind == "vehicle" else 224

    exported = Path(model.export(
        format="onnx",
        imgsz=image_size,
        batch=1,
        opset=args.opset,
        dynamic=False,
        simplify=True,
        nms=False,
    ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.output.resolve():
        shutil.copy2(exported, args.output)
    print(f"Exported {args.kind}: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
