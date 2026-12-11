#!/usr/bin/env python3
"""Re-export trained YOLOv8n fall detection weights as static ONNX."""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path, help="Trained fall detection best.pt")
    parser.add_argument("--output", type=Path, default=Path("models/yolov8nfall.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights}")

    model = YOLO(str(args.weights))
    names = [str(name).lower() for _, name in sorted(model.names.items())]
    if "fall-detected" not in names and "fall" not in names:
        print(f"Warning: expected trained fall-detected weights, found classes {names}. Continuing anyway.")

    exported = Path(
        model.export(
            format="onnx",
            imgsz=320,
            opset=args.opset,
            dynamic=False,
            simplify=True,
            nms=False,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.output.resolve():
        shutil.copy2(exported, args.output)
    print(f"Exported {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
