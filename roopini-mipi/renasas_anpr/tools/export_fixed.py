#!/usr/bin/env python3
"""Convenience wrapper for optional YOLO26 checkpoints placed in models/."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPORTER = Path(__file__).with_name("export_onnx.py")


def run(kind: str, stem: str) -> None:
    subprocess.run([
        sys.executable, str(EXPORTER), "--kind", kind,
        "--weights", str(ROOT / "models" / f"{stem}.pt"),
        "--output", str(ROOT / "models" / f"{stem}.onnx"),
    ], check=True)


if __name__ == "__main__":
    run("vehicle", "yolo26n_vehicle_detection_640")
    run("plate", "yolo26n_plate_detection_224")
