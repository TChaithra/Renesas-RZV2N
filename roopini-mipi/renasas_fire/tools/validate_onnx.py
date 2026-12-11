#!/usr/bin/env python3
"""Validate the supplied fire/smoke ONNX graph with OpenCV DNN."""

import argparse
from pathlib import Path

import cv2
import numpy as np


EXPECTED_SHAPE = (1, 6, 2100)


def letterbox(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(320 / width, 320 / height)
    resized_width, resized_height = int(width * scale), int(height * scale)
    pad_x, pad_y = (320 - resized_width) // 2, (320 - resized_height) // 2
    output = np.full((320, 320, 3), 114, dtype=np.uint8)
    output[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = cv2.resize(
        frame, (resized_width, resized_height)
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--video", type=Path, help="Optional video whose first frame is used")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    if args.video:
        capture = cv2.VideoCapture(str(args.video))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"could not read a frame from {args.video}")
        image = letterbox(frame)
    else:
        image = np.full((320, 320, 3), 114, dtype=np.uint8)

    network = cv2.dnn.readNetFromONNX(str(args.model))
    blob = cv2.dnn.blobFromImage(image, 1.0 / 255.0, (320, 320), swapRB=True, crop=False)
    network.setInput(blob)
    output = network.forward()
    if output.shape != EXPECTED_SHAPE:
        raise RuntimeError(f"unexpected output shape {output.shape}; expected {EXPECTED_SHAPE}")
    if not np.isfinite(output).all():
        raise RuntimeError("model output contains NaN or infinity")

    scores = output[0, 4:, :].max(axis=0)
    print(f"PASS: input=(1,3,320,320), output={output.shape}, max_score={float(scores.max()):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
