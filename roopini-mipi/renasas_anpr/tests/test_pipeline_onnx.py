#!/usr/bin/env python3
"""Run the supplied three models through the same nested-crop ANPR flow as the C++ app."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"


def letterbox(frame: np.ndarray, size: int):
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    pad_x = (size - resized_width) // 2
    pad_y = (size - resized_height) // 2
    image = np.full((size, size, 3), 114, dtype=np.uint8)
    image[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = cv2.resize(
        frame, (resized_width, resized_height)
    )
    tensor = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, (scale, pad_x, pad_y, width, height)


def decode(output: np.ndarray, info, threshold: float):
    scale, pad_x, pad_y, source_width, source_height = info
    result = []
    for row in output[0].T:
        class_id = int(np.argmax(row[4:]))
        confidence = float(row[4 + class_id])
        if confidence < threshold:
            continue
        cx, cy, width, height = map(float, row[:4])
        x1 = np.clip((cx - width / 2 - pad_x) / scale, 0, source_width - 1)
        y1 = np.clip((cy - height / 2 - pad_y) / scale, 0, source_height - 1)
        x2 = np.clip((cx + width / 2 - pad_x) / scale, 0, source_width - 1)
        y2 = np.clip((cy + height / 2 - pad_y) / scale, 0, source_height - 1)
        if x2 > x1 and y2 > y1:
            result.append((x1, y1, x2, y2, confidence, class_id))
    return sorted(result, key=lambda item: item[4], reverse=True)


def run(session: ort.InferenceSession, tensor: np.ndarray) -> np.ndarray:
    return session.run(None, {session.get_inputs()[0].name: tensor})[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("vehicle", type=Path)
    parser.add_argument("plate", type=Path)
    parser.add_argument("cct", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"cannot read {args.video}")

    vehicle_session = ort.InferenceSession(str(args.vehicle), providers=["CPUExecutionProvider"])
    plate_session = ort.InferenceSession(str(args.plate), providers=["CPUExecutionProvider"])
    cct_session = ort.InferenceSession(str(args.cct), providers=["CPUExecutionProvider"])

    vehicle_tensor, vehicle_info = letterbox(frame, 640)
    vehicle_output = run(vehicle_session, vehicle_tensor)
    vehicles = [item for item in decode(vehicle_output, vehicle_info, 0.40) if item[5] <= 6]
    vehicles.sort(key=lambda item: -(item[2] - item[0]) * (item[3] - item[1]))
    if not vehicles:
        raise RuntimeError("vehicle model produced no supported vehicles")

    recognized = None
    for vehicle in vehicles[:8]:
        x1, y1, x2, y2 = map(int, vehicle[:4])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        plate_tensor, plate_info = letterbox(crop, 224)
        plates = decode(run(plate_session, plate_tensor), plate_info, 0.25)
        if not plates:
            continue
        plate = plates[0]
        px1, py1, px2, py2 = map(int, plate[:4])
        plate_crop = crop[py1:py2, px1:px2]
        if plate_crop.size == 0:
            continue
        resized = cv2.resize(plate_crop, (128, 64))[:, :, ::-1]
        cct_input = resized.transpose(2, 0, 1)[None].astype(np.float32)
        probabilities = run(cct_session, cct_input)
        if probabilities.shape != (1, 15, 37):
            raise RuntimeError(f"unexpected CCT output {probabilities.shape}")
        if not np.allclose(probabilities.sum(axis=2), 1.0, atol=1e-3):
            raise RuntimeError("CCT output rows are not probabilities")
        indices = probabilities[0].argmax(axis=1)
        text = "".join(ALPHABET[index] for index in indices if index != 36)
        recognized = (vehicle, plate, text, float(probabilities[0].max(axis=1).mean()))
        break

    if recognized is None:
        raise RuntimeError("no plate was found inside the tested vehicle crops")
    vehicle, plate, text, confidence = recognized
    print(
        "PASS cascade: vehicle_class=%d vehicle_conf=%.3f plate_conf=%.3f "
        "ocr=%s ocr_slot_conf=%.3f" % (vehicle[5], vehicle[4], plate[4], text, confidence)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
