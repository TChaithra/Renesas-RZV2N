# YOLOv8n Fire/Smoke Model Card

## Intended use

Two-class visual detection of `fire` and `smoke` for the `renasas_fire` RZ/V2N demonstration application. It is an assistive visual detector, not a certified fire-alarm or life-safety system.

## Provenance

- Base architecture/checkpoint: `Fire/yolov8n.pt`.
- Training configuration: `Fire/train.py` and `Fire/runs/detect/finetuning/args.yaml`.
- Trained weights: `Fire/runs/detect/finetuning/weights/best.pt`.
- Source export: `Fire/runs/detect/finetuning/weights/best.onnx`.
- Included deployment-compiler input: `renasas_fire/models/yolov8n.onnx`.
- Dataset class mapping: `0: fire`, `1: smoke`, from `Fire/data.yaml`.
- Ultralytics metadata in the trained export reports Ultralytics 8.4.33 and AGPL-3.0 licensing.

The included model preserves the trained graph and parameters and uses an opset-17 declaration for RZ/V2N toolchain compatibility. The source export only uses operator forms valid under opset 17; ONNX full schema validation passes after normalization.

## Interface

- Input: `images`, float32 `[1,3,320,320]`, RGB, CHW, values scaled to `[0,1]`.
- Preprocessing: aspect-ratio-preserving letterbox with value 114.
- Output: `output0`, float32 `[1,6,2100]`.
- Confidence threshold: 0.20.
- Class-aware NMS IoU threshold: 0.35.

## Verification performed

- ONNX full checker: passed.
- OpenCV DNN load and forward: passed.
- Output shape: `[1,6,2100]`.
- Opset-20 source vs opset-17 normalized graph: maximum absolute output difference `0.0` on frames 0, 30, and 90 of `Fire/fire.mp4`.
- SHA-256: `6ce4106a42fa7b0193388d0ddab9425497867392d3f9466ab686f24fa9146778`.

## Limitations

Performance depends on the training data and scene. Bright lights, sun glare, fog, steam, dust, and reflections may cause false positives; small, occluded, dark, or unusual fires/smoke may be missed. Validate thresholds and the compiled INT8 model using representative camera placement and environmental conditions before deployment.
