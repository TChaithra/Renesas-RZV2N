# YOLOv8n Wrong-Way Model Card

## Intended use

Two-class visual detection of `Right-side` and `Wrong-side` for the `renasas_wrongway` RZ/V2N demonstration application.

## Provenance

- Base architecture/checkpoint: `wrong/yolov8n.pt`.
- Included deployment-compiler input: `renasas_wrongway/models/yolov8n.onnx`.
- Dataset class mapping: `0: right-side`, `1: wrong-side`.
- Ultralytics metadata in the trained export reports Ultralytics 8.4.33 and AGPL-3.0 licensing.

The included model preserves the trained graph and parameters and uses an opset-12 declaration for RZ/V2N toolchain compatibility.

## Interface

- Input: `images`, float32 `[1,3,320,320]`, RGB, CHW, values scaled to `[0,1]`.
- Preprocessing: aspect-ratio-preserving letterbox with value 114.
- Output: `output0`, float32 `[1,6,2100]`.
- Confidence threshold: 0.20.
- Class-aware NMS IoU threshold: 0.35.

## Limitations

Performance depends on the training data and scene. Validate thresholds and the compiled model using representative camera placement and environmental conditions before deployment.
