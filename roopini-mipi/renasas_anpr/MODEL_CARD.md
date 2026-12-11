# ANPR model inventory

| File | SHA-256 | Contract |
|---|---|---|
| `yolo26n_vehicle_detection_640.onnx` | `b10ad45f989e8d4873c2000f5914216106653452120141f67c4371849444668f` | opset 19, `[1,3,640,640] -> [1,13,8400]` |
| `yolo26n_plate_detection_224.onnx` | `b02469360fd3c00fa7bd9f14f26a429151c1bed6cf81ea235db278db05b715a4` | opset 19, `[1,3,224,224] -> [1,5,1029]` |
| `cct.onnx` | `94a4cd7805a504be9d0efe6e113c4a757479f83db220ef9e52e40a1489f3d7a0` | opset 15, batch 1, `[1,3,64,128] -> [1,15,37]` |

The detector ONNX metadata identifies the Ultralytics YOLO26 architecture and carries the trained class mappings. `tools/export_onnx.py` can reproduce a static, no-NMS export when a checkpoint is supplied separately.

CCT preprocessing follows the reference manifest and `recognizer.py`: resize to 128×64, BGR-to-RGB, NCHW float32, scale 1 and bias 0. The 15 output rows are already probabilities across `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_`; `_` is removed as padding, and mean retained-character probability is reported as OCR confidence.
