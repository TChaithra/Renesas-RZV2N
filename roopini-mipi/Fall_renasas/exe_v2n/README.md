# RZ/V2N deployment staging

Place the cross-compiled `fall_detection` binary in this directory and compile `../models/yolov8nfall.onnx` into `yolov8nfall_onnx/deploy.json`, `deploy.params`, and `deploy.so` using the RZ/V2N AI SDK. Copy this directory's contents to the board and run the application from that deployment directory.

See the parent [README.md](../README.md) for exact build, deployment, live-camera, RTSP, and recorded-video commands.
