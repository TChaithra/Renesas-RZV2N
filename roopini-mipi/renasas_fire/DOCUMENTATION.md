# Fire and Smoke Detection on Renesas RZ/V2N

## 1. Overview
This application implements a single-model real-time fire and smoke detection pipeline for the Renesas RZ/V2N platform. It is designed to capture live video via USB, RTSP streams, or recorded files, process frames through a custom fine-tuned YOLOv8n model running on the DRP-AI hardware, and output annotated video with bounding boxes and alerts.

## 2. AI Pipeline & Architecture
The inference pipeline is designed for low latency and high accuracy:
- **Input Processing**: Video source (USB/RTSP/File) -> YOLOv8 letterbox preprocessing (320x320, RGB, CHW, float32)
- **AI Inference**: YOLOv8n (custom trained for fire/smoke) executes on the Renesas DRP-AI hardware.
- **Post-processing**: Class-aware Non-Maximum Suppression (NMS) filters overlapping predictions.
- **Tracking**: A stable Intersection-over-Union (IoU) tracker runs to reduce noise and provide a smoothed 5-frame identity lock.
- **Output**: Generates alerts, throttled cropped images of detections, and renders an annotated display.

### Models Used
- **yolov8n.onnx**: A 2-class (Fire, Smoke) YOLOv8n ONNX graph exported at Opset 17. The model output is `[1, 6, 2100]` representing `[center_x, center_y, width, height, fire_score, smoke_score]`.

## 3. Setup & Model Compilation
The model must be compiled using the DRP-AI TVM toolchain inside the RZ/V2N AI SDK Docker container:
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials
python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_fire/models/yolov8n.onnx \
  -o /drp-ai_tvm/data/renasas_fire/exe_v2n/yolov8n_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,320,320 -i images
```
*Outputs: `deploy.json`, `deploy.params`, `deploy.so`.*

## 4. Application Build Process
Build the C++ source using CMake within the SDK container:
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/renasas_fire/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
cp fire_smoke_detection ../../exe_v2n/
```

## 5. Deployment & Execution
Transfer the `exe_v2n` folder to the target RZ/V2N board (e.g., `/home/weston/tvm/renasas_fire/`).

**USB Camera (Live):**
```bash
cd /home/weston/tvm/renasas_fire
./fire_smoke_detection USB
```

**RTSP Stream (Live):**
```bash
export FIRE_RTSP='rtsp://user:password@camera-ip:554/stream'
./fire_smoke_detection USB
```

**Recorded Video (Headless with output save):**
```bash
./fire_smoke_detection --input /path/to/fire.mp4 --output /path/to/fire_processed.mp4 --no-display
```

## 6. Runtime Options
- `--input`, `-i`: Source (USB, /dev/videoN, RTSP, or file path).
- `--model-dir`: Custom model directory path (default `yolov8n_onnx`).
- `--output`, `-o`: File path to save annotated video.
- `--alerts-dir`: Custom path for alert crops.
- `--no-alerts`: Disables saving evidence crops.
- `--drpai-freq`: Sets the hardware inference frequency (1-127).
