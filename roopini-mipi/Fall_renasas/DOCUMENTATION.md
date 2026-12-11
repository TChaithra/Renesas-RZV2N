# Fall Detection on Renesas RZ/V2N

## 1. Overview
This application implements an AI-driven Fall Detection usecase designed specifically for the Renesas RZ/V2N hardware platform. Using a fine-tuned YOLOv8n model, the application processes video streams in real-time to detect individuals and identify if a fall event has occurred, serving as a critical component in safety monitoring systems.

## 2. AI Pipeline & Architecture
The system integrates smoothly into the established DRP-AI TVM structure:
- **Video Capture**: Frames are grabbed from USB, RTSP, or recorded video files via OpenCV and GStreamer.
- **Pre-processing**: Frames are scaled via letterboxing to a strict `320x320` resolution in float32 CHW format.
- **AI Inference**: The YOLOv8n fall model executes via the DRP-AI hardware accelerator.
- **Post-processing**: Bounding boxes are filtered using NMS.
- **Tracking & Heuristics**: Temporal tracking and box-ratio heuristics are applied to eliminate environmental noise and false-positive fall detections, ensuring alerts are only triggered for genuine events.

### Models Used
- **yolov8nfall.onnx**: YOLOv8n topology fine-tuned for fall detection.
  - Input: `[1, 3, 320, 320]`
  - Deployed using the DRP-AI TVM INT8 quantization pipeline.

## 3. Setup & Model Compilation
Ensure you are operating inside the RZ/V2N AI SDK container to execute the DRP-AI compilation scripts:
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials

python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/Fall_renasas/models/yolov8nfall.onnx \
  -o /drp-ai_tvm/data/Fall_renasas/exe_v2n/yolov8nfall_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,320,320 -i images
```

## 4. Application Build Process
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/Fall_renasas/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
cp fall_detection ../../exe_v2n/
```

## 5. Deployment & Execution
Transfer the entire `exe_v2n` bundle to your target EVK board via SCP.

Navigate to the directory on the board and run the application:
```bash
# Run with live USB camera feed
./fall_detection USB

# Run on a recorded video file
./fall_detection /path/to/video.mp4
```

## 6. Tuning and Maintenance
- **Calibration Issues**: If bounding box regressions or false positives appear frequently, verify that the dataset used for INT8 quantization calibration correctly represents the target deployment environment.
- **Heuristic Filtering**: To refine accuracy, the C++ tracker includes configurable logic based on width-to-height ratios and tracking duration to suppress transient falls.
