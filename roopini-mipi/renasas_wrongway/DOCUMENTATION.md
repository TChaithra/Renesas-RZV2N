# Wrong Way Detection on Renesas RZ/V2N

## 1. Overview
The Wrong Way Detection application is a real-time AI solution built for the Renesas RZ/V2N platform. It leverages a custom trained 2-class YOLOv8n model to identify vehicles traveling in authorized vs. unauthorized directions (`Right-side` and `Wrong-side`). It supports inputs from USB cameras, RTSP streams, and pre-recorded video files.

## 2. AI Pipeline & Architecture
The inference pipeline mirrors the project's standard structure for isolated AI usecases:
- **Input Handling**: GStreamer capture handles dynamic resolution and fps from live or file-based sources.
- **Pre-processing**: YOLOv8 letterbox padding prepares the image (320x320, RGB) for inference.
- **AI Inference (DRP-AI)**: The custom YOLOv8n wrong-way model processes the frame on hardware.
- **Post-processing**: Bounding box decoding and NMS extract accurate locations for the two classes.
- **Stable Tracking**: An IoU-based tracker filters transient false positives and guarantees sustained identity assignments.
- **Alert Writer**: Automatically captures and saves cropped evidence images of wrong-way violators to an `alerts` directory.

### Models Used
- **yolov8nwrong.onnx**: A fine-tuned YOLOv8n exported using **Opset 17**. 
  - Input: `[1, 3, 320, 320]`
  - Output: `[1, 6, 2100]` representing 2 classes (`Right-side`, `Wrong-side`) plus 4 coordinate properties.

## 3. Setup & Model Compilation
Use the DRP-AI TVM quantization compiler on your build server (inside the AI SDK Docker container). Ensure the model was exported with **Opset 17** to avoid `errno=115` hardware timeouts.
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials
python3 compile_onnx_model_quant.py \
  ../data/rzv_ai_sdk/renasas_wrongway/models/yolov8nwrong.onnx \
  -o ../data/wrong_yolo_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,320,320 -i images
```

## 4. Application Build Process
```bash
cd /drp-ai_tvm/data/rzv_ai_sdk/renasas_wrongway/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j$(nproc)
```

## 5. Deployment & Execution
Transfer the compiled model folder, the `wrong_way_detection` binary, and `wrong-way-labels.txt` to the EVK board (e.g., `/home/weston/tvm`).

**USB Camera:**
```bash
./wrong_way_detection --model-dir wrong_yolo_onnx USB
```

**Recorded Video (saving annotated output):**
```bash
mkdir -p outputs
./wrong_way_detection --model-dir wrong_yolo_onnx --output outputs/wrong_processed.avi wrong.mp4
```
*(Note: Use `.avi` extension as embedded boards typically lack native `.mp4` H264 encoding plugins).*

## 6. Troubleshooting
- **Model Output Mismatch (`expected 12600`)**: Indicates you compiled the base 80-class COCO YOLOv8 model instead of the fine-tuned 2-class `best.onnx`.
- **DRP-AI Timeout (`errno=115`)**: Indicates the ONNX graph was compressed or exported with a bad opset (like 12). Re-export using `--opset 17` without using `onnxslim`.
- **GStreamer `cannot link elements`**: Indicates the `--output` folder path doesn't exist on the board, or you attempted to encode a format (like `.mp4`) unsupported by the board's GStreamer installation.
