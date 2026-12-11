# Automatic Number Plate Recognition (ANPR) on Renesas RZ/V2N

## 1. Overview
This application provides a highly optimized Automatic Number Plate Recognition (ANPR) pipeline for the Renesas RZ/V2N platform. It utilizes a three-stage cascade AI model approach to detect vehicles, locate license plates on those vehicles, and perform text recognition (OCR) on the plates in real-time.

## 2. AI Pipeline & Architecture
The system employs three cascaded neural networks:
1. **Vehicle Detection (DRP-AI)**: A YOLO26n model detects vehicles (cars, trucks, motorcycles, etc.) in a `640x640` field of view.
2. **Plate Detection (DRP-AI)**: A localized YOLO26n model runs on crops of the detected vehicles to pinpoint the license plate at `224x224`.
3. **OCR / CCT (CPU TVM)**: A Character Classification/Transcription (CCT) model runs on the plate crops (`128x64`) to recognize alphanumeric characters.
4. **Stabilization Tracking**: Extracted texts are aggregated over a tracked vehicle's lifecycle using positional voting to guarantee recognition stability and prevent character hallucination.

### Models Used
- **yolo26n_vehicle_detection_640.onnx**: YOLO26 self-attention model. Input `[1,3,640,640]`, Output `[1,13,8400]`. (Hardware)
- **yolo26n_plate_detection_224.onnx**: YOLO26 self-attention model. Input `[1,3,224,224]`, Output `[1,5,1029]`. (Hardware)
- **cct.onnx**: Static batch-1 graph for OCR. Input `[1,3,64,128]`. (CPU)

## 3. Setup & Model Compilation
*Note: Due to YOLO26 self-attention mechanisms, you must use DRP-AI Translator i8 **v1.12 or newer**.*

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials

# Compile Vehicle Detector
python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_anpr/models/yolo26n_vehicle_detection_640.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/vehicle_yolo_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" -s 1,3,640,640 -i images

# Compile Plate Detector
python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_anpr/models/yolo26n_plate_detection_224.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/plate_yolo_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" -s 1,3,224,224 -i images

# Compile OCR (CPU-only)
python3 compile_cpu_only_onnx_model.py \
  /drp-ai_tvm/data/renasas_anpr/models/cct.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/cct_cpu_tvm \
  -s 1,3,64,128 -i input
```
**CRITICAL**: Verify the `addr_map.txt` compiler reports to ensure memory separation. The vehicle detector must end below `0x1A000000`, and the plate detector offset (`DRP-AI base + 0x1A000000`) must fit. Adjust `PLATE_DRPAI_MEMORY_OFFSET` in `define.h` if necessary.

## 4. Application Build Process
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/renasas_anpr/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
cp anpr_v2n ../../exe_v2n/
```

## 5. Deployment & Execution
Transfer `exe_v2n/` to the RZ/V2N board.

**Live USB / RTSP Stream:**
```bash
export ANPR_RTSP='rtsp://user:password@camera-ip:554/stream' # Optional
./anpr_v2n USB
```

**Recorded Video (Headless with result save):**
```bash
./anpr_v2n --input /path/to/anpr.mp4 --output /path/to/anpr_result.avi --no-display
```

### Runtime Commands
- `a w <plate>`: Add plate to whitelist.
- `a b <plate>`: Add plate to blacklist.
- `list`: Show all listed plates.
- `q`: Quit.

## 6. Testing
A comprehensive host test suite is available to independently verify the C++ tracking, stabilization math, and OCR logic before deployment:
```bash
cd renasas_anpr
./tests/run_host_tests.sh
```
