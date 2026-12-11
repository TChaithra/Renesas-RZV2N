> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Fire and Smoke Detection — Renesas RZ/V2N

This is a single-model RZ/V2N application for fire and smoke detection. It follows the native DRP-AI TVM deployment structure used by `R01_object_detection`, uses the live USB/RTSP capture behavior proven by `face_recognition_v2n`, and ports the fire/smoke preprocessing, thresholds, class-aware NMS, stable tracking, counters, alerts, and recorded-video behavior from `Fire`.

```text
USB / RTSP / recorded video
             |
             v
YOLOv8 letterbox (320x320, RGB, CHW, float32)
             |
             v
YOLOv8n fire/smoke on DRP-AI (one model)
             |
             v
class-aware NMS -> stable IoU tracker -> overlay / alert crops / output video
```

No files in `Fire`, `Renasa_face`, `R01_object_detection`, or `face_recognition_v2n` are changed by this implementation.

## Contents

| Path | Purpose |
|---|---|
| `src/main.cpp` | DRP-AI model loading, inference loop, CLI, display, and recording |
| `src/yolov8.{h,cpp}` | Fire-reference letterbox preprocessing and YOLOv8 decode/NMS |
| `src/tracker.{h,cpp}` | Fire-reference IoU tracking and five-frame class smoothing |
| `src/video_source.{h,cpp}` | USB, `/dev/videoN`, RTSP, and recorded-file capture |
| `src/alert_writer.{h,cpp}` | Throttled clean detection crops |
| `src/drp-ai_tvm_v251/` | RZ/V2N DRP-AI runtime wrapper reused from the working reference |
| `models/yolov8n.onnx` | Trained fire/smoke YOLOv8n graph for compiler input |
| `exe_v2n/` | Staging folder for the board deployment bundle |
| `tools/` | Re-export and independent ONNX validation helpers |
| `tests/` | Host-side preprocessing, decode, NMS, and tracker tests |

## Model

The generic `Fire/yolov8n.pt` is an 80-class COCO checkpoint and is not itself a fire/smoke detector. The Fire reference trained that checkpoint on the two-class dataset and produced `Fire/runs/detect/finetuning/weights/best.pt`. The included [yolov8n.onnx](models/yolov8n.onnx) is the corresponding trained export, named as requested for this use case.

| Property | Value |
|---|---|
| Input | `images`, float32 `[1,3,320,320]` |
| Output | `output0`, float32 `[1,6,2100]` |
| Output features | `[center_x, center_y, width, height, fire_score, smoke_score]` |
| Classes | `0: fire`, `1: smoke` |
| ONNX opset | 17 |
| SHA-256 | `6ce4106a42fa7b0193388d0ddab9425497867392d3f9466ab686f24fa9146778` |

The original reference export declared opset 20. The included graph declares the more conservative opset 17 after a full ONNX schema check; the graph structure and weights are unchanged. Outputs were compared on multiple frames from `Fire/fire.mp4` and were exactly equal. See [MODEL_CARD.md](models/MODEL_CARD.md) for provenance and validation details.

## 1. Compile the ONNX model for RZ/V2N

The application uses DRP-AI TVM model objects, just like `R01_object_detection`; it does not load ONNX directly on the board. Run this stage inside the RZ/V2N AI SDK container used by the working reference application. The reference workspace identifies RZ/V2N AI SDK v6.30.

Using the quantization helper and environment variables supplied by that SDK:

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials

python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_fire/models/yolov8n.onnx \
  -o /drp-ai_tvm/data/renasas_fire/exe_v2n/yolov8n_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,320,320 -i images
```

The resulting `exe_v2n/yolov8n_onnx/` must contain:

```text
deploy.json
deploy.params
deploy.so
```

If the exact SDK release exposes model compilation through a differently named helper, use its equivalent ONNX compilation flow with input name `images` and static shape `1,3,320,320`. Do not enable end-to-end NMS during compilation; NMS is implemented in the application.

## 2. Build the application

Run inside the same RZ/V2N AI SDK container:

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/renasas_fire/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
```

Stage the binary:

```bash
cp fire_smoke_detection ../../exe_v2n/
```

## 3. Deploy to the board

Copy all contents of `exe_v2n/` to `/home/weston/tvm/renasas_fire/` on the RZ/V2N. The final layout is:

```text
/home/weston/tvm/renasas_fire/
├── fire_smoke_detection
├── fire-smoke-labels.txt
└── yolov8n_onnx/
    ├── deploy.json
    ├── deploy.params
    └── deploy.so
```

Run from that directory so the default relative model path resolves correctly:

```bash
cd /home/weston/tvm/renasas_fire
su
```

Live USB camera, matching the face-recognition live behavior:

```bash
./fire_smoke_detection USB
```

Live RTSP stream:

```bash
export FIRE_RTSP='rtsp://user:password@camera-ip:554/stream'
./fire_smoke_detection USB
```

An existing `FR_RTSP` value is also accepted so the same live source configuration can be reused from `face_recognition_v2n`. A URL can alternatively be passed as the input argument.

Recorded video (annotated output is generated under `outputs/` by default):

```bash
./fire_smoke_detection /home/weston/videos/fire.mp4
```

Recorded video with an explicit output path and without a display window:

```bash
./fire_smoke_detection \
  --input /home/weston/videos/fire.mp4 \
  --output /home/weston/videos/fire_processed.mp4 \
  --no-display
```

## Runtime options

```text
--input, -i SOURCE                 USB, /dev/videoN, rtsp://..., or a video file
--model-dir DIR                    Compiled model directory; default yolov8n_onnx
--output, -o PATH|none             Output recording path, or disable output
--alerts-dir DIR                   Alert crops; default fire_alerts
--no-alerts                        Disable alert crops
--no-display                       Headless processing
--loop                             Loop a recorded video
--infer-every N                    Infer once per N frames; default 1
--drpai-freq N                     RZ/V2N frequency factor 1..127; default 2
--output-layout channels-first     Included ONNX/compiled-model layout (default)
--output-layout rows-first         Compatibility option if a compiler transposes output
```

Alert crops are saved from the clean source frame at most once every 30 frames per tracked object. Fire boxes are red, smoke boxes are gray, and the overlay reports counts and an alert state even when no objects are present.

## Verification

The portable postprocessing and tracker test does not require the Renesas SDK:

```bash
cd tests
./run_host_tests.sh
```

Validate the ONNX graph with desktop OpenCV DNN:

```bash
python3 tools/validate_onnx.py models/yolov8n.onnx
python3 tools/validate_onnx.py models/yolov8n.onnx --video ../Fire/fire.mp4
```

Full DRP-AI execution and HDMI validation must be performed on the RZ/V2N after generating `yolov8n_onnx/deploy.*`; those compiler artifacts depend on the installed Renesas AI SDK and are intentionally not fabricated in this repository.
