> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Automatic Face Recognition (RTSP) — RZ/V2N

Built **on the Q02_face_authentication pipeline** (OpenCV + DRP-AI, no PreRuntime/
wayland/dmabuf), with a **YOLOv5-Face detector added** to make it fully automatic:

```
RTSP/USB → YOLOv5-Face (DRP-AI) → crop → FaceNet (DRP-AI, Q02 recipe)
         → SQLite gallery (cosine+euclidean) → temporal voting → Name (on screen)
```

Q02 does manual 1:1 authentication (you position a face + an ID photo). This turns it
into **automatic 1:N recognition** by replacing the manual box with the detector's box,
and Q02's two-face compare with a named SQLite gallery.

## About the FaceNet ONNX — you don't need it ✅
Q02 already ships **FaceNet compiled for V2N** (`facenet_model/deploy.so`). We reuse that
binary directly — it's copied into `exe_v2n/facenet_model/`. There is **no FaceNet ONNX
to source or compile**; sourcing a different FaceNet would change the weights and break
Q02's tuned preprocessing/threshold. So: FaceNet = done.

## FaceNet recipe reproduced exactly (from Q02 `run_inference`)
`facenet.cpp` matches Q02 byte-for-byte, which is essential to reuse its compiled model:
per-channel **equalizeHist** → resize **160** → **BGR→RGB** → **HWC→CHW** → **MinMax[0,1]**
→ SetInput. Output = **512-d raw** embedding. Match = **cosine > 0.23 AND euclidean < 10**
(`define.h` `TH_COSINE`/`TH_EUCLID` — Q02's values; tune on your data).

## Source (`src/`)
| File | Role |
|---|---|
| `main.cpp` | OpenCV capture (RTSP/USB) + 2 DRP-AI models + live loop + enrol |
| `define.h` | config/thresholds |
| `yolov5face.{h,cpp}` | detector CPU-preprocess + decode (box + 5 lm + NMS) |
| `facenet.{h,cpp}` | FaceNet embed (**exact Q02 recipe**) |
| `gallery.{h,cpp}` | SQLite gallery + Q02 cosine/euclidean match |
| `tracker.{h,cpp}` | temporal identity voting |
| `drp-ai_tvm_v251/`, `drp-ai_tvm_v261/`, `toolchain/` | copied from Q02 |
| `CMakeLists.txt` | Q02's build + `sqlite3` |

## Deploy bundle (`exe_v2n/`)
```
exe_v2n/
├── facenet_model/     deploy.so/json/params   ← from Q02 (done)
├── yolov5face_onnx/   deploy.so/json/params   ← YOU compile from the ONNX (below)
├── face_rec_bg.jpg
└── face_recognition   ← built binary
gallery.db is created on first run.
```

## Remaining step — compile the detector
The detector ONNX is already generated for you at:
`face_recognition_v2n/models/yolov5n-face.onnx`  (input `input [1,3,640,640]`, output `[1,25200,16]`).

Copy it to the container and compile (INT8 path):
```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials
python3 compile_onnx_model_quant.py ../data/models/yolov5n-face.onnx \
   -o ../data/facedet_onnx -t $SDK -d $TRANSLATOR -c $QUANTIZER -s 1,3,640,640 -i input
# then place the result as exe_v2n/yolov5face_onnx/
```

## Build (SDK container)
```bash
export PRODUCT=V2N
cd face_recognition_v2n/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=./toolchain/runtime.cmake ..
make -j$(nproc)          # -> face_recognition
```

## Run (board)
```bash
cd /home/weston/tvm
su
export FR_RTSP="rtsp://user:pass@<cam-ip>:554/stream"   # omit for USB camera
./face_recognition
```
Keys (video window focused): **a** = enrol largest face (type name in terminal) · **l** = list · **q** = quit.

## Verify after the detector compiles
1. `yolov5face_onnx/deploy.json` output = `[1,25200,16]` and the app detects faces (green/red boxes).
2. If faces detect but recognition is poor, tune `TH_COSINE`/`TH_EUCLID` in `define.h` on real enrolments.
3. Dual-model memory: FaceNet loads at `start + FACENET_DRPAI_MEM_OFFSET` (64 MB) — raise if its `LoadModel` fails.
