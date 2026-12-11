> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# ANPR — Renesas RZ/V2N

This folder contains the isolated RZ/V2N implementation of the supplied ANPR use case. It follows the native `R01_object_detection` DRP-AI TVM deployment pattern, the live-input behavior of `face_recognition_v2n`, and the cascade/stabilization behavior in `anpr-main`.

```text
USB / RTSP / recorded video
             |
             v
vehicle YOLO26n 640x640 (DRP-AI)
             |
             v
each tracked vehicle crop -> plate YOLO26n 224x224 (DRP-AI)
             |
             v
plate crop -> CCT 128x64 (CPU TVM) -> positional vote per vehicle track
             |
             v
vehicle + plate boxes + text/confidence/status + JSON/images + output video
```

No files outside `renasas_anpr` are required to be modified. The model directory contains only the three final ONNX deployment inputs.

## Model contracts

| Model | Input | Output | Runtime |
|---|---|---|---|
| `yolo26n_vehicle_detection_640.onnx` | `images`, float32 `[1,3,640,640]` | `output0` `[1,13,8400]` | DRP-AI |
| `yolo26n_plate_detection_224.onnx` | `images`, float32 `[1,3,224,224]` | `output0` `[1,5,1029]` | DRP-AI |
| `cct.onnx` | `input`, float32 `[1,3,64,128]`, RGB 0..255 | `output` `[1,15,37]` probabilities | CPU TVM |

Vehicle classes are `bus, car, minivan, motorcycle, rickshaw, truck, bicycle, person, others`. ANPR retains class IDs 0–6. The CCT alphabet is `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_`, where `_` is padding.

The supplied dynamic-batch CCT graph was fixed to batch 1 and retained under its required name, `cct.onnx`. A deterministic comparison against the supplied graph differed by at most `1.1e-6`. See [COMPATIBILITY.md](COMPATIBILITY.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Compile the models

Run in the RZ/V2N AI SDK container. The detector graphs contain YOLO26 self-attention, so install/select DRP-AI Translator i8 **v1.12 or newer** before invoking the AI SDK helper. AI SDK v6.30 itself ships Translator v1.04, which is too old for these graphs.

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials

python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_anpr/models/yolo26n_vehicle_detection_640.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/vehicle_yolo_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,640,640 -i images

python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/renasas_anpr/models/yolo26n_plate_detection_224.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/plate_yolo_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,224,224 -i images

python3 compile_cpu_only_onnx_model.py \
  /drp-ai_tvm/data/renasas_anpr/models/cct.onnx \
  -o /drp-ai_tvm/data/renasas_anpr/exe_v2n/cct_cpu_tvm \
  -s 1,3,64,128 -i input
```

Each output directory must contain `deploy.json`, `deploy.params`, and `deploy.so`. The application deliberately rejects an OCR `deploy.json` containing `mera_drp`; this guarantees that loading CCT at address zero cannot overlap the two detector objects.

Before deployment, use the detector compiler `addr_map.txt` reports to verify:

- the vehicle object ends below offset `0x1A000000`;
- the plate object at `DRP-AI base + 0x1A000000` fits in the reserved area.

If either condition fails, adjust `PLATE_DRPAI_MEMORY_OFFSET` in `src/define.h` to a verified 64-byte-aligned non-overlapping offset. Do not guess from `deploy.so` file sizes.

## Build

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/renasas_anpr/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
cp anpr_v2n ../../exe_v2n/
```

Deploy the complete `exe_v2n/` directory to the board and run from inside it.

## Run

Live USB, identical source selection behavior to face recognition:

```bash
./anpr_v2n USB
```

Live RTSP:

```bash
export ANPR_RTSP='rtsp://user:password@camera-ip:554/stream'
./anpr_v2n USB
```

Recorded video with automatic annotated output under `outputs/`:

```bash
./anpr_v2n /home/weston/videos/anpr.mp4
```

Headless with explicit output:

```bash
./anpr_v2n --input /home/weston/videos/anpr.mp4 \
  --output /home/weston/videos/anpr_result.mp4 --no-display
```

Runtime commands are `a w <plate>`, `a b <plate>`, `list`, and `q`. List entries are normalized and matched exactly or within one edit, with whitelist precedence. Confirmed results are printed as one-line `ANPR_RESULT` JSON and saved as a clean plate crop, annotated frame, and detailed JSON when alerts are enabled.

Important options:

```text
--vehicle-dir DIR   --plate-dir DIR   --ocr-dir DIR
--lists-dir DIR     --alerts-dir DIR  --no-alerts
--output PATH|none  --no-display      --loop
--infer-every N     --drpai-freq 1..127
```

## Verify on a development host

The test suite checks C++ preprocessing/decode/NMS/tracking/stabilization, all ONNX schemas and tensor contracts, and a real three-model cascade on `anpr-main/anpr.mp4`:

```bash
cd renasas_anpr
./tests/run_host_tests.sh
```

The final compiled `deploy.*` inference and memory placement must still be checked on the physical RZ/V2N because the Renesas compiler, device, and reserved memory are not present in this workspace.
