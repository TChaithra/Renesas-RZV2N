> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Fall Detection — Renesas RZ/V2N

This is a single-model RZ/V2N application for Fall detection. It follows the native DRP-AI TVM deployment structure used by `renasas_fire` and other applications.

## 1. Compile the ONNX model for RZ/V2N

Run this stage inside the RZ/V2N AI SDK container:

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/tutorials

python3 compile_onnx_model_quant.py \
  /drp-ai_tvm/data/Fall_renasas/models/yolov8nfall.onnx \
  -o /drp-ai_tvm/data/Fall_renasas/exe_v2n/yolov8nfall_onnx \
  -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" \
  -s 1,3,320,320 -i images
```

## 2. Build the application

Run inside the same RZ/V2N AI SDK container:

```bash
export PRODUCT=V2N
cd /drp-ai_tvm/data/Fall_renasas/src
mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
```

Stage the binary:

```bash
cp fall_detection ../../exe_v2n/
```

## 3. Deploy to the board

Copy all contents of `exe_v2n/` to your target directory on the RZ/V2N and run:

```bash
./fall_detection USB
```
