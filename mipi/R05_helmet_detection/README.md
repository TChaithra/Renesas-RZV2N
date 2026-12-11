> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Helmet Detection (DRP-AI)

## Overview

This Renesas RZ/V application runs the three-class YOLOv8 helmet model on DRP-AI and displays detections on HDMI.

Model classes:

1. `With Helmet`
2. `Without Helmet`
3. `Licence`

The application draws green boxes for `With Helmet`, red boxes for `Without Helmet`, and yellow boxes for `Licence`. `Without Helmet` boxes below 50% confidence are ignored. 10 violation frames in a row raise an alert; it re-arms after 30 clear frames. Change these in `src/define.h`.

## Model specification

The supplied `helmet.onnx` metadata declares a `320x320` input and three classes. Compile it in a new output directory with an explicit shape:

```sh
cd /drp-ai_tvm/tutorials

python3 compile_onnx_model_quant.py \
  -s 1,3,320,320 \
  ../data/models/helmet.onnx \
  -o ../data/helmet_320_new \
  -t "$SDK" \
  -d "$TRANSLATOR" \
  -c "$QUANTIZER"
```

Expected runtime shapes:

```text
Input:  [1,3,320,320]
Output: [1,7,2100]
```

The seven output attributes are four box coordinates plus three class scores.

Verify the generated bundle before deployment:

```sh
grep -nE "\[1, 3, 320, 320\]|\[1, 7, 2100\]" ../data/helmet_320_new/deploy.json
grep -nE "IMG_OWIDTH|IMG_OHEIGHT" ../data/helmet_320_new/preprocess/drp_param_info.txt
```

The final preprocessing width and height must both be `320`.

## Runtime layout

Place the complete generated bundle beside the application and rename it as follows:

```text
helmet_detection
helmet-labels.txt
helmet_detection_onnx/
  deploy.json
  deploy.params
  deploy.so
  preprocess/
    drp_param_info.txt
    ...
```

Do not mix `deploy.*` files and `preprocess/` files from different builds.

## Application build

Inside the Renesas SDK container:

```sh
export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
export PRODUCT=V2N

cd "$PROJECT_PATH/R05_helmet_detection/src"
mkdir -p build
cd build

cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j"$(nproc)"
```

The generated executable is `helmet_detection`.

## Run

```sh
cd /home/weston/tvm
./helmet_detection
```

Press `ENTER` in the terminal to stop the application.

## Safety checks

Before `runtime.SetInput()`, the application verifies that preprocessing produced exactly `320x320x3` FP32 data (`1,228,800` bytes). It also verifies that runtime output contains exactly `7x2100` elements and that the label file contains exactly three labels. A mismatch produces a clear error instead of continuing with an unsafe buffer.
