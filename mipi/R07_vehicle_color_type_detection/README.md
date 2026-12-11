> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Vehicle Color Type Detection (DRP-AI)

## Application: Overview
This application detects vehicles from a camera stream on Renesas RZ/V boards, classifies the vehicle type with a DRP-AI compiled model, and estimates vehicle color with an HSV crop heuristic.

This is the Renesas C++/DRP-AI version of the NXP `vehicle-final.py` application. The NXP app uses TFLite + VX delegate for vehicle type detection and classical OpenCV HSV logic for color. This folder keeps the R01-R05 Renesas structure: DRP-AI TVM runtime bundle, OpenCV post-processing, Wayland HDMI display, and board-specific `exe_v2*` folders.

### Supported Product
| Product | Supported AI SDK version |
| :--- | :--- |
| RZ/V2L Evaluation Board Kit (RZ/V2L EVK) | RZ/V2L AI SDK v7.00 |
| RZ/V2H Evaluation Board Kit (RZ/V2H EVK) | RZ/V2H AI SDK v6.00 |
| RZ/V2N Evaluation Board Kit (RZ/V2N EVK) | RZ/V2N AI SDK v6.30 |

### Input/Output
| Board | Input | Output |
| :--- | :--- | :--- |
| RZ/V2L EVK | MIPI camera | HDMI |
| RZ/V2H EVK | USB camera | HDMI |
| RZ/V2N EVK | USB camera | HDMI |

## Architecture Notes
* **Inference Pipeline**: `MeraDrpRuntimeWrapper` runs a DRP-AI compiled YOLOv8-style vehicle model.
* **Pre-Processing**: DRP-AI `PreRuntime` handles resize/preprocess using the model `preprocess` bundle.
* **Post-Processing**: 11-class vehicle decode, confidence filtering, NMS, size filtering, and vehicle type refinement.
* **Color Logic**: HSV crop heuristic classifies `black`, `blue`, `green`, `grey`, `orange`, `red`, `silver`, `white`, or `yellow`.
* **Display**: OpenCV/Wayland overlay with vehicle boxes and labels like `red car 0.82`.

## Runtime Bundle
The application expects the compiled model object directory beside the executable:

```sh
vehicle_color_type_onnx/
  deploy.json
  deploy.params
  deploy.so
  preprocess/
    drp_param_info.txt
    ...
vehicle-labels.txt
vehicle_color_type
```

The original NXP model is included for reference at:

```sh
reference_models/vehicle_new.tflite
```

To run the exact NXP model on Renesas, compile `vehicle_new.tflite` with DRP-AI TVM and place the generated files under `vehicle_color_type_onnx`. The current copied V2N bundle is only a placeholder pattern from the existing Renesas-ready samples; replace it with the real vehicle DRP-AI TVM output before deployment.

## Application: Build Stage

1. Register your environment variables:
    ```sh
    export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
    export PRODUCT=V2N   # or V2H / V2L
    ```
2. Move to the source code directory:
    ```sh
    cd ${PROJECT_PATH}/R07_vehicle_color_type_detection/src
    ```
3. Create and move to the `build` directory:
    ```sh
    mkdir -p build && cd build
    ```
4. Build inside the SDK container:
    ```sh
    cmake -DCMAKE_TOOLCHAIN_FILE=./toolchain/runtime.cmake ..
    make -j$(nproc)
    ```
5. The binary `vehicle_color_type` will be generated in `build/`.

## Application: Configuration
Vehicle parameters can be customized in `src/define.h`.

* `NUM_CLASS` - Vehicle classes, currently 11.
* `TH_PROB`, `CONF_THRESHOLD_HIGH`, `CONF_THRESHOLD_LOW`, `TH_NMS` - Detection thresholds.
* `MIN_BOX_WIDTH`, `MIN_BOX_HEIGHT`, `MAX_BOX_AREA_FRAC` - Box filters.
* `SMALL_LARGE_VEHICLE_*` - Refinement rules that reclassify implausibly small large-vehicle detections as `car`.
* `SAVE_VEHICLE_SNAPSHOTS` - Set to `1` to save vehicle snapshots.

## Application: Run Stage

1. On the board terminal, go to the `tvm` directory of the rootfs containing `vehicle_color_type_onnx`, `vehicle-labels.txt`, and the executable.
    ```sh
    cd /home/weston/tvm
    ```
2. Run as root.
    ```sh
    su
    ./vehicle_color_type
    ```
3. Press `ENTER` on the terminal to terminate the application.
