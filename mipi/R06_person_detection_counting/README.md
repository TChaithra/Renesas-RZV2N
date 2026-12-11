> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Person Detection Counting (DRP-AI)

## Application: Overview
This application detects people from a camera stream and counts line-crossing events on Renesas RZ/V boards. It displays tracked person IDs, a configurable counting line, `IN` and `OUT` totals, current occupancy, and recent crossing events on HDMI.

This is the Renesas C++/DRP-AI version of the NXP `person-counting-final-nocpu.py` application. The NXP app uses TFLite + VX delegate; this folder uses the same R01-R04 Renesas runtime style: DRP-AI TVM model bundle, OpenCV post-processing, ByteTrack-style tracking, and Wayland display.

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
* **Inference Pipeline**: `MeraDrpRuntimeWrapper` runs a DRP-AI compiled YOLOv8 person detector.
* **Pre-Processing**: DRP-AI `PreRuntime` handles resize/preprocess using the model `preprocess` bundle.
* **Post-Processing**: YOLOv8 person decode, NMS, size filtering, ByteTrack-style tracking, duplicate suppression, and line-crossing detection.
* **Counting Logic**: A configurable line is defined in normalized coordinates. Track centers crossing the line increment `IN` or `OUT`.
* **Display**: OpenCV/Wayland overlay with tracked persons, counting line, totals, current occupancy, and event log.

## Runtime Bundle
The application expects the compiled model object directory beside the executable:

```sh
person_detection_counting_onnx/
  deploy.json
  deploy.params
  deploy.so
  preprocess/
    drp_param_info.txt
    ...
coco-labels-2014_2017.txt
person_detection_counting
```

The original NXP model is included for reference at:

```sh
reference_models/person-detection-counting.tflite
```

To run the exact NXP model on Renesas, compile that model with DRP-AI TVM and place the generated files under `person_detection_counting_onnx`. The current V2N bundle is based on the Renesas-ready YOLOv8 person detector already present in this workspace; V2H/V2L folders may need matching `deploy.so` generated in the Renesas SDK.

## Application: Build Stage

1. Register your environment variables:
    ```sh
    export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
    export PRODUCT=V2N   # or V2H / V2L
    ```
2. Move to the source code directory:
    ```sh
    cd ${PROJECT_PATH}/R05_person_detection_counting/src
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
5. The binary `person_detection_counting` will be generated in `build/`.

## Application: Configuration
Counting parameters can be customized in `src/define.h`.

* `LINE_X1_NORM`, `LINE_Y1_NORM`, `LINE_X2_NORM`, `LINE_Y2_NORM` - Counting line endpoints over the 640x360 visible frame.
* `COUNTING_LINE_DEADBAND_PX` - Pixel deadband around the line to reduce jitter.
* `CROSSING_MIN_HIT_STREAK` - Minimum stable matched frames before a track can count.
* `TH_PROB`, `CONF_THRESHOLD_HIGH`, `CONF_THRESHOLD_LOW`, `TH_NMS` - Detection and tracking thresholds.
* `MAX_BOX_AREA_FRAC`, `PERSON_MIN_HEIGHT_FRAC`, `PERSON_MAX_ASPECT` - Person box filters.
* `SAVE_COUNTING_SNAPSHOTS` - Set to `1` to save crossing snapshots under `counting_snapshots/`.

## Application: Run Stage

1. On the board terminal, go to the `tvm` directory of the rootfs containing `person_detection_counting_onnx`, labels, and the executable.
    ```sh
    cd /home/weston/tvm
    ```
2. Run as root.
    ```sh
    su
    ./person_detection_counting
    ```
3. Press `ENTER` on the terminal to terminate the application.
