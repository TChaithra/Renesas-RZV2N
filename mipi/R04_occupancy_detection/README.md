> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Occupancy Detection (DRP-AI)

## Application: Overview
This application estimates occupancy inside a monitored polygon from a camera stream and displays in-zone tracked people, occupancy state, capacity usage, and over-capacity alerts on HDMI.

This is a Renesas RZ/V DRP-AI C++ application using the same board-ready runtime structure as R01, R02, and R03. It runs a DRP-AI compiled YOLOv8 person detector, applies ByteTrack-style tracking, deduplicates stable person tracks, and converts the count into `VACANT`, `OCCUPIED`, `NEAR CAPACITY`, or `OVER CAPACITY`.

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
* **Inference Pipeline**: `MeraDrpRuntimeWrapper` runs the DRP-AI compiled person detector.
* **Pre-Processing**: Handled by DRP-AI `PreRuntime` using the model `preprocess` bundle.
* **Post-Processing**: YOLOv8 person decode, low/high confidence ByteTrack, NXP-compatible 30% polygon-overlap filtering, same-person IoU/containment dedupe, seven-sample median count, and occupancy capacity analysis.
* **Display**: OpenCV/Wayland overlay with the six-point monitored zone, in-zone tracked persons, occupancy state, capacity percentage, maximum occupancy, and alert history.

## Runtime Bundle
The application expects the compiled occupancy model object directory beside the executable:

```sh
occupancy_detection_onnx/
  deploy.json
  deploy.params
  deploy.so          # required by the runtime wrapper
  preprocess/
    drp_param_info.txt
    ...
coco-labels-2014_2017.txt
occupancy_detection
```

The current bundle is based on the Renesas-ready person detector artifacts already present in R02/R03. The V2N runtime bundle in this workspace includes `deploy.so`; for V2H and V2L, place the matching DRP-AI TVM generated `deploy.so` in the same `occupancy_detection_onnx` directory before running. If you later compile a dedicated NXP occupancy ONNX model with DRP-AI TVM, place its generated files under `occupancy_detection_onnx` or update `src/define.h` `model_dir`.

## Application: Build Stage

1. Register your environment variables:
    ```sh
    export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
    export PRODUCT=V2N   # or V2H / V2L
    ```
2. Move to the source code directory:
    ```sh
    cd ${PROJECT_PATH}/R04_occupancy_detection/src
    ```
3. Create and move to the `build` directory:
    ```sh
    mkdir -p build && cd build
    ```
4. Build the application inside the SDK container:
    ```sh
    cmake -DCMAKE_TOOLCHAIN_FILE=./toolchain/runtime.cmake ..
    make -j$(nproc)
    ```
5. The application binary `occupancy_detection` will be generated in `build/`.

## Application: Configuration
Occupancy parameters can be customized in `src/define.h`.

* `OCCUPANCY_CAPACITY` - Maximum allowed in-zone count (default `5`, matching `occupancy-final-nocpu.py`).
* `OCCUPANCY_NEAR_CAPACITY_PCT` - Percentage where the state changes to `NEAR CAPACITY`.
* `OCCUPANCY_ZONE_NORM` - Six normalized polygon points copied from the NXP application.
* `ZONE_OVERLAP_FRAC` - Minimum fraction of a person box that must overlap the zone (default `0.30`).
* `OCCUPANCY_COUNT_WINDOW` - Median window used to stabilize the in-zone count (default `7`).
* `MAX_BOX_AREA_FRAC`, `PERSON_MIN_ASPECT`, `PERSON_MAX_ASPECT`, `PERSON_MIN_AREA` - Person box filters.
* `SAVE_OCCUPANCY_SNAPSHOTS` - Set to `1` to save over-capacity snapshots.

## Application: Run Stage

1. On the board terminal, go to the `tvm` directory of the rootfs containing `occupancy_detection_onnx`, labels, and the executable.
    ```sh
    cd /home/weston/tvm
    ```
2. Run the application as root.
    ```sh
    su
    ./occupancy_detection
    ```
3. Press `ENTER` on the terminal to terminate the application.
