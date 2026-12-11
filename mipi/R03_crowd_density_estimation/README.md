> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Crowd Density Estimation (DRP-AI)

## Application: Overview
This application estimates crowd density from a camera stream and displays tracked persons, density heat cells, hotspot regions, and alert status on HDMI.

This is a Renesas RZ/V DRP-AI C++ port of the `crowd-density-estiamtion.py` pipeline. It keeps the R02 DRP-AI runtime, camera capture, Wayland display, and ByteTrack flow, then adds crowd-density analysis on top of person tracking.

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
* **Post-Processing**: YOLOv8 person decode, low/high confidence ByteTrack, same-person dedupe, perspective self-calibration, density grid, and connected hotspot detection.
* **Display**: OpenCV/Wayland overlay with tracked persons, grid heatmap, hotspot boxes, density level, peak density, and alerts.

## Runtime Bundle
The application expects the compiled crowd-density model object directory beside the executable:

```sh
crowd_density_onnx/
  deploy.json
  deploy.params
  deploy.so          # required for V2N/V2L; optional on V2H when SDK output omits it
  preprocess/
    drp_param_info.txt
    ...
coco-labels-2014_2017.txt
crowd_density_estimation
```

If your compiled files are currently under another directory name, rename that directory to `crowd_density_onnx` or update `src/define.h` `model_dir`.

## Application: Build Stage

1. Register your environment variables:
    ```sh
    export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
    export PRODUCT=V2N   # or V2H / V2L
    ```
2. Move to the source code directory:
    ```sh
    cd ${PROJECT_PATH}/R03_crowd_density_estimation/src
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
5. The application binary `crowd_density_estimation` will be generated in `build/`.

## Application: Configuration
Crowd parameters can be customized in `src/define.h`.

* `CROWD_GRID_ROWS`, `CROWD_GRID_COLS` - Density grid resolution.
* `DENSITY_MODERATE`, `DENSITY_HIGH` - Density thresholds in people per square meter.
* `CROWD_MIN_HOTSPOT_CELLS` - Minimum connected dense cells to mark a hotspot.
* `CROWD_NEIGHBOR_RADIUS_M` - Radius used for local density estimation.
* `MAX_BOX_AREA_FRAC`, `PERSON_MIN_HEIGHT_FRAC`, `PERSON_MAX_ASPECT` - Person box filters.

## Application: Run Stage

1. On the board terminal, go to the `tvm` directory of the rootfs containing `crowd_density_onnx`, labels, and the executable.
    ```sh
    cd /home/weston/tvm
    ```
2. Run the application as root.
    ```sh
    su
    ./crowd_density_estimation
    ```
3. Press `ENTER` on the terminal to terminate the application.