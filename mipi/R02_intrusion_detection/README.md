> **MIPI version.** Default input is the MIPI camera, default output is headless. See `../README.md` for how to run it.
> Text below that says "USB camera" describes the original version.

# Human Intrusion Detection (DRP-AI)

## Application: Overview
This application is designed to monitor a restricted zone and detect human intrusion using a camera, displaying the result on an HDMI screen.

This is a port of the `Intrusion-Dreamer` AI pipeline, modified to run natively in C++ on the **Renesas DRP-AI** accelerator. The application uses YOLOv3 (filtered for the COCO Person class) for high-performance detection and implements intrusion zone checking logic directly in C++ via DRP-AI TVM Runtime Wrapper.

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
* **Inference Pipeline**: C++ based `MeraDrpRuntimeWrapper` handles AI inference utilizing the onboard DRP-AI accelerator.
* **Pre-Processing**: Handled natively by DRP-AI `PreRuntime`.
* **Post-Processing**: Filtered to single-class (Person) objectness, followed by bounding box deduplication and Zone overlapping checks.
* **Display**: Custom high-resolution overlays drawn directly via OpenCV onto V4L2/Wayland display buffer (supporting up to 1080p).

## Application: Build Stage

1. Register your environment variables:
    ```sh
    export PROJECT_PATH=/drp-ai_tvm/data/rzv_ai_sdk
    ```
2. Move to the source code directory:
    ```sh
    cd ${PROJECT_PATH}/R02_intrusion_detection/src
    ```
3. Create and move to the `build` directory:
    ```sh
    mkdir -p build && cd build
    ```
4. Build the application (ensure the SDK docker container is active):
    ```sh
    cmake -DCMAKE_TOOLCHAIN_FILE=./toolchain/runtime.cmake ..
    make -j$(nproc)
    ```
5. The application binary `intrusion_detection` will be generated in `build/`.

## Application: Configuration
The Intrusion Zone and detection parameters can be customized in `src/define.h`.

* `ZONE_X1_NORM`, `ZONE_Y1_NORM` - Top left coordinates of restricted area (normalized 0.0 - 1.0)
* `ZONE_X2_NORM`, `ZONE_Y2_NORM` - Bottom right coordinates of restricted area (normalized 0.0 - 1.0)
* `ZONE_OVERLAP_FRAC` - Ratio of the person bounding box that must be inside the zone to trigger an intrusion event.

## Application: Run Stage

1. On the Board terminal, go to the `tvm` directory of the rootfs containing `deploy.so`, `coco-labels-2014_2017.txt`, the ONNX preprocess files, and the application executable.
    ```sh
    cd /home/weston/tvm
    ```
2. Run the application as the root user.
    ```sh
    su
    ./intrusion_detection
    ```
3. Press `ENTER` on the terminal to terminate the application.
