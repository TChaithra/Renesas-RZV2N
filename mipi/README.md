# MIPI camera versions of the Renesas AI applications (RZ/V2N)

Ported using `R02_intrusion_detection_mipi` as the reference. R04, R05 and R07 come from GitLab
(`vct_camera_ai_models`, branch `renesas-ai-applications`, commit `cf87c46`), the others from `Renesas-usb-no-build`.

Changes to detection compared with the USB versions:
- R02-R07: box positions are corrected for the centre 480x480 crop in the compiled V2N preprocess (`AI_CROP_*` in
  `src/define.h`). The model still does not see the outer 80 pixels on the left and right of the 640-pixel image.
- R02, R03, R06, R07: `MIN_BOX_WIDTH` is 25% smaller, because the corrected boxes are 25% narrower.
- R05: one label per head, and an alert needs 10 frames in a row at 50% confidence.

| Folder | Executable | Status of the model in `exe_v2n` |
|:---|:---|:---|
| R02_intrusion_detection | `intrusion_detection` | ready (person model) |
| R03_crowd_density_estimation | `crowd_density_estimation` | ready (person model) |
| R04_occupancy_detection | `occupancy_detection` | ready (person model) |
| R05_helmet_detection | `helmet_detection` | ready (3-class helmet model, from `helmet.onnx`) |
| R06_person_detection_counting | `person_detection_counting` | ready (person model) |
| R07_vehicle_color_type_detection | `vehicle_color_type` | ready (11-class vehicle model, from `dreamer.onnx`) |

## Build (SDK container)
`../automate.sh build` builds everything (see the comments in that file). To build one application by hand:
```sh
export PRODUCT=V2N
cd <app>/src && mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/runtime.cmake ..
make -j$(nproc)
```

## Run (board, as root, in the folder with the model files)
```sh
./occupancy_detection                                # MIPI camera opened directly, /dev/video0fr
./occupancy_detection /tmp/gst_shm/lens1_raw.sock    # when smartip_engine is running (it owns the camera)
./occupancy_detection --gui                          # also show the HDMI window
./occupancy_detection /dev/video0                    # USB camera
```
Other options: `--lens=lens1`, `--zmq-port=5557`, and a number 1..127 for the DRP-AI frequency.
If no MIPI camera is found, the application prints a warning and tries a USB camera.

## MIPI files in each `src`
| File | Purpose |
|:---|:---|
| `mipi_input.h` | Finds the MIPI camera and builds the GStreamer pipeline |
| `app_options.h` | Command line options |
| `zmq_publisher.h` | Sends results as JSON to smartip_engine (port 5557, topic `events/ai_coordinates`) |

## Showing results in the engine's video stream
`ai_engine.py` in the device application starts these programs (without `--gui`) and relays their results
from port 5557 to 5555. See `src/ai_engine/common/drpai.py` in the device application.
