# MIPI camera versions of Roopini's applications (RZ/V2N)

Ported from `roopini-models-usb`, using `R02_intrusion_detection_mipi` as the reference.
Detection, tracking and alert logic is the same as in the USB versions.

| Folder | Executable | Model folders in `exe_v2n` |
|:---|:---|:---|
| renasas_fire | `fire_smoke_detection` | `yolov8n_onnx`: compiled by `../automate.sh build` |
| Fall_renasas | `fall_detection` | `yolov8nfall_onnx`: ready |
| renasas_wrongway | `wrong_way_detection` | `yolov8n_onnx`: ready (same folder name as fire: keep them in separate directories) |
| renasas_anpr | `anpr_v2n` | `vehicle_yolo_onnx`, `plate_yolo_onnx`, `cct_cpu_tvm`: ready. Do not compile `models/yolo26n_vehicle_detection_640.onnx`: it has 9 classes, the code needs the 80-class model |
| face_recognition_v2n | `face_recognition` | `yolov5face_onnx`: compiled by `../automate.sh build`. `facenet_model`: ready |

`../automate.sh build` builds everything. For manual steps see the README in each folder.

## Run (board, as root)
```sh
./fire_smoke_detection                                # MIPI camera opened directly, /dev/video0fr
./fire_smoke_detection /tmp/gst_shm/lens1_raw.sock    # when smartip_engine is running (it owns the camera)
./fire_smoke_detection --gui                          # also show the window
./fire_smoke_detection USB                            # USB camera
```
RTSP URLs still work. Recorded video files still work, except in face_recognition, which never supported them.
Other options: `--lens` and `--zmq-port` (`--lens=lens1 --zmq-port=5557`).
Results go to smartip_engine as JSON on port 5557, topic `events/ai_coordinates`.

The window is now off by default. The `*_RTSP` environment variables only apply to the `USB` input.
Frames are 640x360. To try a larger size with `/dev/video0fr` (for example for ANPR plates), change
`FRAME_WIDTH` and `FRAME_HEIGHT` in `src/mipi_input.h`. The `.sock` input must stay 640x360.
