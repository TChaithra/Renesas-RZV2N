# Renesas RZ/V2N AI applications (MIPI camera)

AI applications for the RZ/V2N board. All of them were moved from the USB camera to the MIPI camera.
Image scaling and colour conversion run on the VSP hardware, and the AI runs on the DRP-AI.

| Folder | Application | Program |
|:---|:---|:---|
| `mipi/R02_intrusion_detection` | Intrusion detection | `intrusion_detection` |
| `mipi/R03_crowd_density_estimation` | Crowd density estimation | `crowd_density_estimation` |
| `mipi/R04_occupancy_detection` | Occupancy counting | `occupancy_detection` |
| `mipi/R05_helmet_detection` | Helmet detection | `helmet_detection` |
| `mipi/R06_person_detection_counting` | Person detection and counting | `person_detection_counting` |
| `mipi/R07_vehicle_color_type_detection` | Vehicle colour and type | `vehicle_color_type` |
| `roopini-mipi/renasas_fire` | Fire and smoke detection | `fire_smoke_detection` |
| `roopini-mipi/Fall_renasas` | Fall detection | `fall_detection` |
| `roopini-mipi/face_recognition_v2n` | Face recognition | `face_recognition` |
| `roopini-mipi/renasas_anpr` | Number plate recognition (ANPR) | `anpr_v2n` |
| `roopini-mipi/renasas_wrongway` | Wrong-way detection | `wrong_way_detection` |

## Build and copy to the board
```sh
./automate.sh build     # builds all programs on the build server, result in board_files/
./automate.sh deploy    # copies board_files/ to the board (/home/weston/mipi)
```
The server and board addresses are at the top of `automate.sh` (`SERVER=` and `BOARD=` can also be set when running it).

## Run on the board
```sh
./person_detection_counting                               # MIPI camera, /dev/video0fr
./person_detection_counting /tmp/gst_shm/lens1_raw.sock   # when smartip_engine is running
./person_detection_counting --gui                         # also show the HDMI window
```
Results are sent as JSON on port 5557, topic `events/ai_coordinates`.

## CPU load
Person counting, crowd density, occupancy, helmet and vehicle colour/type use the same display pipeline
as intrusion detection. Without `--gui` each of them uses about 12.5–13.7% CPU on the board.

More details: `mipi/README.md`, `roopini-mipi/README.md` and the README in each folder.
