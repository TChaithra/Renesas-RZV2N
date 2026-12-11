/***********************************************************************************************************************
* File Name    : define.h
* Description  : RZ/V2N fall detection configuration.
***********************************************************************************************************************/
#ifndef FALL_DETECTION_DEFINE_H
#define FALL_DETECTION_DEFINE_H

#include <array>
#include <cstddef>

namespace fall_detection
{

/* DRP-AI TVM model-object directory, relative to the application working directory. */
constexpr const char* MODEL_DIRECTORY = "yolov8nfall_onnx";

/* The included ONNX graph is YOLOv8n Detect, input [1,3,320,320], output [1,5,2100]. */
constexpr int MODEL_INPUT_WIDTH = 320;
constexpr int MODEL_INPUT_HEIGHT = 320;
constexpr int NUM_CLASSES = 1;
constexpr int OUTPUT_FEATURES = 4 + NUM_CLASSES;
constexpr int OUTPUT_PREDICTIONS = 2100;
constexpr std::size_t OUTPUT_ELEMENTS =
    static_cast<std::size_t>(OUTPUT_FEATURES) * OUTPUT_PREDICTIONS;

constexpr std::array<const char*, NUM_CLASSES> CLASS_NAMES = {"Fall-Detected"};

/* Values retained from Fall/fall.py. */
constexpr float CONFIDENCE_THRESHOLD = 0.40F;
constexpr float NMS_THRESHOLD = 0.45F;
constexpr int MAX_DETECTIONS = 100;

/* StableTracker values retained from Fall/fall.py. */
constexpr float TRACK_MATCH_IOU = 0.40F;
constexpr int TRACK_MAX_DISAPPEARED = 8;
constexpr std::size_t TRACK_SMOOTHING_FRAMES = 5;

constexpr unsigned int ALERT_COOLDOWN_FRAMES = 30;
constexpr int DEFAULT_DRPAI_FREQUENCY = 2;
constexpr int DEFAULT_INFER_EVERY_N_FRAMES = 3;

}  // namespace fall_detection

#endif  // FALL_DETECTION_DEFINE_H
