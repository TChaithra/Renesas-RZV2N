/***********************************************************************************************************************
* File Name    : define.h
* Description  : RZ/V2N ANPR application configuration.
***********************************************************************************************************************/
#ifndef ANPR_DEFINE_H
#define ANPR_DEFINE_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace anpr
{

constexpr const char* VEHICLE_MODEL_DIR = "vehicle_yolo_onnx";
constexpr const char* PLATE_MODEL_DIR = "plate_yolo_onnx";
constexpr const char* CCT_MODEL_PATH = "cct_cpu_tvm";

struct ModelConfig {
    int input_width;
    int input_height;
    int num_classes;
    int output_features;
    int output_predictions;
    float confidence_threshold;
    float nms_threshold;
    int max_detections;
};

/* Supplied YOLO26 vehicle export: output0 [1, 4 + 80, 8400]. */
constexpr ModelConfig VEHICLE_CONFIG = {
    640, 640, 80, 84, 8400, 0.25F, 0.45F, 100
};

/* Supplied YOLO26 plate export: output0 [1, 4 + 1, 1029]. */
constexpr ModelConfig PLATE_CONFIG = {
    224, 224, 1, 5, 1029, 0.25F, 0.45F, 10
};

/* COCO vehicle classes: bicycle=1, car=2, motorcycle=3, airplane=4, bus=5, train=6, truck=7 */
constexpr int FIRST_VEHICLE_CLASS = 1;
constexpr int LAST_VEHICLE_CLASS = 7;
constexpr int VEHICLE_LABEL_COUNT = 80;

constexpr int CCT_INPUT_WIDTH = 128;
constexpr int CCT_INPUT_HEIGHT = 64;
constexpr int CCT_OUTPUT_SLOTS = 15;
constexpr int CCT_OUTPUT_CLASSES = 37;
constexpr std::size_t CCT_OUTPUT_ELEMENTS = CCT_OUTPUT_SLOTS * CCT_OUTPUT_CLASSES;

/* Compiled detector objects must not overlap in the reserved DRP-AI area. */
constexpr std::uint64_t PLATE_DRPAI_MEMORY_OFFSET = 0x1A000000ULL;
constexpr std::size_t MAX_VEHICLES_FOR_PLATE_INFERENCE = 6;

/* Tracker values */
constexpr float TRACK_MATCH_IOU = 0.02F;
constexpr int TRACK_MAX_DISAPPEARED = 50;
constexpr std::size_t TRACK_SMOOTHING_FRAMES = 5;

constexpr unsigned int ALERT_COOLDOWN_FRAMES = 30;
constexpr int DEFAULT_DRPAI_FREQUENCY = 2;
constexpr int DEFAULT_INFER_EVERY_N_FRAMES = 3;
constexpr int OCR_MAX_ATTEMPTS = 20;
constexpr int OCR_REQUIRED_READS = 1;
constexpr float OCR_MIN_CONFIDENCE = 0.02F;
constexpr std::uint64_t TRACK_STATE_TTL_FRAMES = 90;

enum class OutputLayout
{
    ChannelsFirst,  // [1, features, predictions] (YOLOv8 default)
    RowsFirst       // [1, predictions, features]
};

}  // namespace anpr

#endif  // ANPR_DEFINE_H
