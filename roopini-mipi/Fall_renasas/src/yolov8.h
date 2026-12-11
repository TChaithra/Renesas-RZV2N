/***********************************************************************************************************************
* File Name    : yolov8.h
* Description  : YOLOv8 letterbox preprocessing and detection postprocessing.
***********************************************************************************************************************/
#ifndef FALL_DETECTION_YOLOV8_H
#define FALL_DETECTION_YOLOV8_H

#include <vector>

#include <opencv2/core.hpp>

#include "define.h"

namespace fall_detection
{

struct LetterboxInfo
{
    float scale = 1.0F;
    int pad_x = 0;
    int pad_y = 0;
    int source_width = 0;
    int source_height = 0;
};

struct Detection
{
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;
    float confidence = 0.0F;
    int class_id = -1;
};

enum class OutputLayout
{
    ChannelsFirst,  /* Included ONNX: [1, 5, 2100]. */
    RowsFirst       /* Optional compatibility: [1, 2100, 5]. */
};

/* BGR frame -> RGB, /255, planar float32 tensor [1,3,320,320]. */
LetterboxInfo preprocess_yolov8(const cv::Mat& frame_bgr, float* input);

/* Decode YOLOv8's already-activated class scores, undo letterboxing, then run class-aware NMS. */
std::vector<Detection> decode_yolov8(const float* output,
                                     std::size_t output_count,
                                     const LetterboxInfo& letterbox,
                                     OutputLayout layout = OutputLayout::ChannelsFirst);

float intersection_over_union(const Detection& a, const Detection& b);

}  // namespace fall_detection

#endif  // FALL_DETECTION_YOLOV8_H
