/***********************************************************************************************************************
* File Name    : yolo.h
* Description  : YOLO letterbox preprocessing and detection postprocessing (supports generic models).
***********************************************************************************************************************/
#ifndef ANPR_YOLO_H
#define ANPR_YOLO_H

#include <vector>

#include <opencv2/core.hpp>

#include "define.h"

namespace anpr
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
/* BGR frame -> RGB, /255, planar float32 tensor */
LetterboxInfo preprocess_yolo(const cv::Mat& frame_bgr, float* input, const ModelConfig& config);

/* Decode YOLO's already-activated class scores, undo letterboxing, then run class-aware NMS. */
std::vector<Detection> decode_yolo(const float* output,
                                   std::size_t output_count,
                                   const LetterboxInfo& letterbox,
                                   const ModelConfig& config,
                                   OutputLayout layout = OutputLayout::ChannelsFirst);

float intersection_over_union(const Detection& a, const Detection& b);

}  // namespace anpr

#endif  // ANPR_YOLO_H
