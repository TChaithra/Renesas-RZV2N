/***********************************************************************************************************************
* File Name    : yolov8.cpp
* Description  : YOLOv8 processing adapted from the Fall reference implementation.
***********************************************************************************************************************/
#include "yolov8.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace fall_detection
{

LetterboxInfo preprocess_yolov8(const cv::Mat& frame_bgr, float* input)
{
    if (frame_bgr.empty() || input == nullptr)
    {
        throw std::invalid_argument("preprocess_yolov8 received an empty frame or null input");
    }

    LetterboxInfo info;
    info.source_width = frame_bgr.cols;
    info.source_height = frame_bgr.rows;
    info.scale = std::min(static_cast<float>(MODEL_INPUT_WIDTH) / frame_bgr.cols,
                          static_cast<float>(MODEL_INPUT_HEIGHT) / frame_bgr.rows);

    const int resized_width = std::max(1, static_cast<int>(frame_bgr.cols * info.scale));
    const int resized_height = std::max(1, static_cast<int>(frame_bgr.rows * info.scale));
    info.pad_x = (MODEL_INPUT_WIDTH - resized_width) / 2;
    info.pad_y = (MODEL_INPUT_HEIGHT - resized_height) / 2;

    cv::Mat resized;
    cv::resize(frame_bgr, resized, cv::Size(resized_width, resized_height), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat letterboxed(MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(letterboxed(cv::Rect(info.pad_x, info.pad_y, resized_width, resized_height)));

    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
    const int plane_size = MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT;
    for (int y = 0; y < MODEL_INPUT_HEIGHT; ++y)
    {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < MODEL_INPUT_WIDTH; ++x)
        {
            const int index = y * MODEL_INPUT_WIDTH + x;
            input[index] = row[x][0] / 255.0F;
            input[plane_size + index] = row[x][1] / 255.0F;
            input[2 * plane_size + index] = row[x][2] / 255.0F;
        }
    }
    return info;
}

float intersection_over_union(const Detection& a, const Detection& b)
{
    const float intersection_x1 = std::max(a.x1, b.x1);
    const float intersection_y1 = std::max(a.y1, b.y1);
    const float intersection_x2 = std::min(a.x2, b.x2);
    const float intersection_y2 = std::min(a.y2, b.y2);
    const float intersection_width = std::max(0.0F, intersection_x2 - intersection_x1);
    const float intersection_height = std::max(0.0F, intersection_y2 - intersection_y1);
    const float intersection_area = intersection_width * intersection_height;
    const float area_a = std::max(0.0F, a.x2 - a.x1) * std::max(0.0F, a.y2 - a.y1);
    const float area_b = std::max(0.0F, b.x2 - b.x1) * std::max(0.0F, b.y2 - b.y1);
    const float union_area = area_a + area_b - intersection_area;
    return union_area > 0.0F ? intersection_area / union_area : 0.0F;
}

static float output_value(const float* output, int prediction, int feature, OutputLayout layout)
{
    if (layout == OutputLayout::ChannelsFirst)
    {
        return output[static_cast<std::size_t>(feature) * OUTPUT_PREDICTIONS + prediction];
    }
    return output[static_cast<std::size_t>(prediction) * OUTPUT_FEATURES + feature];
}

std::vector<Detection> decode_yolov8(const float* output,
                                     std::size_t output_count,
                                     const LetterboxInfo& letterbox,
                                     OutputLayout layout)
{
    if (output == nullptr || output_count != OUTPUT_ELEMENTS || letterbox.scale <= 0.0F ||
        letterbox.source_width <= 0 || letterbox.source_height <= 0)
    {
        return {};
    }

    std::vector<Detection> candidates;
    candidates.reserve(128);

    for (int prediction = 0; prediction < OUTPUT_PREDICTIONS; ++prediction)
    {
        int class_id = 0;
        float confidence = output_value(output, prediction, 4, layout);
        for (int candidate_class = 1; candidate_class < NUM_CLASSES; ++candidate_class)
        {
            const float score = output_value(output, prediction, 4 + candidate_class, layout);
            if (score > confidence)
            {
                confidence = score;
                class_id = candidate_class;
            }
        }
        if (!std::isfinite(confidence) || confidence < CONFIDENCE_THRESHOLD)
        {
            continue;
        }

        float center_x = output_value(output, prediction, 0, layout);
        float center_y = output_value(output, prediction, 1, layout);
        float width = output_value(output, prediction, 2, layout);
        float height = output_value(output, prediction, 3, layout);
        if (!std::isfinite(center_x) || !std::isfinite(center_y) ||
            !std::isfinite(width) || !std::isfinite(height) || width <= 0.0F || height <= 0.0F)
        {
            continue;
        }

        /* Some export paths normalize xywh. The supplied model uses input-pixel coordinates. */
        if (std::max({std::fabs(center_x), std::fabs(center_y), std::fabs(width), std::fabs(height)}) <= 2.5F)
        {
            center_x *= MODEL_INPUT_WIDTH;
            center_y *= MODEL_INPUT_HEIGHT;
            width *= MODEL_INPUT_WIDTH;
            height *= MODEL_INPUT_HEIGHT;
        }

        center_x = (center_x - letterbox.pad_x) / letterbox.scale;
        center_y = (center_y - letterbox.pad_y) / letterbox.scale;
        width /= letterbox.scale;
        height /= letterbox.scale;

        Detection detection;
        detection.x1 = std::clamp(center_x - width * 0.5F, 0.0F,
                                  static_cast<float>(letterbox.source_width - 1));
        detection.y1 = std::clamp(center_y - height * 0.5F, 0.0F,
                                  static_cast<float>(letterbox.source_height - 1));
        detection.x2 = std::clamp(center_x + width * 0.5F, 0.0F,
                                  static_cast<float>(letterbox.source_width - 1));
        detection.y2 = std::clamp(center_y + height * 0.5F, 0.0F,
                                  static_cast<float>(letterbox.source_height - 1));
        detection.confidence = confidence;
        detection.class_id = class_id;

        const float box_area = (detection.x2 - detection.x1) * (detection.y2 - detection.y1);
        const float frame_area = static_cast<float>(letterbox.source_width * letterbox.source_height);
        const bool too_large = box_area > (frame_area * 0.45F);

        if (detection.x2 > detection.x1 && detection.y2 > detection.y1 && !too_large)
        {
            candidates.push_back(detection);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Detection& left, const Detection& right) {
        return left.confidence > right.confidence;
    });

    std::vector<Detection> kept;
    kept.reserve(std::min<std::size_t>(candidates.size(), MAX_DETECTIONS));
    for (const Detection& candidate : candidates)
    {
        bool suppressed = false;
        for (const Detection& selected : kept)
        {
            if (candidate.class_id == selected.class_id &&
                intersection_over_union(candidate, selected) > NMS_THRESHOLD)
            {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
        {
            kept.push_back(candidate);
            if (kept.size() >= MAX_DETECTIONS)
            {
                break;
            }
        }
    }
    return kept;
}

}  // namespace fall_detection
