/***********************************************************************************************************************
* File Name    : yolo.cpp
* Description  : YOLO processing adapted from the ANPR reference implementation.
***********************************************************************************************************************/
#include "yolo.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace anpr
{

LetterboxInfo preprocess_yolo(const cv::Mat& frame_bgr, float* input, const ModelConfig& config)
{
    if (frame_bgr.empty() || input == nullptr)
    {
        throw std::invalid_argument("preprocess_yolo received an empty frame or null input");
    }

    LetterboxInfo info;
    info.source_width = frame_bgr.cols;
    info.source_height = frame_bgr.rows;
    info.scale = std::min(static_cast<float>(config.input_width) / frame_bgr.cols,
                          static_cast<float>(config.input_height) / frame_bgr.rows);

    const int resized_width = std::max(1, static_cast<int>(frame_bgr.cols * info.scale));
    const int resized_height = std::max(1, static_cast<int>(frame_bgr.rows * info.scale));
    info.pad_x = (config.input_width - resized_width) / 2;
    info.pad_y = (config.input_height - resized_height) / 2;

    cv::Mat resized;
    cv::resize(frame_bgr, resized, cv::Size(resized_width, resized_height), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat letterboxed(config.input_height, config.input_width, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(letterboxed(cv::Rect(info.pad_x, info.pad_y, resized_width, resized_height)));

    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
    const int plane_size = config.input_width * config.input_height;
    for (int y = 0; y < config.input_height; ++y)
    {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < config.input_width; ++x)
        {
            const int index = y * config.input_width + x;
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

static float output_value(const float* output, int prediction, int feature, OutputLayout layout, const ModelConfig& config)
{
    if (layout == OutputLayout::ChannelsFirst)
    {
        return output[static_cast<std::size_t>(feature) * config.output_predictions + prediction];
    }
    return output[static_cast<std::size_t>(prediction) * config.output_features + feature];
}

std::vector<Detection> decode_yolo(const float* output,
                                   std::size_t output_count,
                                   const LetterboxInfo& letterbox,
                                   const ModelConfig& config,
                                   OutputLayout layout)
{
    if (output == nullptr || output_count != static_cast<std::size_t>(config.output_features * config.output_predictions) || letterbox.scale <= 0.0F ||
        letterbox.source_width <= 0 || letterbox.source_height <= 0)
    {
        return {};
    }

    std::vector<Detection> candidates;
    candidates.reserve(128);

    for (int prediction = 0; prediction < config.output_predictions; ++prediction)
    {
        if (config.output_features == 6) {
            float x1 = output_value(output, prediction, 0, layout, config);
            float y1 = output_value(output, prediction, 1, layout, config);
            float x2 = output_value(output, prediction, 2, layout, config);
            float y2 = output_value(output, prediction, 3, layout, config);
            float confidence = output_value(output, prediction, 4, layout, config);
            int class_id = static_cast<int>(output_value(output, prediction, 5, layout, config));

            if (!std::isfinite(confidence) || confidence < config.confidence_threshold) continue;

            x1 = (x1 - letterbox.pad_x) / letterbox.scale;
            y1 = (y1 - letterbox.pad_y) / letterbox.scale;
            x2 = (x2 - letterbox.pad_x) / letterbox.scale;
            y2 = (y2 - letterbox.pad_y) / letterbox.scale;

            Detection detection;
            detection.x1 = std::clamp(x1, 0.0F, static_cast<float>(letterbox.source_width - 1));
            detection.y1 = std::clamp(y1, 0.0F, static_cast<float>(letterbox.source_height - 1));
            detection.x2 = std::clamp(x2, 0.0F, static_cast<float>(letterbox.source_width - 1));
            detection.y2 = std::clamp(y2, 0.0F, static_cast<float>(letterbox.source_height - 1));
            detection.confidence = confidence;
            detection.class_id = class_id;

            if (detection.x2 > detection.x1 && detection.y2 > detection.y1) {
                candidates.push_back(detection);
            }
            continue;
        }

        int class_id = 0;
        float confidence = output_value(output, prediction, 4, layout, config);
        for (int candidate_class = 1; candidate_class < config.num_classes; ++candidate_class)
        {
            const float score = output_value(output, prediction, 4 + candidate_class, layout, config);
            if (score > confidence)
            {
                confidence = score;
                class_id = candidate_class;
            }
        }
        if (!std::isfinite(confidence) || confidence < config.confidence_threshold)
        {
            continue;
        }

        float center_x = output_value(output, prediction, 0, layout, config);
        float center_y = output_value(output, prediction, 1, layout, config);
        float width = output_value(output, prediction, 2, layout, config);
        float height = output_value(output, prediction, 3, layout, config);
        if (!std::isfinite(center_x) || !std::isfinite(center_y) ||
            !std::isfinite(width) || !std::isfinite(height) || width <= 0.0F || height <= 0.0F)
        {
            continue;
        }

        /* Some export paths normalize xywh. The supplied model uses input-pixel coordinates. */
        if (std::max({std::fabs(center_x), std::fabs(center_y), std::fabs(width), std::fabs(height)}) <= 2.5F)
        {
            center_x *= config.input_width;
            center_y *= config.input_height;
            width *= config.input_width;
            height *= config.input_height;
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
        if (detection.x2 > detection.x1 && detection.y2 > detection.y1)
        {
            candidates.push_back(detection);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Detection& left, const Detection& right) {
        return left.confidence > right.confidence;
    });

    std::vector<Detection> kept;
    kept.reserve(std::min<std::size_t>(candidates.size(), config.max_detections));
    for (const Detection& candidate : candidates)
    {
        bool suppressed = false;
        for (const Detection& selected : kept)
        {
            if (candidate.class_id == selected.class_id &&
                intersection_over_union(candidate, selected) > config.nms_threshold)
            {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
        {
            kept.push_back(candidate);
            if (kept.size() >= static_cast<std::size_t>(config.max_detections))
            {
                break;
            }
        }
    }
    return kept;
}

}  // namespace anpr
