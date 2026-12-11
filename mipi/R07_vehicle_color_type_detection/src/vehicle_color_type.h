/***********************************************************************************************************************
* File Name    : vehicle_color_type.h
* Version      : v1.00
* Description  : Vehicle type labels, filtering, and HSV color classification helpers for Renesas RZ/V DRP-AI sample.
***********************************************************************************************************************/

#ifndef VEHICLE_COLOR_TYPE_H
#define VEHICLE_COLOR_TYPE_H

#include "define.h"
#include "box.h"
#include <algorithm>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>

struct VehicleResult
{
    Box bbox;
    int32_t class_id;
    float prob;
    std::string type;
    std::string color;
    float color_conf;
};

inline const char* vehicle_type_name(int32_t class_id)
{
    static const char* names[NUM_CLASS] = {
        "ambulance", "auto", "bike", "bus", "car", "motorcycle",
        "tempo", "tractor", "traveller", "truck", "van"
    };
    if ((class_id < 0) || (class_id >= NUM_CLASS))
    {
        return "unknown";
    }
    return names[class_id];
}

inline uint32_t vehicle_box_color(int32_t class_id)
{
    switch (class_id)
    {
        case 3:  /* bus */
        case 9:  /* truck */
        case 10: /* van */
            return YELLOW_DATA;
        case 2:  /* bike */
        case 5:  /* motorcycle */
            return GREEN_DATA;
        default:
            return WHITE_DATA;
    }
}

inline int32_t refine_vehicle_class(int32_t class_id, float x1, float y1, float x2, float y2, float confidence)
{
    if ((class_id < 0) || (class_id >= NUM_CLASS))
    {
        return VEHICLE_CAR_CLASS_ID;
    }

    bool large_class = (class_id == 3) || (class_id == 6) || (class_id == 7) ||
                       (class_id == 8) || (class_id == 9) || (class_id == 10);
    if (!large_class)
    {
        return class_id;
    }

    float w = std::max(1.0f, x2 - x1);
    float h = std::max(1.0f, y2 - y1);
    float area_ratio = (w * h) / std::max(1.0f, (float)(VEHICLE_FRAME_WIDTH * VEHICLE_FRAME_HEIGHT));
    float aspect = w / h;

    if ((area_ratio < SMALL_LARGE_VEHICLE_AREA_RATIO) ||
        ((h < SMALL_LARGE_VEHICLE_HEIGHT) && (aspect < SMALL_LARGE_VEHICLE_ASPECT) &&
         (confidence < SMALL_LARGE_VEHICLE_CONF)))
    {
        return VEHICLE_CAR_CLASS_ID;
    }
    return class_id;
}

inline std::pair<std::string, float> classify_vehicle_colour(const cv::Mat& frame_bgr, float x1, float y1, float x2, float y2)
{
    if (frame_bgr.empty())
    {
        return {"unknown", 0.0f};
    }

    int fx1 = std::max(0, std::min((int)x1, frame_bgr.cols - 1));
    int fy1 = std::max(0, std::min((int)y1, frame_bgr.rows - 1));
    int fx2 = std::max(0, std::min((int)x2, frame_bgr.cols));
    int fy2 = std::max(0, std::min((int)y2, frame_bgr.rows));
    if ((fx2 <= fx1) || (fy2 <= fy1))
    {
        return {"unknown", 0.0f};
    }

    cv::Mat roi = frame_bgr(cv::Rect(fx1, fy1, fx2 - fx1, fy2 - fy1));
    if (roi.empty())
    {
        return {"unknown", 0.0f};
    }

    int margin_x = roi.cols / 5;
    int margin_y = roi.rows / 5;
    cv::Rect center_rect(margin_x, margin_y,
                         std::max(1, roi.cols - (2 * margin_x)),
                         std::max(1, roi.rows - (2 * margin_y)));
    cv::Mat center = roi(center_rect);

    cv::Mat hsv;
    cv::cvtColor(center, hsv, cv::COLOR_BGR2HSV);

    std::vector<cv::Mat> channels;
    cv::split(hsv, channels);
    cv::Mat h = channels[0];
    cv::Mat s = channels[1];
    cv::Mat v = channels[2];

    double mean_s = cv::mean(s)[0];
    double mean_v = cv::mean(v)[0];
    if (mean_v < 45.0)
    {
        return {"black", 0.85f};
    }
    if (mean_s < 35.0)
    {
        if (mean_v > 205.0) return {"white", 0.80f};
        if (mean_v > 135.0) return {"silver", 0.70f};
        return {"grey", 0.70f};
    }

    cv::Mat colourful = (s > 45) & (v > 50);
    if (cv::countNonZero(colourful) <= 0)
    {
        return {"grey", 0.50f};
    }

    cv::Scalar mean_h_scalar = cv::mean(h, colourful);
    float hue = (float)mean_h_scalar[0];
    if ((hue < 10.0f) || (hue >= 170.0f)) return {"red", 0.75f};
    if (hue < 23.0f) return {"orange", 0.72f};
    if (hue < 38.0f) return {"yellow", 0.72f};
    if (hue < 85.0f) return {"green", 0.72f};
    if (hue < 135.0f) return {"blue", 0.72f};
    return {"red", 0.60f};
}

#endif /* VEHICLE_COLOR_TYPE_H */
