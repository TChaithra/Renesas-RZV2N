/***********************************************************************************************************************
* File Name    : counting_line.h
* Version      : v1.00
* Description  : Line-crossing people counting helpers for Renesas RZ/V DRP-AI sample.
***********************************************************************************************************************/

#ifndef COUNTING_LINE_H
#define COUNTING_LINE_H

#include "define.h"
#include <algorithm>
#include <cmath>
#include <vector>

struct CountedPerson
{
    int32_t track_id;
    float x1;
    float y1;
    float x2;
    float y2;
    float prob;
    int32_t hit_streak;
};

enum class CrossingDirection
{
    None,
    In,
    Out
};

inline float counting_iou(const CountedPerson& a, const CountedPerson& b)
{
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    if ((ix2 <= ix1) || (iy2 <= iy1)) return 0.0f;

    float inter = (ix2 - ix1) * (iy2 - iy1);
    float area_a = std::max(1.0f, (a.x2 - a.x1) * (a.y2 - a.y1));
    float area_b = std::max(1.0f, (b.x2 - b.x1) * (b.y2 - b.y1));
    return inter / std::max(1.0e-6f, area_a + area_b - inter);
}

inline float containment_frac(const CountedPerson& a, const CountedPerson& b)
{
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    if ((ix2 <= ix1) || (iy2 <= iy1)) return 0.0f;

    float inter = (ix2 - ix1) * (iy2 - iy1);
    float area_a = std::max(1.0f, (a.x2 - a.x1) * (a.y2 - a.y1));
    float area_b = std::max(1.0f, (b.x2 - b.x1) * (b.y2 - b.y1));
    return inter / std::max(1.0f, std::min(area_a, area_b));
}

inline void deduplicate_counted_tracks(std::vector<CountedPerson>& persons)
{
    if (persons.size() <= 1) return;

    std::sort(persons.begin(), persons.end(), [](const CountedPerson& a, const CountedPerson& b) {
        float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
        float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
        return area_a > area_b;
    });

    std::vector<CountedPerson> filtered;
    for (const auto& person : persons)
    {
        bool duplicate = false;
        for (const auto& kept : filtered)
        {
            if ((counting_iou(person, kept) >= SAME_PERSON_IOU) ||
                (containment_frac(person, kept) >= SAME_PERSON_CONTAINMENT))
            {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
        {
            filtered.push_back(person);
        }
    }
    persons.swap(filtered);
}

inline float line_side(float px, float py, float x1, float y1, float x2, float y2)
{
    return ((x2 - x1) * (py - y1)) - ((y2 - y1) * (px - x1));
}

inline CrossingDirection crossing_direction(float previous_side, float current_side)
{
    if ((std::fabs(previous_side) < COUNTING_LINE_DEADBAND_PX) ||
        (std::fabs(current_side) < COUNTING_LINE_DEADBAND_PX))
    {
        return CrossingDirection::None;
    }
    if ((previous_side < 0.0f) && (current_side > 0.0f))
    {
        return CrossingDirection::In;
    }
    if ((previous_side > 0.0f) && (current_side < 0.0f))
    {
        return CrossingDirection::Out;
    }
    return CrossingDirection::None;
}

#endif /* COUNTING_LINE_H */
