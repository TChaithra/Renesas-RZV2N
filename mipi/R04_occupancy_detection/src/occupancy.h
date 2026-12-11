/***********************************************************************************************************************
* File Name    : occupancy.h
* Version      : v1.00
* Description  : Occupancy detection helpers for Renesas RZ/V DRP-AI sample.
***********************************************************************************************************************/

#ifndef OCCUPANCY_H
#define OCCUPANCY_H

#include "define.h"
#include <algorithm>
#include <string>
#include <vector>

struct OccupancyPerson
{
    int32_t track_id;
    float x1;
    float y1;
    float x2;
    float y2;
    float prob;
};

enum class OccupancyLevel
{
    Vacant,
    Occupied,
    NearCapacity,
    OverCapacity
};

struct OccupancyAnalysis
{
    uint32_t person_count;
    uint32_t capacity;
    float occupancy_pct;
    OccupancyLevel level;

    OccupancyAnalysis()
        : person_count(0),
          capacity(OCCUPANCY_CAPACITY),
          occupancy_pct(0.0f),
          level(OccupancyLevel::Vacant)
    {
    }
};

inline const char* occupancy_level_name(OccupancyLevel level)
{
    switch (level)
    {
        case OccupancyLevel::OverCapacity: return "OVER CAPACITY";
        case OccupancyLevel::NearCapacity: return "NEAR CAPACITY";
        case OccupancyLevel::Occupied: return "OCCUPIED";
        default: return "VACANT";
    }
}

inline uint32_t occupancy_level_color(OccupancyLevel level)
{
    switch (level)
    {
        case OccupancyLevel::OverCapacity: return RED_DATA;
        case OccupancyLevel::NearCapacity: return YELLOW_DATA;
        case OccupancyLevel::Occupied: return GREEN_DATA;
        default: return WHITE_DATA;
    }
}

inline float occupancy_iou(const OccupancyPerson& a, const OccupancyPerson& b)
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

inline float occupancy_containment(const OccupancyPerson& a, const OccupancyPerson& b)
{
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    if ((ix2 <= ix1) || (iy2 <= iy1)) return 0.0f;

    float inter = (ix2 - ix1) * (iy2 - iy1);
    float area_a = std::max(1.0f, (a.x2 - a.x1) * (a.y2 - a.y1));
    float area_b = std::max(1.0f, (b.x2 - b.x1) * (b.y2 - b.y1));
    return inter / std::max(1.0e-6f, std::min(area_a, area_b));
}

inline std::vector<cv::Point> occupancy_zone_points()
{
    std::vector<cv::Point> points;
    points.reserve(OCCUPANCY_ZONE_POINT_COUNT);
    for (size_t i = 0; i < OCCUPANCY_ZONE_POINT_COUNT; i++)
    {
        int x = (int)std::round(OCCUPANCY_ZONE_NORM[i][0] * OCCUPANCY_FRAME_WIDTH);
        int y = (int)std::round(OCCUPANCY_ZONE_NORM[i][1] * OCCUPANCY_FRAME_HEIGHT);
        points.emplace_back(
            std::max(0, std::min(x, OCCUPANCY_FRAME_WIDTH - 1)),
            std::max(0, std::min(y, OCCUPANCY_FRAME_HEIGHT - 1)));
    }
    return points;
}

/* Match the NXP mask implementation: count the fraction of a person's box
 * covered by the monitored polygon, rather than testing only its centre.
 */
inline float occupancy_zone_overlap_fraction(const OccupancyPerson& person)
{
    int x1 = std::max(0, std::min((int)std::floor(person.x1), OCCUPANCY_FRAME_WIDTH - 1));
    int y1 = std::max(0, std::min((int)std::floor(person.y1), OCCUPANCY_FRAME_HEIGHT - 1));
    int x2 = std::max(0, std::min((int)std::ceil(person.x2), OCCUPANCY_FRAME_WIDTH));
    int y2 = std::max(0, std::min((int)std::ceil(person.y2), OCCUPANCY_FRAME_HEIGHT));
    if ((x2 <= x1) || (y2 <= y1)) return 0.0f;

    static const cv::Mat zone_mask = []() {
        cv::Mat mask = cv::Mat::zeros(OCCUPANCY_FRAME_HEIGHT, OCCUPANCY_FRAME_WIDTH, CV_8UC1);
        std::vector<std::vector<cv::Point>> polygons = { occupancy_zone_points() };
        cv::fillPoly(mask, polygons, cv::Scalar(1));
        return mask;
    }();

    float overlap = (float)cv::countNonZero(zone_mask(cv::Rect(x1, y1, x2 - x1, y2 - y1)));
    float box_area = std::max(1.0f, (person.x2 - person.x1) * (person.y2 - person.y1));
    return overlap / box_area;
}

inline void deduplicate_occupancy_tracks(std::vector<OccupancyPerson>& persons, float iou_threshold)
{
    if (persons.size() <= 1) return;

    std::sort(persons.begin(), persons.end(), [](const OccupancyPerson& a, const OccupancyPerson& b) {
        float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
        float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
        return area_a > area_b;
    });

    std::vector<OccupancyPerson> filtered;
    for (const auto& person : persons)
    {
        bool duplicate = false;
        for (const auto& kept : filtered)
        {
            if ((occupancy_iou(person, kept) > iou_threshold) ||
                (occupancy_containment(person, kept) > SAME_PERSON_CONTAINMENT))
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

inline OccupancyAnalysis analyze_occupancy(const std::vector<OccupancyPerson>& persons)
{
    OccupancyAnalysis analysis;
    analysis.person_count = persons.size();
    analysis.capacity = OCCUPANCY_CAPACITY;
    analysis.occupancy_pct = (OCCUPANCY_CAPACITY > 0)
        ? ((float)analysis.person_count * 100.0f / (float)OCCUPANCY_CAPACITY)
        : 0.0f;

    if (analysis.person_count == 0)
    {
        analysis.level = OccupancyLevel::Vacant;
    }
    else if (analysis.person_count > OCCUPANCY_CAPACITY)
    {
        analysis.level = OccupancyLevel::OverCapacity;
    }
    else if (analysis.occupancy_pct >= OCCUPANCY_NEAR_CAPACITY_PCT)
    {
        analysis.level = OccupancyLevel::NearCapacity;
    }
    else
    {
        analysis.level = OccupancyLevel::Occupied;
    }

    return analysis;
}

inline OccupancyAnalysis analyze_occupancy_count(uint32_t person_count)
{
    std::vector<OccupancyPerson> placeholder(person_count);
    return analyze_occupancy(placeholder);
}

#endif /* OCCUPANCY_H */
