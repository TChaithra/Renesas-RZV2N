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
            if (occupancy_iou(person, kept) >= iou_threshold)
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

#endif /* OCCUPANCY_H */
