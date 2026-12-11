/***********************************************************************************************************************
* File Name    : intrusion_zone.h
* Version      : v1.00
* Description  : Zone overlap + deduplication helpers for Human Intrusion Detection
*                Adapted from the iMX8MP Python version (test-intrusion-v1.py)
*                to run in C++ with DRP-AI on Renesas RZ/V boards.
***********************************************************************************************************************/

#ifndef INTRUSION_ZONE_H
#define INTRUSION_ZONE_H

#include "define.h"
#include "box.h"
#include <vector>
#include <string>

/*
 * Structure to hold one confirmed person detection with zone status
 */
struct PersonDetection
{
    int32_t  track_id;          /* Kalman tracker ID (-1 if not tracked) */
    float    x1, y1, x2, y2;   /* Bounding box in DRP-AI input pixels */
    float    prob;              /* Detection confidence */
    bool     in_zone;           /* True if overlap >= ZONE_OVERLAP_FRAC */
    float    zone_overlap;      /* Fraction of box area overlapping zone */
};

/*
 * Returns the fraction of [box] area that overlaps the zone rectangle.
 * Range: [0.0, 1.0]
 */
inline float box_zone_overlap_frac(
    float bx1, float by1, float bx2, float by2,
    float zx1, float zy1, float zx2, float zy2)
{
    float ix1 = (bx1 > zx1) ? bx1 : zx1;
    float iy1 = (by1 > zy1) ? by1 : zy1;
    float ix2 = (bx2 < zx2) ? bx2 : zx2;
    float iy2 = (by2 < zy2) ? by2 : zy2;

    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;

    float inter    = (ix2 - ix1) * (iy2 - iy1);
    float box_area = (bx2 - bx1) * (by2 - by1);
    if (box_area < 1.0f) box_area = 1.0f;

    return inter / box_area;
}

/*
 * Returns IoU of two bounding boxes (x1,y1,x2,y2 format)
 */
inline float compute_iou(
    float ax1, float ay1, float ax2, float ay2,
    float bx1, float by1, float bx2, float by2)
{
    float ix1 = (ax1 > bx1) ? ax1 : bx1;
    float iy1 = (ay1 > by1) ? ay1 : by1;
    float ix2 = (ax2 < bx2) ? ax2 : bx2;
    float iy2 = (ay2 < by2) ? ay2 : by2;

    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;

    float inter  = (ix2 - ix1) * (iy2 - iy1);
    float area_a = (ax2 - ax1) * (ay2 - ay1);
    float area_b = (bx2 - bx1) * (by2 - by1);
    float uni    = area_a + area_b - inter;

    if (uni < 1e-6f) return 0.0f;
    return inter / uni;
}

/*
 * Deduplicates zone intruder list by suppressing boxes with IoU > threshold.
 * Keeps the box with larger area (more complete person view).
 * Mirrors the Python _deduplicate_zone_tracks() in test-intrusion-v1.py
 */
inline void deduplicate_zone_detections(
    std::vector<PersonDetection>& zone_dets,
    float iou_threshold = 0.30f)
{
    if (zone_dets.size() <= 1) return;

    size_t n = zone_dets.size();
    std::vector<bool> suppressed(n, false);

    for (size_t i = 0; i < n; i++)
    {
        if (suppressed[i]) continue;
        float area_i = (zone_dets[i].x2 - zone_dets[i].x1) *
                       (zone_dets[i].y2 - zone_dets[i].y1);

        for (size_t j = i + 1; j < n; j++)
        {
            if (suppressed[j]) continue;
            float area_j = (zone_dets[j].x2 - zone_dets[j].x1) *
                           (zone_dets[j].y2 - zone_dets[j].y1);

            float iou = compute_iou(
                zone_dets[i].x1, zone_dets[i].y1,
                zone_dets[i].x2, zone_dets[i].y2,
                zone_dets[j].x1, zone_dets[j].y1,
                zone_dets[j].x2, zone_dets[j].y2);

            if (iou > iou_threshold)
            {
                /* Suppress the smaller-area box */
                if (area_i >= area_j)
                    suppressed[j] = true;
                else
                {
                    suppressed[i] = true;
                    break;
                }
            }
        }
    }

    /* Rebuild without suppressed entries */
    std::vector<PersonDetection> filtered;
    for (size_t i = 0; i < n; i++)
    {
        if (!suppressed[i])
            filtered.push_back(zone_dets[i]);
    }
    zone_dets = filtered;
}

#endif /* INTRUSION_ZONE_H */
