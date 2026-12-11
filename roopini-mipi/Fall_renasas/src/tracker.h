/***********************************************************************************************************************
* File Name    : tracker.h
* Description  : Lightweight IoU tracker with class/confidence smoothing.
***********************************************************************************************************************/
#ifndef FALL_DETECTION_TRACKER_H
#define FALL_DETECTION_TRACKER_H

#include <deque>
#include <map>
#include <vector>

#include "yolov8.h"

namespace fall_detection
{

struct TrackedDetection : public Detection
{
    int track_id = -1;
};

class StableTracker
{
public:
    std::vector<TrackedDetection> update(const std::vector<Detection>& detections);
    std::vector<TrackedDetection> coast() const;
    void reset();

private:
    struct Track
    {
        int id = -1;
        Detection box;
        int disappeared = 0;
        std::deque<int> class_history;
        std::deque<float> confidence_history;
    };

    void register_detection(const Detection& detection);
    std::vector<TrackedDetection> current_results() const;
    static void append_observation(Track& track, const Detection& detection);
    static void stable_observation(const Track& track, int& class_id, float& confidence);

    int next_track_id_ = 0;
    std::map<int, Track> tracks_;
};

}  // namespace fall_detection

#endif  // FALL_DETECTION_TRACKER_H
