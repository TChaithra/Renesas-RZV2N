/***********************************************************************************************************************
* File Name    : tracker.cpp
* Description  : StableTracker ported from anpr-main/main.py.
***********************************************************************************************************************/
#include "tracker.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>

namespace anpr
{

void StableTracker::append_observation(Track& track, const Detection& detection)
{
    track.box = detection;
    track.disappeared = 0;
    track.class_history.push_back(detection.class_id);
    track.confidence_history.push_back(detection.confidence);
    while (track.class_history.size() > TRACK_SMOOTHING_FRAMES)
    {
        track.class_history.pop_front();
        track.confidence_history.pop_front();
    }
}

void StableTracker::register_detection(const Detection& detection)
{
    Track track;
    track.id = next_track_id_++;
    append_observation(track, detection);
    tracks_.emplace(track.id, std::move(track));
}

void StableTracker::stable_observation(const Track& track, int& class_id, float& confidence)
{
    std::array<float, VEHICLE_LABEL_COUNT> weights{};
    std::array<float, VEHICLE_LABEL_COUNT> confidence_sums{};
    std::array<int, VEHICLE_LABEL_COUNT> confidence_counts{};
    for (std::size_t index = 0; index < track.class_history.size(); ++index)
    {
        const int observed_class = track.class_history[index];
        if (observed_class < 0 || observed_class >= static_cast<int>(weights.size()))
        {
            continue;
        }
        const float observed_confidence = track.confidence_history[index];
        weights[observed_class] += observed_confidence;
        confidence_sums[observed_class] += observed_confidence;
        confidence_counts[observed_class]++;
    }
    class_id = static_cast<int>(std::distance(weights.begin(), std::max_element(weights.begin(), weights.end())));
    confidence = confidence_counts[class_id] > 0
        ? confidence_sums[class_id] / confidence_counts[class_id]
        : 0.0F;
}

std::vector<TrackedDetection> StableTracker::current_results() const
{
    std::vector<TrackedDetection> results;
    for (const auto& entry : tracks_)
    {
        const Track& track = entry.second;
        if (track.disappeared != 0)
        {
            continue;
        }
        TrackedDetection result;
        static_cast<Detection&>(result) = track.box;
        result.track_id = track.id;
        stable_observation(track, result.class_id, result.confidence);
        results.push_back(result);
    }
    return results;
}

std::vector<TrackedDetection> StableTracker::update(const std::vector<Detection>& detections)
{
    if (detections.empty())
    {
        for (auto iterator = tracks_.begin(); iterator != tracks_.end();)
        {
            iterator->second.disappeared++;
            if (iterator->second.disappeared > TRACK_MAX_DISAPPEARED)
            {
                iterator = tracks_.erase(iterator);
            }
            else
            {
                ++iterator;
            }
        }
        return current_results();
    }

    if (tracks_.empty())
    {
        for (const Detection& detection : detections)
        {
            register_detection(detection);
        }
        return current_results();
    }

    struct Match
    {
        float iou;
        int track_id;
        std::size_t detection_index;
    };
    std::vector<Match> matches;
    for (const auto& entry : tracks_)
    {
        for (std::size_t detection_index = 0; detection_index < detections.size(); ++detection_index)
        {
            const float iou = intersection_over_union(entry.second.box, detections[detection_index]);
            if (iou > TRACK_MATCH_IOU)
            {
                matches.push_back({iou, entry.first, detection_index});
            }
        }
    }
    std::sort(matches.begin(), matches.end(), [](const Match& left, const Match& right) {
        return left.iou > right.iou;
    });

    std::set<int> matched_tracks;
    std::set<std::size_t> matched_detections;
    for (const Match& match : matches)
    {
        if (matched_tracks.count(match.track_id) != 0 ||
            matched_detections.count(match.detection_index) != 0)
        {
            continue;
        }
        append_observation(tracks_.at(match.track_id), detections[match.detection_index]);
        matched_tracks.insert(match.track_id);
        matched_detections.insert(match.detection_index);
    }

    for (auto iterator = tracks_.begin(); iterator != tracks_.end();)
    {
        if (matched_tracks.count(iterator->first) == 0)
        {
            iterator->second.disappeared++;
        }
        if (iterator->second.disappeared > TRACK_MAX_DISAPPEARED)
        {
            iterator = tracks_.erase(iterator);
        }
        else
        {
            ++iterator;
        }
    }
    for (std::size_t detection_index = 0; detection_index < detections.size(); ++detection_index)
    {
        if (matched_detections.count(detection_index) == 0)
        {
            register_detection(detections[detection_index]);
        }
    }
    return current_results();
}

std::vector<TrackedDetection> StableTracker::coast() const
{
    return current_results();
}

void StableTracker::reset()
{
    tracks_.clear();
    next_track_id_ = 0;
}

}  // namespace anpr
