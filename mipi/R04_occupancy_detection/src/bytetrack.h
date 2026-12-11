/***********************************************************************************************************************
* File Name    : bytetrack.h
* Description  : Lightweight ByteTrack-style tracker for Renesas person detection.
***********************************************************************************************************************/

#ifndef BYTETRACK_H
#define BYTETRACK_H

#include "define.h"
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

struct DetectionWithScore
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

struct TrackResult
{
    int32_t id;
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

class KalmanTrack
{
public:
    KalmanTrack(const DetectionWithScore& det, int32_t track_id)
        : id(track_id), age(0), hits(1), hit_streak(1), time_since_update(0), score(det.score)
    {
        kf.init(7, 4, 0, CV_32F);
        kf.transitionMatrix = (cv::Mat_<float>(7, 7) <<
            1,0,0,0,1,0,0,
            0,1,0,0,0,1,0,
            0,0,1,0,0,0,1,
            0,0,0,1,0,0,0,
            0,0,0,0,1,0,0,
            0,0,0,0,0,1,0,
            0,0,0,0,0,0,1);
        kf.measurementMatrix = cv::Mat::zeros(4, 7, CV_32F);
        kf.measurementMatrix.at<float>(0, 0) = 1.0f;
        kf.measurementMatrix.at<float>(1, 1) = 1.0f;
        kf.measurementMatrix.at<float>(2, 2) = 1.0f;
        kf.measurementMatrix.at<float>(3, 3) = 1.0f;

        cv::setIdentity(kf.measurementNoiseCov, cv::Scalar::all(1.0f));
        kf.measurementNoiseCov.at<float>(2, 2) = 10.0f;
        kf.measurementNoiseCov.at<float>(3, 3) = 10.0f;
        cv::setIdentity(kf.errorCovPost, cv::Scalar::all(10.0f));
        kf.errorCovPost.at<float>(4, 4) = 1000.0f;
        kf.errorCovPost.at<float>(5, 5) = 1000.0f;
        kf.errorCovPost.at<float>(6, 6) = 1000.0f;
        cv::setIdentity(kf.processNoiseCov, cv::Scalar::all(1.0f));
        kf.processNoiseCov.at<float>(4, 4) = 0.001f;
        kf.processNoiseCov.at<float>(5, 5) = 0.001f;
        kf.processNoiseCov.at<float>(6, 6) = 0.00001f;

        kf.statePost = bbox_to_state(det);
        bbox = det;
    }

    DetectionWithScore predict()
    {
        if (time_since_update > 0)
        {
            hit_streak = 0;
        }
        time_since_update++;
        age++;
        cv::Mat pred = kf.predict();
        bbox = state_to_bbox(pred, score);
        return bbox;
    }

    void update(const DetectionWithScore& det)
    {
        time_since_update = 0;
        hits++;
        hit_streak++;
        score = det.score;
        cv::Mat measurement = bbox_to_measurement(det);
        cv::Mat corrected = kf.correct(measurement);
        bbox = state_to_bbox(corrected, score);
    }

    TrackResult result() const
    {
        return {id, bbox.x1, bbox.y1, bbox.x2, bbox.y2, score};
    }

    int32_t id;
    int32_t age;
    int32_t hits;
    int32_t hit_streak;
    int32_t time_since_update;
    float score;
    DetectionWithScore bbox;

private:
    cv::KalmanFilter kf;

    static cv::Mat bbox_to_state(const DetectionWithScore& det)
    {
        float w = std::max(det.x2 - det.x1, 1.0f);
        float h = std::max(det.y2 - det.y1, 1.0f);
        float cx = det.x1 + (w / 2.0f);
        float cy = det.y1 + (h / 2.0f);
        float area = w * h;
        float ratio = w / h;
        return (cv::Mat_<float>(7, 1) << cx, cy, area, ratio, 0, 0, 0);
    }

    static cv::Mat bbox_to_measurement(const DetectionWithScore& det)
    {
        float w = std::max(det.x2 - det.x1, 1.0f);
        float h = std::max(det.y2 - det.y1, 1.0f);
        float cx = det.x1 + (w / 2.0f);
        float cy = det.y1 + (h / 2.0f);
        float area = w * h;
        float ratio = w / h;
        return (cv::Mat_<float>(4, 1) << cx, cy, area, ratio);
    }

    static DetectionWithScore state_to_bbox(const cv::Mat& state, float det_score)
    {
        float cx = state.at<float>(0);
        float cy = state.at<float>(1);
        float area = std::max(state.at<float>(2), 1.0f);
        float ratio = std::max(state.at<float>(3), 0.1f);
        float w = std::sqrt(area * ratio);
        float h = area / std::max(w, 1.0f);
        return {cx - (w / 2.0f), cy - (h / 2.0f), cx + (w / 2.0f), cy + (h / 2.0f), det_score};
    }
};

class ByteTracker
{
public:
    ByteTracker()
        : next_id(0), frame_count(0)
    {
    }

    std::vector<TrackResult> update(const std::vector<DetectionWithScore>& detections)
    {
        frame_count++;
        std::vector<DetectionWithScore> predictions;
        predictions.reserve(tracks.size());
        for (size_t i = 0; i < tracks.size(); i++)
        {
            predictions.push_back(tracks[i].predict());
        }

        std::vector<int32_t> unmatched_tracks;
        std::vector<int32_t> unmatched_high;
        std::vector<DetectionWithScore> high_dets;
        std::vector<DetectionWithScore> low_dets;

        for (size_t i = 0; i < detections.size(); i++)
        {
            if (detections[i].score >= CONF_THRESHOLD_HIGH)
            {
                high_dets.push_back(detections[i]);
            }
            else if (detections[i].score >= CONF_THRESHOLD_LOW)
            {
                low_dets.push_back(detections[i]);
            }
        }

        for (size_t i = 0; i < tracks.size(); i++)
        {
            unmatched_tracks.push_back((int32_t)i);
        }
        for (size_t i = 0; i < high_dets.size(); i++)
        {
            unmatched_high.push_back((int32_t)i);
        }

        associate(high_dets, predictions, unmatched_tracks, unmatched_high);
        std::vector<int32_t> unmatched_low;
        for (size_t i = 0; i < low_dets.size(); i++)
        {
            unmatched_low.push_back((int32_t)i);
        }
        associate(low_dets, predictions, unmatched_tracks, unmatched_low);

        for (size_t i = 0; i < unmatched_high.size(); i++)
        {
            tracks.push_back(KalmanTrack(high_dets[unmatched_high[i]], next_id++));
        }

        tracks.erase(
            std::remove_if(tracks.begin(), tracks.end(),
                [](const KalmanTrack& track) { return track.time_since_update > BT_MAX_AGE; }),
            tracks.end());

        std::vector<TrackResult> results;
        for (size_t i = 0; i < tracks.size(); i++)
        {
            if ((tracks[i].hits >= BT_MIN_HITS) &&
                (tracks[i].time_since_update <= GHOST_MAX_AGE))
            {
                results.push_back(tracks[i].result());
            }
        }
        return results;
    }

private:
    int32_t next_id;
    int32_t frame_count;
    std::vector<KalmanTrack> tracks;

    void associate(
        const std::vector<DetectionWithScore>& detections,
        const std::vector<DetectionWithScore>& predictions,
        std::vector<int32_t>& unmatched_tracks,
        std::vector<int32_t>& unmatched_detections)
    {
        while (!unmatched_tracks.empty() && !unmatched_detections.empty())
        {
            float best_cost = MATCH_MAX_COST;
            int32_t best_track_pos = -1;
            int32_t best_det_pos = -1;

            for (size_t ti = 0; ti < unmatched_tracks.size(); ti++)
            {
                for (size_t di = 0; di < unmatched_detections.size(); di++)
                {
                    float cost = compute_match_cost(
                        detections[unmatched_detections[di]], predictions[unmatched_tracks[ti]]);
                    if (cost < best_cost)
                    {
                        best_cost = cost;
                        best_track_pos = (int32_t)ti;
                        best_det_pos = (int32_t)di;
                    }
                }
            }

            if (best_track_pos < 0 || best_det_pos < 0)
            {
                break;
            }

            int32_t track_index = unmatched_tracks[best_track_pos];
            int32_t det_index = unmatched_detections[best_det_pos];
            tracks[track_index].update(detections[det_index]);
            unmatched_tracks.erase(unmatched_tracks.begin() + best_track_pos);
            unmatched_detections.erase(unmatched_detections.begin() + best_det_pos);
        }
    }

    static float compute_iou(const DetectionWithScore& a, const DetectionWithScore& b)
    {
        float ix1 = std::max(a.x1, b.x1);
        float iy1 = std::max(a.y1, b.y1);
        float ix2 = std::min(a.x2, b.x2);
        float iy2 = std::min(a.y2, b.y2);
        if (ix2 <= ix1 || iy2 <= iy1)
        {
            return 0.0f;
        }
        float inter = (ix2 - ix1) * (iy2 - iy1);
        float area_a = std::max((a.x2 - a.x1) * (a.y2 - a.y1), 1.0f);
        float area_b = std::max((b.x2 - b.x1) * (b.y2 - b.y1), 1.0f);
        return inter / (area_a + area_b - inter + 1e-6f);
    }

    /* NXP v8 association cost: IoU is primary and centre distance provides a
     * fallback when a person moves far enough that consecutive boxes no
     * longer overlap. Lower cost is better.
     */
    static float compute_match_cost(const DetectionWithScore& detection,
                                    const DetectionWithScore& prediction)
    {
        float iou = compute_iou(detection, prediction);
        float det_cx = (detection.x1 + detection.x2) * 0.5f;
        float det_cy = (detection.y1 + detection.y2) * 0.5f;
        float pred_cx = (prediction.x1 + prediction.x2) * 0.5f;
        float pred_cy = (prediction.y1 + prediction.y2) * 0.5f;
        float dx = det_cx - pred_cx;
        float dy = det_cy - pred_cy;
        float centre_cost = std::min(std::sqrt((dx * dx) + (dy * dy)) / MAX_CENTRE_DIST, 1.0f);

        if ((iou < 0.01f) && (centre_cost >= 1.0f))
        {
            return 2.0f;
        }
        return (0.6f * (1.0f - iou)) + (0.4f * centre_cost);
    }
};

#endif /* BYTETRACK_H */
