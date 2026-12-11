/***********************************************************************************************************************
* File Name    : tracker.h
* Description  : Multi-face IoU tracker with temporal identity voting.
***********************************************************************************************************************/
#ifndef TRACKER_H
#define TRACKER_H

#include <string>
#include <vector>
#include <deque>
#include <utility>
#include "define.h"

typedef struct { float x1, y1, x2, y2; } TBox;
typedef struct { std::string name; float sim; bool has_obs; } TObs;
typedef struct { float x1, y1, x2, y2; std::string name; float confidence; bool is_known; } TrackResult;

class FaceTracker
{
public:
    FaceTracker() : next_id_(1) {}
    std::vector<TrackResult> update(const std::vector<TBox>& dets, const std::vector<TObs>& obs);

private:
    struct Track
    {
        int id; float bbox[4]; int hits; int misses;
        std::deque<std::pair<std::string,float>> window;
        std::string name; float confidence; std::string confirmed;
        void smooth(const TBox& nb, float a = 0.5f);
        void observe(const std::string& nm, float sim);
        void decide();
        bool is_known() const;
    };
    std::vector<Track> tracks_;
    int next_id_;
};

#endif
