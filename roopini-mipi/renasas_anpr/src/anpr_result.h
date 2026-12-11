#ifndef ANPR_RESULT_H
#define ANPR_RESULT_H

#include <string>
#include <vector>

#include "tracker.h"

namespace anpr
{

struct AnprResult
{
    TrackedDetection vehicle;
    std::string vehicle_class;
    bool has_plate = false;
    Detection plate;
    std::string plate_text;
    std::string list_status = "unknown";
    float plate_confidence = 0.0F;
    float ocr_confidence = 0.0F;
    std::vector<float> character_confidences;
    bool confirmed = false;
};

}  // namespace anpr

#endif  // ANPR_RESULT_H
