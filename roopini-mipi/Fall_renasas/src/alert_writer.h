/***********************************************************************************************************************
* File Name    : alert_writer.h
* Description  : Throttled fall detection evidence image writer.
***********************************************************************************************************************/
#ifndef FALL_DETECTION_ALERT_WRITER_H
#define FALL_DETECTION_ALERT_WRITER_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "tracker.h"

namespace fall_detection
{

class AlertWriter
{
public:
    AlertWriter(std::string directory, unsigned int cooldown_frames);

    bool prepare();
    std::optional<std::string> save_if_due(const cv::Mat& clean_frame,
                                           const TrackedDetection& detection,
                                           std::uint64_t frame_index);

private:
    std::string directory_;
    unsigned int cooldown_frames_;
    std::map<int, std::uint64_t> last_saved_frame_;
};

}  // namespace fall_detection

#endif  // FALL_DETECTION_ALERT_WRITER_H
