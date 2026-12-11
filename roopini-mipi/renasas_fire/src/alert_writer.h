/***********************************************************************************************************************
* File Name    : alert_writer.h
* Description  : Throttled fire/smoke evidence image writer.
***********************************************************************************************************************/
#ifndef FIRE_SMOKE_ALERT_WRITER_H
#define FIRE_SMOKE_ALERT_WRITER_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "tracker.h"

namespace fire_smoke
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

}  // namespace fire_smoke

#endif  // FIRE_SMOKE_ALERT_WRITER_H
