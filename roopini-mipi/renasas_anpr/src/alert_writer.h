#ifndef ANPR_ALERT_WRITER_H
#define ANPR_ALERT_WRITER_H

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

#include <opencv2/core.hpp>

#include "anpr_result.h"

namespace anpr
{

class AlertWriter
{
public:
    AlertWriter(std::string directory, unsigned int cooldown_frames);

    bool prepare();

    std::optional<std::string> save_if_due(const cv::Mat& clean_frame,
                                           const cv::Mat& annotated_frame,
                                           const AnprResult& result,
                                           std::uint64_t frame_index);

private:
    std::string directory_;
    unsigned int cooldown_frames_;
    std::unordered_map<int, std::uint64_t> last_saved_frame_;
};

}  // namespace anpr

#endif  // ANPR_ALERT_WRITER_H
