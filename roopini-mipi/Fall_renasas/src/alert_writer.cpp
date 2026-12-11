/***********************************************************************************************************************
* File Name    : alert_writer.cpp
* Description  : Alert crop persistence adapted from Fall/fall.py.
***********************************************************************************************************************/
#include "alert_writer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include <opencv2/imgcodecs.hpp>

#include "define.h"

namespace fall_detection
{

AlertWriter::AlertWriter(std::string directory, unsigned int cooldown_frames)
    : directory_(std::move(directory)), cooldown_frames_(cooldown_frames)
{
}

bool AlertWriter::prepare()
{
    std::error_code error;
    std::filesystem::create_directories(directory_, error);
    return !error;
}

std::optional<std::string> AlertWriter::save_if_due(const cv::Mat& clean_frame,
                                                    const TrackedDetection& detection,
                                                    std::uint64_t frame_index)
{
    if (clean_frame.empty() || detection.class_id < 0 || detection.class_id >= NUM_CLASSES)
    {
        return std::nullopt;
    }
    const auto previous = last_saved_frame_.find(detection.track_id);
    if (previous != last_saved_frame_.end() &&
        frame_index < previous->second + cooldown_frames_)
    {
        return std::nullopt;
    }

    const int x1 = std::clamp(static_cast<int>(std::floor(detection.x1)), 0, clean_frame.cols - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor(detection.y1)), 0, clean_frame.rows - 1);
    const int x2 = std::clamp(static_cast<int>(std::ceil(detection.x2)), 0, clean_frame.cols);
    const int y2 = std::clamp(static_cast<int>(std::ceil(detection.y2)), 0, clean_frame.rows);
    if (x2 <= x1 || y2 <= y1)
    {
        return std::nullopt;
    }

    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local_time{};
    localtime_r(&now, &local_time);
    std::ostringstream filename;
    std::string class_name = CLASS_NAMES[detection.class_id];
    std::transform(class_name.begin(), class_name.end(), class_name.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    filename << class_name << "_id" << detection.track_id << "_"
             << std::put_time(&local_time, "%Y%m%d_%H%M%S") << "_f" << frame_index << "_"
             << std::fixed << std::setprecision(2) << detection.confidence << ".jpg";

    const std::filesystem::path output_path = std::filesystem::path(directory_) / filename.str();
    if (!cv::imwrite(output_path.string(), clean_frame(cv::Rect(x1, y1, x2 - x1, y2 - y1))))
    {
        return std::nullopt;
    }
    last_saved_frame_[detection.track_id] = frame_index;
    return output_path.string();
}

}  // namespace fall_detection
