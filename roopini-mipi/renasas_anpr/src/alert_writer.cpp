#include "alert_writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>

#include <opencv2/imgcodecs.hpp>

namespace anpr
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
                                                    const cv::Mat& annotated_frame,
                                                    const AnprResult& result,
                                                    std::uint64_t frame_index)
{
    if (clean_frame.empty() || !result.confirmed || !result.has_plate ||
        result.plate_text.empty())
    {
        return std::nullopt;
    }
    const auto previous = last_saved_frame_.find(result.vehicle.track_id);
    if (previous != last_saved_frame_.end() &&
        frame_index < previous->second + cooldown_frames_)
    {
        return std::nullopt;
    }

    const int x1 = std::clamp(static_cast<int>(std::floor(result.plate.x1)), 0, clean_frame.cols - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor(result.plate.y1)), 0, clean_frame.rows - 1);
    const int x2 = std::clamp(static_cast<int>(std::ceil(result.plate.x2)), 0, clean_frame.cols);
    const int y2 = std::clamp(static_cast<int>(std::ceil(result.plate.y2)), 0, clean_frame.rows);
    if (x2 <= x1 || y2 <= y1)
    {
        return std::nullopt;
    }

    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local_time{};
    localtime_r(&now, &local_time);
    
    std::ostringstream base_filename;
    base_filename << result.plate_text << "_id" << result.vehicle.track_id << "_"
                  << std::put_time(&local_time, "%Y%m%d_%H%M%S") << "_f" << frame_index;
                  
    const std::string plate_filename = base_filename.str() + "_plate.jpg";
    const std::string frame_filename = base_filename.str() + "_frame.jpg";
    const std::string json_filename = base_filename.str() + ".json";

    const std::filesystem::path plate_path = std::filesystem::path(directory_) / plate_filename;
    const std::filesystem::path frame_path = std::filesystem::path(directory_) / frame_filename;
    const std::filesystem::path json_path = std::filesystem::path(directory_) / json_filename;

    if (!cv::imwrite(plate_path.string(), clean_frame(cv::Rect(x1, y1, x2 - x1, y2 - y1))))
    {
        return std::nullopt;
    }
    const cv::Mat& saved_frame = annotated_frame.empty() ? clean_frame : annotated_frame;
    if (!cv::imwrite(frame_path.string(), saved_frame))
    {
        return std::nullopt;
    }

    std::ofstream json_file(json_path);
    if (json_file.is_open()) {
        json_file << "{\n"
                  << "  \"frame_index\": " << frame_index << ",\n"
                  << "  \"track_id\": " << result.vehicle.track_id << ",\n"
                  << "  \"vehicle_class\": \"" << result.vehicle_class << "\",\n"
                  << "  \"vehicle_confidence\": " << std::fixed << std::setprecision(4)
                  << result.vehicle.confidence << ",\n"
                  << "  \"vehicle_bbox\": [" << result.vehicle.x1 << ", " << result.vehicle.y1
                  << ", " << result.vehicle.x2 << ", " << result.vehicle.y2 << "],\n"
                  << "  \"plate_text\": \"" << result.plate_text << "\",\n"
                  << "  \"list_status\": \"" << result.list_status << "\",\n"
                  << "  \"plate_confidence\": " << result.plate_confidence << ",\n"
                  << "  \"ocr_confidence\": " << result.ocr_confidence << ",\n"
                  << "  \"plate_bbox\": [" << result.plate.x1 << ", " << result.plate.y1
                  << ", " << result.plate.x2 << ", " << result.plate.y2 << "],\n"
                  << "  \"character_confidences\": [";
        for (std::size_t index = 0; index < result.character_confidences.size(); ++index)
        {
            if (index != 0) json_file << ", ";
            json_file << result.character_confidences[index];
        }
        json_file << "],\n"
                  << "  \"plate_image\": \"" << plate_filename << "\",\n"
                  << "  \"frame_image\": \"" << frame_filename << "\"\n"
                  << "}\n";
    }
    else
    {
        return std::nullopt;
    }

    last_saved_frame_[result.vehicle.track_id] = frame_index;
    return json_path.string();
}

}  // namespace anpr
