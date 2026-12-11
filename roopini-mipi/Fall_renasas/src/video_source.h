/***********************************************************************************************************************
* File Name    : video_source.h
* Description  : Unified live-camera, RTSP, and recorded-video input.
***********************************************************************************************************************/
#ifndef FALL_DETECTION_VIDEO_SOURCE_H
#define FALL_DETECTION_VIDEO_SOURCE_H

#include <string>

#include <opencv2/videoio.hpp>

namespace fall_detection
{

class VideoSource
{
public:
    bool open(const std::string& requested_source);
    bool read(cv::Mat& frame);
    bool rewind();
    void release();

    bool is_live() const { return live_; }
    double frames_per_second() const;
    const std::string& requested_source() const { return requested_source_; }
    const std::string& description() const { return description_; }

private:
    static std::string find_usb_camera();
    bool open_rtsp(const std::string& uri);
    bool open_camera_device(const std::string& device);
    bool open_mipi(const std::string& source);

    cv::VideoCapture capture_;
    std::string requested_source_;
    std::string description_;
    bool live_ = false;
};

}  // namespace fall_detection

#endif  // FALL_DETECTION_VIDEO_SOURCE_H
