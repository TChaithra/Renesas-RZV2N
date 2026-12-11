/***********************************************************************************************************************
* File Name    : video_source.cpp
* Description  : Input handling based on the face_recognition_v2n live path and Fire recorded-video path.
***********************************************************************************************************************/
#include "video_source.h"
#include "mipi_input.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace wrong_way
{

static bool starts_with(const std::string& value, const std::string& prefix)
{
    return value.rfind(prefix, 0) == 0;
}

static std::string trim(std::string value)
{
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
    {
        value.pop_back();
    }
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char character) {
        return std::isspace(character) != 0;
    });
    value.erase(value.begin(), first);
    return value;
}

std::string VideoSource::find_usb_camera()
{
    FILE* pipe = popen("v4l2-ctl --list-devices 2>/dev/null", "r");
    if (pipe == nullptr)
    {
        return {};
    }

    char buffer[256];
    bool in_usb_section = false;
    std::string first_device;
    std::string usb_device;
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr)
    {
        const std::string line = trim(buffer);
        if (line.empty())
        {
            in_usb_section = false;
            continue;
        }
        if (starts_with(line, "/dev/video"))
        {
            if (first_device.empty())
            {
                first_device = line;
            }
            if (in_usb_section && usb_device.empty())
            {
                usb_device = line;
            }
            continue;
        }

        std::string lowercase = line;
        std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(), [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        });
        in_usb_section = lowercase.find("usb") != std::string::npos;
    }
    pclose(pipe);
    return usb_device.empty() ? first_device : usb_device;
}

bool VideoSource::open_rtsp(const std::string& uri)
{
    live_ = true;
    description_ = "RTSP live stream";
    const std::string pipeline =
        "rtspsrc location=\"" + uri +
        "\" latency=100 protocols=tcp ! rtph264depay ! avdec_h264 ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=true max-buffers=2 sync=false";
    if (capture_.open(pipeline, cv::CAP_GSTREAMER))
    {
        return true;
    }

    std::cerr << "[WARN] GStreamer RTSP pipeline failed; trying OpenCV URI capture.\n";
    return capture_.open(uri, cv::CAP_ANY);
}

bool VideoSource::open_camera_device(const std::string& device)
{
    live_ = true;
    description_ = "USB camera " + device;
    const std::string pipeline =
        "v4l2src device=" + device +
        " io-mode=dmabuf ! video/x-raw,width=640,height=480,framerate=30/1 ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=2 sync=false";
    if (capture_.open(pipeline, cv::CAP_GSTREAMER))
    {
        return true;
    }

    std::cerr << "[WARN] GStreamer camera pipeline failed; trying direct V4L2 capture.\n";
    return capture_.open(device, cv::CAP_V4L2);
}

bool VideoSource::open_mipi(const std::string& source)
{
    live_ = true;
    description_ = "MIPI camera " + source;
    const std::string pipeline = mipi_input::build_pipeline(source);
    std::cout << "[INFO] GStreamer pipeline: " << pipeline << "\n";
    if (capture_.open(pipeline, cv::CAP_GSTREAMER))
    {
        return true;
    }
    std::cerr << "[ERROR] Cannot open MIPI source " << source << ".\n"
                 "[HINT] If smartip_engine is running it owns the camera: use /tmp/gst_shm/lens1_raw.sock.\n";
    return false;
}

bool VideoSource::open(const std::string& requested_source)
{
    release();
    requested_source_ = requested_source.empty() ? "MIPI" : requested_source;

    std::string source = requested_source_;
    if (source == "MIPI")
    {
        source = mipi_input::find_camera();
        if (source.empty())
        {
            std::cerr << "[WARN] No MIPI camera (/dev/video0fr, /dev/video1fr). Trying USB camera.\n";
            source = "USB";
        }
    }
    if (mipi_input::is_mipi_source(source))
    {
        return open_mipi(source);
    }
    if (source == "USB")
    {
        /* WRONG_WAY_RTSP is the use-case setting. FR_RTSP is accepted so deployment can match face_recognition_v2n. */
        const char* rtsp = std::getenv("WRONG_WAY_RTSP");
        if (rtsp == nullptr || std::strlen(rtsp) == 0)
        {
            rtsp = std::getenv("FR_RTSP");
        }
        if (rtsp != nullptr && std::strlen(rtsp) > 0)
        {
            return open_rtsp(rtsp);
        }

        source = find_usb_camera();
        if (source.empty())
        {
            std::cerr << "[ERROR] No USB camera was found. Supply /dev/videoN, an RTSP URL, or a video file.\n";
            return false;
        }
        return open_camera_device(source);
    }

    if (starts_with(source, "rtsp://") || starts_with(source, "rtsps://"))
    {
        return open_rtsp(source);
    }
    if (starts_with(source, "/dev/video"))
    {
        return open_camera_device(source);
    }

    std::error_code error;
    if (!std::filesystem::is_regular_file(source, error))
    {
        std::cerr << "[ERROR] Recorded video does not exist: " << source << "\n";
        return false;
    }
    live_ = false;
    description_ = "recorded video " + source;
    if (capture_.open(source, cv::CAP_ANY))
    {
        return true;
    }

    /* File decode fallback mirrors Fire's GStreamer path without its i.MX-only plugins. */
    const std::string absolute_path = std::filesystem::absolute(source, error).string();
    const std::string pipeline =
        "filesrc location=\"" + absolute_path +
        "\" ! decodebin ! videoconvert ! video/x-raw,format=BGR ! appsink sync=false";
    return capture_.open(pipeline, cv::CAP_GSTREAMER);
}

bool VideoSource::read(cv::Mat& frame)
{
    return capture_.read(frame) && !frame.empty();
}

bool VideoSource::rewind()
{
    if (live_)
    {
        return false;
    }
    return capture_.set(cv::CAP_PROP_POS_FRAMES, 0.0);
}

double VideoSource::frames_per_second() const
{
    return capture_.get(cv::CAP_PROP_FPS);
}

void VideoSource::release()
{
    if (capture_.isOpened())
    {
        capture_.release();
    }
    live_ = false;
    requested_source_.clear();
    description_.clear();
}

}  // namespace wrong_way
