/***********************************************************************************************************************
* File Name    : video_source.cpp
* Description  : Input handling based on the renasas_anpr live path and ANPR recorded-video path.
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
#include <thread>
#include <chrono>

#include <opencv2/imgproc.hpp>

namespace anpr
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

/**
 * Check if a captured frame looks like a valid camera image (not corrupted garbage).
 * Corrupted CSI/internal devices often produce frames with extreme repetition or all-zero data.
 */
static bool frame_looks_valid(const cv::Mat& frame)
{
    if (frame.empty() || frame.cols < 32 || frame.rows < 32)
        return false;

    /* Sample a small region and check variance — a real camera image has variation,
       while corrupted data tends to be repetitive or near-constant. */
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::Scalar mean, stddev;
    cv::meanStdDev(gray, mean, stddev);

    /* A valid image should have some intensity variance (stddev > ~5).
       Pure garbage or a solid-color frame will have very low or very high variance. */
    return stddev[0] > 3.0;
}

std::string VideoSource::find_usb_camera()
{
    /* Scan /dev/video0 through /dev/video9. */
    std::vector<std::string> all_devices;
    for (int i = 0; i < 10; ++i)
    {
        const std::string dev = "/dev/video" + std::to_string(i);
        std::error_code ec;
        if (std::filesystem::exists(dev, ec))
        {
            all_devices.push_back(dev);
        }
    }

    if (all_devices.empty())
    {
        std::cerr << "[ERROR] No /dev/video* devices found on the system.\n";
        return {};
    }

    std::cout << "[INFO] Found video devices:";
    for (const auto& d : all_devices) std::cout << " " << d;
    std::cout << "\n";

    /* Use v4l2-ctl to identify USB devices vs internal/CSI devices. */
    std::vector<std::string> usb_devices;
    FILE* pipe = popen("v4l2-ctl --list-devices 2>/dev/null", "r");
    if (pipe != nullptr)
    {
        char buffer[256];
        bool in_usb_section = false;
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
                if (in_usb_section)
                    usb_devices.push_back(line);
                continue;
            }
            std::string lowercase = line;
            std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            in_usb_section = lowercase.find("usb") != std::string::npos;
        }
        pclose(pipe);
        if (!usb_devices.empty())
        {
            std::cout << "[INFO] USB-labeled devices:";
            for (const auto& d : usb_devices) std::cout << " " << d;
            std::cout << "\n";
        }
    }

    /* Build the candidate list: USB devices first, then the rest. */
    std::vector<std::string> candidates;
    for (const auto& d : usb_devices) {
        if (d != "/dev/video0") candidates.push_back(d);
    }
    for (const auto& d : all_devices)
    {
        if (d != "/dev/video0" && std::find(usb_devices.begin(), usb_devices.end(), d) == usb_devices.end())
            candidates.push_back(d);
    }

    /* Try each candidate device by actually capturing + validating a frame. */
    for (const auto& dev : candidates)
    {
        std::cout << "[INFO] Probing " << dev << " ... " << std::flush;

        /* GStreamer with explicit 640x480 caps (matches the working intrusion detection pipeline). */
        cv::VideoCapture test_cap;
        const std::string pipeline =
            "v4l2src device=" + dev +
            " ! video/x-raw,width=640,height=480 ! videoconvert ! video/x-raw,format=BGR"
            " ! appsink drop=true max-buffers=2 sync=false";
        if (test_cap.open(pipeline, cv::CAP_GSTREAMER))
        {
            cv::Mat frame;
            bool valid = false;
            for (int i = 0; i < 15 && !valid; ++i)
            {
                if (test_cap.read(frame) && frame_looks_valid(frame))
                    valid = true;
                else
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            test_cap.release();
            if (valid)
            {
                std::cout << "OK (" << frame.cols << "x" << frame.rows << ", valid image)\n";
                return dev;
            }
            std::cout << "image corrupted, ";
        }
        else
        {
            std::cout << "GStreamer failed, ";
        }

        /* Try V4L2 fallback. */
        if (test_cap.open(dev, cv::CAP_V4L2))
        {
            test_cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
            test_cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
            cv::Mat frame;
            bool valid = false;
            for (int i = 0; i < 15 && !valid; ++i)
            {
                if (test_cap.read(frame) && frame_looks_valid(frame))
                    valid = true;
                else
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            test_cap.release();
            if (valid)
            {
                std::cout << "V4L2 OK (" << frame.cols << "x" << frame.rows << ")\n";
                return dev;
            }
        }
        std::cout << "SKIP\n";
    }

    return {};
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

    /* GStreamer with explicit 640x480 caps (matches the working intrusion detection pipeline). */
    const std::string pipeline =
        "v4l2src device=" + device +
        " ! video/x-raw,width=640,height=480 ! videoconvert ! video/x-raw,format=BGR"
        " ! appsink drop=true max-buffers=2 sync=false";
    if (capture_.open(pipeline, cv::CAP_GSTREAMER))
    {
        cv::Mat test_frame;
        for (int i = 0; i < 15; ++i)
        {
            if (capture_.read(test_frame) && frame_looks_valid(test_frame))
            {
                std::cout << "[INFO] GStreamer camera pipeline OK (" << test_frame.cols
                          << "x" << test_frame.rows << ")\n";
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        capture_.release();
    }
    std::cerr << "[WARN] GStreamer pipeline failed; trying V4L2.\n";

    /* V4L2 fallback. */
    if (capture_.open(device, cv::CAP_V4L2))
    {
        capture_.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        capture_.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
        cv::Mat test_frame;
        for (int i = 0; i < 15; ++i)
        {
            if (capture_.read(test_frame) && frame_looks_valid(test_frame))
            {
                std::cout << "[INFO] V4L2 capture OK (" << test_frame.cols
                          << "x" << test_frame.rows << ")\n";
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        capture_.release();
    }
    std::cerr << "[ERROR] Cannot capture valid frames from " << device << ".\n";
    return false;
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
        const char* rtsp = std::getenv("ANPR_RTSP");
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

}  // namespace anpr
