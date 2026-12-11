/***********************************************************************************************************************
* File Name    : main.cpp
* Description  : Single-model fire and smoke detection for the RZ/V2N.
*
*   MIPI/USB/RTSP/recorded video -> YOLOv8n (DRP-AI) -> NMS -> stable tracking
*                           -> fire/smoke overlay + alert crops + optional output video
***********************************************************************************************************************/
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <linux/drpai.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "MeraDrpRuntimeWrapper.h"
#include "alert_writer.h"
#include "define.h"
#include "tracker.h"
#include "video_source.h"
#include "zmq_publisher.h"
#include "yolov8.h"

namespace
{

using Clock = std::chrono::steady_clock;

std::atomic<bool> stop_requested{false};

struct ApplicationConfig
{
    std::string input = "MIPI";
    std::string lens = "lens1";
    int zmq_port = 5557;
    std::string model_directory = fire_smoke::MODEL_DIRECTORY;
    std::string output;
    std::string alert_directory = "fire_alerts";
    int drpai_frequency = fire_smoke::DEFAULT_DRPAI_FREQUENCY;
    int infer_every_n = fire_smoke::DEFAULT_INFER_EVERY_N_FRAMES;
    bool display = false;
    bool loop_recording = false;
    bool save_alerts = true;
    bool output_disabled = false;
    bool help = false;
    fire_smoke::OutputLayout output_layout = fire_smoke::OutputLayout::ChannelsFirst;
};

void handle_signal(int)
{
    stop_requested = true;
}

void print_usage(const char* executable)
{
    std::cout
        << "Usage: " << executable << " [SOURCE] [options]\n\n"
        << "SOURCE / --input <value>:\n"
        << "  MIPI                   Auto-detected MIPI camera (default)\n"
        << "  /dev/video0fr          Explicit MIPI camera (ISP output)\n"
        << "  /tmp/gst_shm/lens1_raw.sock  MIPI frames shared by smartip_engine\n"
        << "  USB                    Auto-detected USB camera\n"
        << "  /dev/videoN            Explicit live V4L2 camera\n"
        << "  rtsp://...              Live RTSP stream\n"
        << "  path/to/video.mp4      Recorded video\n\n"
        << "Options:\n"
        << "  --model-dir <dir>      Compiled DRP-AI model directory (default: yolov8n_onnx)\n"
        << "  --output <path|none>   Save annotated video; recorded input defaults to outputs/...mp4\n"
        << "  --alerts-dir <dir>     Alert crop directory (default: fire_alerts)\n"
        << "  --no-alerts            Disable alert crop writing\n"
        << "  --gui                  Show the HDMI/window display (default: off)\n"
        << "  --no-display           Run without a display (default)\n"
        << "  --lens <name>          Lens name sent to smartip_engine (default: lens1)\n"
        << "  --zmq-port <port>      Result publisher port (default: 5557)\n"
        << "  --loop                 Loop a recorded video\n"
        << "  --infer-every <N>      Run inference every N frames (default: 1)\n"
        << "  --drpai-freq <1..127>  DRP-AI frequency factor (default: 2)\n"
        << "  --output-layout <channels-first|rows-first>\n"
        << "  --help                 Show this message\n\n"
        << "Environment: FIRE_RTSP (or FR_RTSP) changes the USB input to RTSP.\n"
        << "Press q/Esc in the video window, or Ctrl+C in the terminal, to stop.\n";
}

bool parse_integer(const std::string& text, int minimum, int maximum, int& value)
{
    try
    {
        std::size_t consumed = 0;
        const int parsed = std::stoi(text, &consumed);
        if (consumed != text.size() || parsed < minimum || parsed > maximum)
        {
            return false;
        }
        value = parsed;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

bool take_option_value(int& index, int argc, char** argv, const std::string& argument,
                       const std::string& option, std::string& value)
{
    const std::string prefix = option + "=";
    if (argument.rfind(prefix, 0) == 0)
    {
        value = argument.substr(prefix.size());
        return !value.empty();
    }
    if (argument == option && index + 1 < argc)
    {
        value = argv[++index];
        return !value.empty();
    }
    return false;
}

bool parse_arguments(int argc, char** argv, ApplicationConfig& config)
{
    bool positional_input_seen = false;
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        std::string value;
        if (argument == "--help" || argument == "-h")
        {
            config.help = true;
        }
        else if (take_option_value(index, argc, argv, argument, "--input", value) ||
                 take_option_value(index, argc, argv, argument, "-i", value))
        {
            config.input = value;
            positional_input_seen = true;
        }
        else if (take_option_value(index, argc, argv, argument, "--model-dir", value))
        {
            config.model_directory = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--output", value) ||
                 take_option_value(index, argc, argv, argument, "-o", value))
        {
            if (value == "none")
            {
                config.output_disabled = true;
                config.output.clear();
            }
            else
            {
                config.output = value;
                config.output_disabled = false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--alerts-dir", value))
        {
            config.alert_directory = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--drpai-freq", value))
        {
            if (!parse_integer(value, 1, 127, config.drpai_frequency))
            {
                std::cerr << "[ERROR] --drpai-freq must be in the range 1..127.\n";
                return false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--infer-every", value))
        {
            if (!parse_integer(value, 1, 1000, config.infer_every_n))
            {
                std::cerr << "[ERROR] --infer-every must be a positive integer.\n";
                return false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--output-layout", value))
        {
            if (value == "channels-first")
            {
                config.output_layout = fire_smoke::OutputLayout::ChannelsFirst;
            }
            else if (value == "rows-first")
            {
                config.output_layout = fire_smoke::OutputLayout::RowsFirst;
            }
            else
            {
                std::cerr << "[ERROR] --output-layout must be channels-first or rows-first.\n";
                return false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--lens", value))
        {
            config.lens = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--zmq-port", value))
        {
            if (!parse_integer(value, 1, 65535, config.zmq_port))
            {
                std::cerr << "[ERROR] --zmq-port must be in the range 1..65535.\n";
                return false;
            }
        }
        else if (argument == "--gui")
        {
            config.display = true;
        }
        else if (argument == "--no-display")
        {
            config.display = false;
        }
        else if (argument == "--no-alerts")
        {
            config.save_alerts = false;
        }
        else if (argument == "--loop")
        {
            config.loop_recording = true;
        }
        else if (!argument.empty() && argument[0] != '-' && !positional_input_seen)
        {
            config.input = argument;
            positional_input_seen = true;
        }
        else
        {
            std::cerr << "[ERROR] Unknown or incomplete argument: " << argument << "\n";
            return false;
        }
    }
    return true;
}

bool model_object_exists(const std::string& directory)
{
    for (const char* filename : {"deploy.json", "deploy.params", "deploy.so"})
    {
        if (!std::filesystem::is_regular_file(std::filesystem::path(directory) / filename))
        {
            std::cerr << "[ERROR] Missing DRP-AI model object: "
                      << (std::filesystem::path(directory) / filename) << "\n";
            return false;
        }
    }
    return true;
}

std::uint64_t get_drpai_start_address(int drpai_fd)
{
    drpai_data_t area{};
    errno = 0;
    if (ioctl(drpai_fd, DRPAI_GET_DRPAI_AREA, &area) == -1)
    {
        std::cerr << "[ERROR] DRPAI_GET_DRPAI_AREA failed: errno=" << errno << "\n";
        return 0;
    }
    std::cout << "[INFO] DRP-AI area: address=0x" << std::hex << area.address
              << " size=0x" << area.size << std::dec << "\n";
    return area.address;
}

float float16_to_float32(std::uint16_t half)
{
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    int exponent = (half >> 10U) & 0x1FU;
    std::uint32_t mantissa = half & 0x03FFU;
    std::uint32_t bits = 0;
    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            bits = sign;
        }
        else
        {
            exponent = 1;
            while ((mantissa & 0x0400U) == 0)
            {
                mantissa <<= 1U;
                --exponent;
            }
            mantissa &= 0x03FFU;
            bits = sign | (static_cast<std::uint32_t>(exponent + 112) << 23U) | (mantissa << 13U);
        }
    }
    else if (exponent == 31)
    {
        bits = sign | 0x7F800000U | (mantissa << 13U);
    }
    else
    {
        bits = sign | (static_cast<std::uint32_t>(exponent + 112) << 23U) | (mantissa << 13U);
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool collect_output(MeraDrpRuntimeWrapper& runtime, std::vector<float>& output)
{
    if (runtime.GetNumOutput() != 1)
    {
        std::cerr << "[ERROR] Expected one YOLOv8 output tensor.\n";
        return false;
    }
    const auto tensor = runtime.GetOutput(0);
    const InOutDataType type = std::get<0>(tensor);
    void* data = std::get<1>(tensor);
    const std::int64_t count = std::get<2>(tensor);
    if (count != static_cast<std::int64_t>(fire_smoke::OUTPUT_ELEMENTS))
    {
        std::cerr << "[ERROR] Model output has " << count << " values; expected "
                  << fire_smoke::OUTPUT_ELEMENTS << " ([1,6,2100]).\n";
        return false;
    }
    output.resize(static_cast<std::size_t>(count));
    if (type == InOutDataType::FLOAT32)
    {
        const float* source = static_cast<const float*>(data);
        std::copy(source, source + count, output.begin());
        return true;
    }
    if (type == InOutDataType::FLOAT16)
    {
        const auto* source = static_cast<const std::uint16_t*>(data);
        for (std::int64_t index = 0; index < count; ++index)
        {
            output[static_cast<std::size_t>(index)] = float16_to_float32(source[index]);
        }
        return true;
    }
    std::cerr << "[ERROR] YOLOv8 output must be FLOAT16 or FLOAT32.\n";
    return false;
}

cv::Scalar class_color(int class_id)
{
    return class_id == 0 ? cv::Scalar(0, 0, 255) : cv::Scalar(150, 150, 150);
}

void draw_results(cv::Mat& frame,
                  const std::vector<fire_smoke::TrackedDetection>& detections,
                  double inference_ms,
                  double frames_per_second)
{
    int fire_count = 0;
    int smoke_count = 0;
    for (const auto& detection : detections)
    {
        if (detection.class_id == 0)
        {
            ++fire_count;
        }
        else if (detection.class_id == 1)
        {
            ++smoke_count;
        }

        const cv::Scalar color = class_color(detection.class_id);
        const cv::Rect box(cv::Point(static_cast<int>(detection.x1), static_cast<int>(detection.y1)),
                           cv::Point(static_cast<int>(detection.x2), static_cast<int>(detection.y2)));
        cv::rectangle(frame, box, color, 3);
        std::ostringstream label;
        label << "ID" << detection.track_id << " "
              << fire_smoke::CLASS_NAMES[detection.class_id] << " "
              << std::fixed << std::setprecision(2) << detection.confidence;
        cv::putText(frame, label.str(), cv::Point(box.x, std::max(20, box.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv::LINE_AA);
    }

    const bool alert = fire_count + smoke_count > 0;
    const int margin = 10;
    const int overlay_width = std::min(430, std::max(260, frame.cols - 2 * margin));
    const int overlay_height = 145;
    const int overlay_x = std::max(margin, frame.cols - overlay_width - margin);
    const int overlay_y = margin;
    cv::rectangle(frame, cv::Rect(overlay_x, overlay_y, overlay_width, overlay_height),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::rectangle(frame, cv::Rect(overlay_x, overlay_y, overlay_width, overlay_height),
                  cv::Scalar(255, 255, 255), 2);

    const double font_scale = frame.cols >= 1000 ? 0.65 : 0.50;
    const int line = frame.cols >= 1000 ? 30 : 27;
    cv::putText(frame, "Use case: Fire & Smoke Detection", cv::Point(overlay_x + 10, overlay_y + line),
                cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::putText(frame, "Fire detected: " + std::to_string(fire_count),
                cv::Point(overlay_x + 10, overlay_y + 2 * line), cv::FONT_HERSHEY_SIMPLEX,
                font_scale, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    cv::putText(frame, "Smoke detected: " + std::to_string(smoke_count),
                cv::Point(overlay_x + 10, overlay_y + 3 * line), cv::FONT_HERSHEY_SIMPLEX,
                font_scale, cv::Scalar(180, 180, 180), 2, cv::LINE_AA);
    cv::putText(frame, alert ? "ALERT: YES" : "ALERT: NO",
                cv::Point(overlay_x + 10, overlay_y + 4 * line), cv::FONT_HERSHEY_SIMPLEX,
                font_scale + 0.05, alert ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

    std::ostringstream performance;
    performance << "AI: " << std::fixed << std::setprecision(1) << inference_ms
                << " ms  FPS: " << std::setprecision(1) << frames_per_second;
    cv::putText(frame, performance.str(), cv::Point(10, frame.rows - 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

std::string default_recording_output(const std::string& input)
{
    std::filesystem::path source(input);
    std::string stem = source.stem().string();
    if (stem.empty())
    {
        stem = "video";
    }
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local_time{};
    localtime_r(&now, &local_time);
    std::ostringstream name;
    name << stem << "_processed_" << std::put_time(&local_time, "%Y%m%d_%H%M%S") << ".mp4";
    return (std::filesystem::path("outputs") / name.str()).string();
}

bool open_video_writer(const std::string& path, double fps, const cv::Size& size, cv::VideoWriter& writer)
{
    const std::filesystem::path output(path);
    if (!output.parent_path().empty())
    {
        std::error_code error;
        std::filesystem::create_directories(output.parent_path(), error);
        if (error)
        {
            std::cerr << "[ERROR] Cannot create output directory: " << error.message() << "\n";
            return false;
        }
    }
    std::string extension = output.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    const int codec = extension == ".avi"
        ? cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
        : cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    return writer.open(path, codec, fps, size, true);
}

/* Send the detections to smartip_engine (ZeroMQ) for the RTSP overlay. */
void publish_results(ZmqCoordPublisher& publisher,
                     const std::string& lens,
                     const cv::Size& frame_size,
                     const std::vector<fire_smoke::TrackedDetection>& detections,
                     std::uint64_t frame_index,
                     double frames_per_second)
{
    std::vector<DetectionCoord> coords;
    int fire_count = 0;
    int smoke_count = 0;
    for (const auto& detection : detections)
    {
        (detection.class_id == 0 ? fire_count : smoke_count)++;
        coords.push_back({detection.x1, detection.y1, detection.x2, detection.y2, detection.confidence,
                          std::string(fire_smoke::CLASS_NAMES[detection.class_id]) + " ID" +
                              std::to_string(detection.track_id),
                          detection.class_id == 0 ? "#FF0000" : "#969696"});
    }

    std::ostringstream meta;
    meta << "\"fire\":" << fire_count << ",\"smoke\":" << smoke_count
         << ",\"alert_active\":" << (coords.empty() ? "false" : "true");
    publisher.publish(lens, "fire_smoke", frame_size.width, frame_size.height, coords,
                      static_cast<int>(frame_index), static_cast<float>(frames_per_second), meta.str());
}

}  // namespace

int main(int argc, char** argv)
{
    ApplicationConfig config;
    if (!parse_arguments(argc, argv, config))
    {
        print_usage(argv[0]);
        return 2;
    }
    if (config.help)
    {
        print_usage(argv[0]);
        return 0;
    }

#ifdef V2H
    /* R01 and face_recognition_v2n disable OpenCV Accelerator before mixed OpenCV/DRP-AI use. */
    unsigned long oca_list[16]{};
    OCA_Activate(&oca_list[0]);
#endif

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "RZ/V2N Fire and Smoke Detection\n"
              << "[INFO] Model: YOLOv8n fire/smoke | " << config.model_directory << "\n"
              << "[INFO] DRP-AI frequency factor: " << config.drpai_frequency << "\n";

    fire_smoke::VideoSource source;
    if (!source.open(config.input))
    {
        return 1;
    }
    std::cout << "[INFO] Input: " << source.description() << "\n";

    if (!model_object_exists(config.model_directory))
    {
        std::cerr << "[HINT] Compile models/yolov8n.onnx with the RZ/V2N DRP-AI TVM toolchain "
                     "and copy the result here. See README.md.\n";
        return 1;
    }

    const int drpai_fd = open("/dev/drpai0", O_RDWR);
    if (drpai_fd < 0)
    {
        std::cerr << "[ERROR] Cannot open /dev/drpai0: errno=" << errno << "\n";
        return 1;
    }
    const std::uint64_t drpai_address = get_drpai_start_address(drpai_fd);
    if (drpai_address == 0)
    {
        close(drpai_fd);
        return 1;
    }

    MeraDrpRuntimeWrapper runtime;
    if (!runtime.LoadModel(config.model_directory, drpai_address))
    {
        std::cerr << "[ERROR] Failed to load DRP-AI model directory " << config.model_directory << "\n";
        close(drpai_fd);
        return 1;
    }
    if (runtime.GetInputDataType(0) != InOutDataType::FLOAT32)
    {
        std::cerr << "[ERROR] Compiled model input must be FLOAT32.\n";
        close(drpai_fd);
        return 1;
    }
    std::cout << "[INFO] DRP-AI model loaded.\n";

    fire_smoke::StableTracker tracker;
    fire_smoke::AlertWriter alert_writer(config.alert_directory, fire_smoke::ALERT_COOLDOWN_FRAMES);
    if (config.save_alerts && !alert_writer.prepare())
    {
        std::cerr << "[ERROR] Cannot create alert directory: " << config.alert_directory << "\n";
        close(drpai_fd);
        return 1;
    }

    std::vector<float> input(static_cast<std::size_t>(3) * fire_smoke::MODEL_INPUT_WIDTH *
                             fire_smoke::MODEL_INPUT_HEIGHT);
    std::vector<float> output;
    cv::VideoWriter writer;
    cv::Mat frame;
    bool writer_configured = false;
    bool inference_failed = false;
    std::uint64_t frame_index = 0;
    int consecutive_live_read_failures = 0;
    double last_inference_ms = 0.0;
    double measured_fps = 0.0;
    auto fps_window_start = Clock::now();
    std::uint64_t fps_window_frames = 0;
    const double reported_input_fps = source.frames_per_second();
    const double input_fps = std::isfinite(reported_input_fps) && reported_input_fps > 0.0
        ? reported_input_fps
        : 20.0;

    const std::string window_name = "Fire & Smoke Detection";
    if (config.display)
    {
        cv::namedWindow(window_name, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    }

    ZmqCoordPublisher publisher;
    publisher.init(config.zmq_port);

    while (!stop_requested)
    {
        const auto loop_start = Clock::now();
        if (!source.read(frame))
        {
            if (!source.is_live())
            {
                if (config.loop_recording && source.rewind())
                {
                    tracker.reset();
                    continue;
                }
                std::cout << "[INFO] End of recorded video.\n";
                break;
            }
            if (++consecutive_live_read_failures > 100)
            {
                std::cerr << "[ERROR] Live input stopped producing frames.\n";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        consecutive_live_read_failures = 0;

        if (!writer_configured)
        {
            if (config.output.empty() && !config.output_disabled && !source.is_live())
            {
                config.output = default_recording_output(config.input);
            }
            if (!config.output.empty())
            {
                if (!open_video_writer(config.output, input_fps, frame.size(), writer))
                {
                    std::cerr << "[ERROR] Cannot open output video: " << config.output << "\n";
                    inference_failed = true;
                    break;
                }
                std::cout << "[INFO] Saving annotated video: " << config.output << "\n";
            }
            writer_configured = true;
        }

        std::vector<fire_smoke::TrackedDetection> tracked;
        if (frame_index % static_cast<std::uint64_t>(config.infer_every_n) == 0)
        {
            const auto inference_start = Clock::now();
            const fire_smoke::LetterboxInfo letterbox = fire_smoke::preprocess_yolov8(frame, input.data());
            runtime.SetInput(0, input.data());
            runtime.Run(config.drpai_frequency);
            if (!collect_output(runtime, output))
            {
                inference_failed = true;
                break;
            }
            const std::vector<fire_smoke::Detection> detections =
                fire_smoke::decode_yolov8(output.data(), output.size(), letterbox, config.output_layout);
            tracked = tracker.update(detections);
            last_inference_ms = std::chrono::duration<double, std::milli>(Clock::now() - inference_start).count();
        }
        else
        {
            tracked = tracker.coast();
        }

        if (config.save_alerts)
        {
            for (const auto& detection : tracked)
            {
                const auto saved = alert_writer.save_if_due(frame, detection, frame_index);
                if (saved)
                {
                    std::cout << "[ALERT] Saved " << *saved << "\n";
                }
            }
        }

        ++fps_window_frames;
        const double fps_elapsed = std::chrono::duration<double>(Clock::now() - fps_window_start).count();
        if (fps_elapsed >= 1.0)
        {
            measured_fps = fps_window_frames / fps_elapsed;
            fps_window_start = Clock::now();
            fps_window_frames = 0;
        }

        publish_results(publisher, config.lens, frame.size(), tracked, frame_index, measured_fps);
        draw_results(frame, tracked, last_inference_ms, measured_fps);
        if (writer.isOpened())
        {
            writer.write(frame);
        }

        ++frame_index;

        int key = -1;
        if (config.display)
        {
            cv::imshow(window_name, frame);
            int wait_ms = 1;
            if (!source.is_live())
            {
                const double loop_ms = std::chrono::duration<double, std::milli>(Clock::now() - loop_start).count();
                wait_ms = std::max(1, static_cast<int>(1000.0 / input_fps - loop_ms));
            }
            key = cv::waitKey(wait_ms) & 0xFF;
        }
        if (key == 'q' || key == 27)
        {
            break;
        }
    }

    if (writer.isOpened())
    {
        writer.release();
        std::cout << "[INFO] Output saved: " << config.output << "\n";
    }
    source.release();
    if (config.display)
    {
        cv::destroyAllWindows();
    }
    close(drpai_fd);
    std::cout << "[INFO] Processed frames: " << frame_index << "\n"
              << "[INFO] Application end.\n";
    return inference_failed ? 1 : 0;
}
