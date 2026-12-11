/***********************************************************************************************************************
* File Name    : main.cpp
* Description  : Three-stage ANPR pipeline for Renesas RZ/V2N.
*
*   MIPI/USB/RTSP/recorded video -> vehicle YOLO26 (DRP-AI)
*                           -> per-vehicle plate YOLO26 (DRP-AI)
*                           -> plate crop -> CCT OCR (CPU TVM)
*                           -> per-track stabilization, list lookup, alerts and overlay
***********************************************************************************************************************/
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <future>

#include <linux/drpai.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "MeraDrpRuntimeWrapper.h"
#include "alert_writer.h"
#include "anpr_result.h"
#include "cct.h"
#include "define.h"
#include "plate_list.h"
#include "runtime_utils.h"
#include "stabilizer.h"
#include "tracker.h"
#include "video_source.h"
#include "zmq_publisher.h"
#include "yolo.h"

namespace
{

using Clock = std::chrono::steady_clock;
std::atomic<bool> stop_requested{false};

struct ApplicationConfig
{
    std::string input = "MIPI";
    std::string lens = "lens1";
    int zmq_port = 5557;
    std::string vehicle_model = anpr::VEHICLE_MODEL_DIR;
    std::string plate_model = anpr::PLATE_MODEL_DIR;
    std::string ocr_model = anpr::CCT_MODEL_PATH;
    std::string list_directory = "lists";
    std::string alert_directory = "anpr_alerts";
    std::string output;
    int drpai_frequency = anpr::DEFAULT_DRPAI_FREQUENCY;
    int infer_every_n = anpr::DEFAULT_INFER_EVERY_N_FRAMES;
    bool display = false;
    bool loop_recording = false;
    bool save_alerts = true;
    bool output_disabled = false;
    bool help = false;
    anpr::OutputLayout output_layout = anpr::OutputLayout::RowsFirst;
};

struct DrpaiArea
{
    std::uint64_t address = 0;
    std::uint64_t size = 0;
};

struct TrackState
{
    anpr::AnprResult result;
    std::uint64_t last_seen_frame = 0;
    std::uint64_t last_ocr_frame = 0;
    bool published = false;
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
        << "  --vehicle-dir <dir>    Compiled 640x640 vehicle YOLO26 bundle\n"
        << "  --plate-dir <dir>      Compiled 224x224 plate YOLO26 bundle\n"
        << "  --ocr-dir <dir>        Compiled static-batch CPU CCT bundle\n"
        << "  --lists-dir <dir>      whitelist.txt/blacklist.txt directory\n"
        << "  --alerts-dir <dir>     Alert JSON/image directory\n"
        << "  --output <path|none>   Annotated video (recorded input defaults to outputs/)\n"
        << "  --infer-every <N>      Run the cascade every N frames (default: 3)\n"
        << "  --drpai-freq <1..127>  DRP-AI frequency factor (default: 2)\n"
        << "  --output-layout <channels-first|rows-first>\n"
        << "  --no-alerts            Disable alert files\n"
        << "  --gui                  Show the HDMI/window display (default: off)\n"
        << "  --no-display           Run without a display (default)\n"
        << "  --lens <name>          Lens name sent to smartip_engine (default: lens1)\n"
        << "  --zmq-port <port>      Result publisher port (default: 5557)\n"
        << "  --loop                 Loop recorded input\n"
        << "  --help                 Show this message\n\n"
        << "Environment: ANPR_RTSP (or FR_RTSP) changes the USB input to RTSP.\n"
        << "Commands: a w <plate> | a b <plate> | list | q. Window: q/Esc quits.\n";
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
        else if (take_option_value(index, argc, argv, argument, "--vehicle-dir", value))
        {
            config.vehicle_model = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--plate-dir", value))
        {
            config.plate_model = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--ocr-dir", value))
        {
            config.ocr_model = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--lists-dir", value))
        {
            config.list_directory = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--alerts-dir", value))
        {
            config.alert_directory = value;
        }
        else if (take_option_value(index, argc, argv, argument, "--output", value) ||
                 take_option_value(index, argc, argv, argument, "-o", value))
        {
            config.output_disabled = value == "none";
            config.output = config.output_disabled ? std::string{} : value;
        }
        else if (take_option_value(index, argc, argv, argument, "--infer-every", value))
        {
            if (!parse_integer(value, 1, 1000, config.infer_every_n))
            {
                std::cerr << "[ERROR] --infer-every must be a positive integer.\n";
                return false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--drpai-freq", value))
        {
            if (!parse_integer(value, 1, 127, config.drpai_frequency))
            {
                std::cerr << "[ERROR] --drpai-freq must be in the range 1..127.\n";
                return false;
            }
        }
        else if (take_option_value(index, argc, argv, argument, "--output-layout", value))
        {
            if (value == "channels-first") config.output_layout = anpr::OutputLayout::ChannelsFirst;
            else if (value == "rows-first") config.output_layout = anpr::OutputLayout::RowsFirst;
            else
            {
                std::cerr << "[ERROR] --output-layout must be channels-first or rows-first.\n";
                return false;
            }
        }
        else if (argument == "--no-alerts") config.save_alerts = false;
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
        else if (argument == "--no-display") config.display = false;
        else if (argument == "--loop") config.loop_recording = true;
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
        const std::filesystem::path path = std::filesystem::path(directory) / filename;
        if (!std::filesystem::is_regular_file(path))
        {
            std::cerr << "[ERROR] Missing compiled model object: " << path << "\n";
            return false;
        }
    }
    return true;
}

bool get_drpai_area(int drpai_fd, DrpaiArea& result)
{
    drpai_data_t area{};
    errno = 0;
    if (ioctl(drpai_fd, DRPAI_GET_DRPAI_AREA, &area) == -1)
    {
        std::cerr << "[ERROR] DRPAI_GET_DRPAI_AREA failed: errno=" << errno << "\n";
        return false;
    }
    result.address = area.address;
    result.size = area.size;
    std::cout << "[INFO] DRP-AI area: address=0x" << std::hex << result.address
              << " size=0x" << result.size << std::dec << "\n";
    return result.address != 0;
}

cv::Rect detection_rect(const anpr::Detection& detection, const cv::Size& frame_size)
{
    const int x1 = std::clamp(static_cast<int>(std::floor(detection.x1)), 0, frame_size.width);
    const int y1 = std::clamp(static_cast<int>(std::floor(detection.y1)), 0, frame_size.height);
    const int x2 = std::clamp(static_cast<int>(std::ceil(detection.x2)), 0, frame_size.width);
    const int y2 = std::clamp(static_cast<int>(std::ceil(detection.y2)), 0, frame_size.height);
    return x2 > x1 && y2 > y1 ? cv::Rect(x1, y1, x2 - x1, y2 - y1) : cv::Rect{};
}

std::string vehicle_label(int class_id)
{
    switch (class_id)
    {
        case 1: return "bicycle";
        case 2: return "car";
        case 3: return "motorcycle";
        case 5: return "bus";
        case 7: return "truck";
        default: return "vehicle";
    }
}

anpr::Detection to_global_plate(const anpr::Detection& local, const cv::Rect& vehicle)
{
    anpr::Detection global = local;
    global.x1 += vehicle.x;
    global.x2 += vehicle.x;
    global.y1 += vehicle.y;
    global.y2 += vehicle.y;
    return global;
}

std::string default_recording_output(const std::string& input)
{
    std::filesystem::path source(input);
    std::string stem = source.stem().string();
    if (stem.empty()) stem = "video";
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local_time{};
    localtime_r(&now, &local_time);
    std::ostringstream filename;
    filename << stem << "_anpr_" << std::put_time(&local_time, "%Y%m%d_%H%M%S") << ".mp4";
    return (std::filesystem::path("outputs") / filename.str()).string();
}

bool open_video_writer(const std::string& path, double fps, const cv::Size& size,
                       cv::VideoWriter& writer)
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

cv::Scalar status_color(const anpr::AnprResult& result)
{
    if (!result.confirmed) return cv::Scalar(255, 180, 0);
    if (result.list_status == "whitelist") return cv::Scalar(0, 200, 0);
    if (result.list_status == "blacklist") return cv::Scalar(0, 0, 255);
    return cv::Scalar(0, 180, 255);
}

void draw_results(cv::Mat& frame,
                  const std::vector<anpr::AnprResult>& results,
                  double inference_ms,
                  double frames_per_second)
{
    int recognized = 0;
    for (const anpr::AnprResult& result : results)
    {
        const cv::Scalar color = status_color(result);
        const cv::Rect vehicle = detection_rect(result.vehicle, frame.size());
        if (vehicle.empty()) continue;
        cv::rectangle(frame, vehicle, color, 2);

        std::ostringstream label;
        label << "ID" << result.vehicle.track_id << " " << result.vehicle_class << " "
              << std::fixed << std::setprecision(2) << result.vehicle.confidence;
        if (!result.plate_text.empty())
        {
            label << " | " << result.plate_text;
            if (result.confirmed) label << " [" << result.list_status << "]";
        }
        cv::putText(frame, label.str(), cv::Point(vehicle.x, std::max(20, vehicle.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv::LINE_AA);

        if (result.has_plate)
        {
            const cv::Rect plate = detection_rect(result.plate, frame.size());
            if (!plate.empty()) cv::rectangle(frame, plate, cv::Scalar(255, 0, 255), 2);
        }
        if (result.confirmed) ++recognized;
    }

    std::ostringstream status;
    status << "ANPR | vehicles: " << results.size() << " | plates: " << recognized
           << " | cascade: " << std::fixed << std::setprecision(1) << inference_ms
           << " ms | FPS: " << frames_per_second;
    cv::rectangle(frame, cv::Rect(0, 0, frame.cols, 34), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(frame, status.str(), cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX,
                0.58, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

std::string get_iso_now()
{
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm now_tm;
    gmtime_r(&now_c, &now_tm);
    std::ostringstream ss;
    ss << std::put_time(&now_tm, "%Y-%m-%dT%H:%M:%S.000000+00:00");
    return ss.str();
}

void print_result_json(const anpr::AnprResult& result, std::uint64_t frame_index)
{
    (void)frame_index;
    std::cout << "ANPR_ALERT {\"plate_text\":\"" << result.plate_text
              << "\",\"list_status\":\"" << result.list_status
              << "\",\"confidence\":" << std::fixed << std::setprecision(3) << result.vehicle.confidence
              << ",\"ocr_confidence\":" << std::fixed << std::setprecision(3) << result.ocr_confidence
              << ",\"bbox\":[" << result.vehicle.x1 << "," << result.vehicle.y1
              << "," << result.vehicle.x2 << "," << result.vehicle.y2 << "]"
              << ",\"camera_id\":\"cam-1\""
              << ",\"track_id\":" << result.vehicle.track_id
              << ",\"timestamp\":\"" << get_iso_now() << "\"}\n";
}

void process_terminal_commands(anpr::PlateList& plate_list)
{
    pollfd input{STDIN_FILENO, POLLIN, 0};
    if (poll(&input, 1, 0) <= 0 || (input.revents & POLLIN) == 0)
    {
        return;
    }
    std::string line;
    if (!std::getline(std::cin, line)) return;
    std::istringstream command(line);
    std::string verb;
    command >> verb;
    if (verb == "q")
    {
        stop_requested = true;
    }
    else if (verb == "list")
    {
        std::cout << "Whitelist:";
        for (const auto& plate : plate_list.get_whitelist()) std::cout << " " << plate;
        std::cout << "\nBlacklist:";
        for (const auto& plate : plate_list.get_blacklist()) std::cout << " " << plate;
        std::cout << "\n";
    }
    else if (verb == "a")
    {
        std::string target;
        std::string plate;
        command >> target >> plate;
        if (target == "w" && !plate.empty()) plate_list.add_whitelist(plate);
        else if (target == "b" && !plate.empty()) plate_list.add_blacklist(plate);
        else std::cout << "[CMD] Usage: a w <plate> | a b <plate>\n";
    }
    else if (!verb.empty())
    {
        std::cout << "[CMD] Unknown command: " << verb << "\n";
    }
}

/* Send vehicles and plates to smartip_engine (ZeroMQ) for the RTSP overlay. */
void publish_results(ZmqCoordPublisher& publisher,
                     const std::string& lens,
                     const cv::Size& frame_size,
                     const std::vector<anpr::AnprResult>& results,
                     std::uint64_t frame_index,
                     double frames_per_second)
{
    std::vector<DetectionCoord> coords;
    int recognized = 0;
    bool blacklisted = false;
    for (const anpr::AnprResult& result : results)
    {
        const cv::Scalar bgr = status_color(result);
        char color[8];
        std::snprintf(color, sizeof(color), "#%02X%02X%02X", static_cast<unsigned>(bgr[2]) & 0xFFU,
                      static_cast<unsigned>(bgr[1]) & 0xFFU, static_cast<unsigned>(bgr[0]) & 0xFFU);
        std::string label = result.vehicle_class + " ID" + std::to_string(result.vehicle.track_id);
        if (!result.plate_text.empty())
        {
            label += " " + result.plate_text;
            if (result.confirmed) label += " [" + result.list_status + "]";
        }
        coords.push_back({result.vehicle.x1, result.vehicle.y1, result.vehicle.x2, result.vehicle.y2,
                          result.vehicle.confidence, label, color});
        if (result.has_plate)
        {
            coords.push_back({result.plate.x1, result.plate.y1, result.plate.x2, result.plate.y2,
                              result.plate_confidence, result.plate_text, "#FF00FF"});
        }
        if (result.confirmed) ++recognized;
        blacklisted = blacklisted || (result.confirmed && result.list_status == "blacklist");
    }

    std::ostringstream meta;
    meta << "\"vehicles\":" << results.size() << ",\"plates\":" << recognized
         << ",\"alert_active\":" << (blacklisted ? "true" : "false");
    publisher.publish(lens, "anpr", frame_size.width, frame_size.height, coords,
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
    unsigned long oca_list[16]{};
    OCA_Activate(&oca_list[0]);
#endif

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "RZ/V2N Automatic Number Plate Recognition\n"
              << "[INFO] Pipeline: vehicle YOLO26 -> plate YOLO26 -> CCT OCR\n";

    anpr::VideoSource source;
    if (!source.open(config.input)) return 1;
    std::cout << "[INFO] Input: " << source.description() << "\n";

    if (!model_object_exists(config.vehicle_model) ||
        !model_object_exists(config.plate_model) ||
        !model_object_exists(config.ocr_model))
    {
        std::cerr << "[HINT] Compile the supplied ONNX files as described in README.md.\n";
        return 1;
    }

    const int drpai_fd = open("/dev/drpai0", O_RDWR);
    if (drpai_fd < 0)
    {
        std::cerr << "[ERROR] Cannot open /dev/drpai0: errno=" << errno << "\n";
        return 1;
    }
    DrpaiArea area;
    if (!get_drpai_area(drpai_fd, area))
    {
        close(drpai_fd);
        return 1;
    }
    if (area.size <= anpr::PLATE_DRPAI_MEMORY_OFFSET)
    {
        std::cerr << "[ERROR] DRP-AI memory is smaller than the configured plate-model offset 0x"
                  << std::hex << anpr::PLATE_DRPAI_MEMORY_OFFSET << std::dec << ".\n";
        close(drpai_fd);
        return 1;
    }

    MeraDrpRuntimeWrapper vehicle_runtime;
    MeraDrpRuntimeWrapper plate_runtime;
    if (!vehicle_runtime.LoadModel(config.vehicle_model, area.address) ||
        !plate_runtime.LoadModel(config.plate_model,
                                 area.address + anpr::PLATE_DRPAI_MEMORY_OFFSET))
    {
        std::cerr << "[ERROR] Failed to load one or both detector bundles.\n";
        close(drpai_fd);
        return 1;
    }
    if (vehicle_runtime.GetInputDataType(0) != InOutDataType::FLOAT32 ||
        plate_runtime.GetInputDataType(0) != InOutDataType::FLOAT32)
    {
        std::cerr << "[ERROR] Both detector inputs must be FLOAT32.\n";
        close(drpai_fd);
        return 1;
    }

    anpr::PlateOCR ocr;
    if (!ocr.load(config.ocr_model))
    {
        std::cerr << "[ERROR] Failed to load the CCT CPU model bundle.\n";
        close(drpai_fd);
        return 1;
    }

    std::error_code list_error;
    std::filesystem::create_directories(config.list_directory, list_error);
    if (list_error)
    {
        std::cerr << "[ERROR] Cannot create list directory: " << list_error.message() << "\n";
        close(drpai_fd);
        return 1;
    }
    anpr::PlateList plate_list(config.list_directory);
    anpr::StableTracker tracker;
    std::map<int, std::string> ocr_cache;
    int frame_count = 0;
    anpr::AlertWriter alert_writer(config.alert_directory, anpr::ALERT_COOLDOWN_FRAMES);
    if (config.save_alerts && !alert_writer.prepare())
    {
        std::cerr << "[ERROR] Cannot create alert directory: " << config.alert_directory << "\n";
        close(drpai_fd);
        return 1;
    }

    anpr::OcrStabilizer stabilizer;
    std::map<int, TrackState> track_states;
    std::vector<float> vehicle_input(static_cast<std::size_t>(3) *
                                     anpr::VEHICLE_CONFIG.input_width *
                                     anpr::VEHICLE_CONFIG.input_height);
    std::vector<float> plate_input(static_cast<std::size_t>(3) *
                                   anpr::PLATE_CONFIG.input_width *
                                   anpr::PLATE_CONFIG.input_height);
    std::vector<float> vehicle_output;
    std::vector<float> plate_output;
    std::vector<anpr::TrackedDetection> tracked;
    cv::VideoWriter writer;
    cv::Mat frame;
    bool writer_configured = false;
    bool failed = false;
    std::uint64_t frame_index = 0;
    
    std::future<anpr::OcrResult> async_ocr;
    int async_track_id = -1;
    cv::Rect async_plate_rect;
    anpr::Detection async_best_global;
    float async_best_local_conf = 0.0f;
    std::uint64_t async_frame_index = 0;
    int consecutive_live_failures = 0;
    double last_inference_ms = 0.0;
    double measured_fps = 0.0;
    std::uint64_t fps_frames = 0;
    auto fps_start = Clock::now();
    const double reported_fps = source.frames_per_second();
    const double input_fps = std::isfinite(reported_fps) && reported_fps > 0.0 ? reported_fps : 20.0;

    const std::string window_name = "RZ/V2N ANPR";
    if (config.display) cv::namedWindow(window_name, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    std::cout << "[CMD] a w <plate> | a b <plate> | list | q\n";

    ZmqCoordPublisher publisher;
    publisher.init(config.zmq_port);

    while (!stop_requested)
    {
        const auto loop_start = Clock::now();
        process_terminal_commands(plate_list);
        if (!source.read(frame))
        {
            /* Frame is empty — do NOT call imshow on it (crashes). */
            frame_index++;
            frame_count++;
            if (!source.is_live())
            {
                if (config.loop_recording && source.rewind())
                {
                    tracker.reset();
                    stabilizer.reset();
                    track_states.clear();
                    continue;
                }
                std::cout << "[INFO] End of recorded video.\n";
                break;
            }
            if (++consecutive_live_failures > 100)
            {
                std::cerr << "[ERROR] Live input stopped producing frames.\n";
                failed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        consecutive_live_failures = 0;

        if (!writer_configured)
        {
            if (config.output.empty() && !config.output_disabled && !source.is_live())
                config.output = default_recording_output(config.input);
            if (!config.output.empty())
            {
                if (!open_video_writer(config.output, input_fps, frame.size(), writer))
                {
                    std::cerr << "[ERROR] Cannot open output video: " << config.output << "\n";
                    failed = true;
                    break;
                }
                std::cout << "[INFO] Saving annotated video: " << config.output << "\n";
            }
            writer_configured = true;
        }

        const cv::Mat clean_frame = frame.clone();
        if (frame_index % static_cast<std::uint64_t>(config.infer_every_n) == 0)
        {
            const auto inference_start = Clock::now();
            const anpr::LetterboxInfo vehicle_letterbox =
                anpr::preprocess_yolo(clean_frame, vehicle_input.data(), anpr::VEHICLE_CONFIG);
            vehicle_runtime.SetInput(0, vehicle_input.data());
            vehicle_runtime.Run(config.drpai_frequency);
            const std::size_t expected_vehicle = static_cast<std::size_t>(
                anpr::VEHICLE_CONFIG.output_features * anpr::VEHICLE_CONFIG.output_predictions);
            if (!anpr::collect_output(vehicle_runtime, 0, expected_vehicle,
                                      "vehicle YOLO26", vehicle_output))
            {
                failed = true;
                break;
            }

            config.output_layout = anpr::OutputLayout::ChannelsFirst;

            std::vector<anpr::Detection> vehicles = anpr::decode_yolo(
                vehicle_output.data(), vehicle_output.size(), vehicle_letterbox,
                anpr::VEHICLE_CONFIG, config.output_layout);
            vehicles.erase(std::remove_if(vehicles.begin(), vehicles.end(), [](const anpr::Detection& item) {
                return item.class_id < anpr::FIRST_VEHICLE_CLASS ||
                       item.class_id > anpr::LAST_VEHICLE_CLASS;
            }), vehicles.end());
            tracked = tracker.update(vehicles);

            for (const anpr::TrackedDetection& vehicle : tracked)
            {
                TrackState& state = track_states[vehicle.track_id];
                state.result.vehicle = vehicle;
                state.result.vehicle_class = vehicle_label(vehicle.class_id);
                state.last_seen_frame = frame_index;
            }

            std::vector<anpr::TrackedDetection> plate_candidates = tracked;
            std::sort(plate_candidates.begin(), plate_candidates.end(), [](const auto& left, const auto& right) {
                return (left.x2 - left.x1) * (left.y2 - left.y1) >
                       (right.x2 - right.x1) * (right.y2 - right.y1);
            });
            if (plate_candidates.size() > anpr::MAX_VEHICLES_FOR_PLATE_INFERENCE)
                plate_candidates.resize(anpr::MAX_VEHICLES_FOR_PLATE_INFERENCE);

            int ocr_this_frame = 0;
            for (const anpr::TrackedDetection& vehicle : plate_candidates)
            {
                if (ocr_this_frame >= 1) break; // Limit to 1 OCR per cascade to prevent stuttering
                if (!stabilizer.should_ocr(vehicle.track_id)) continue;

                const cv::Rect vehicle_rect = detection_rect(vehicle, clean_frame.size());
                if (vehicle_rect.area() < 100) continue;
                const cv::Mat vehicle_crop = clean_frame(vehicle_rect);
                const anpr::LetterboxInfo plate_letterbox =
                    anpr::preprocess_yolo(vehicle_crop, plate_input.data(), anpr::PLATE_CONFIG);
                plate_runtime.SetInput(0, plate_input.data());
                plate_runtime.Run(config.drpai_frequency);
                const std::size_t expected_plate = static_cast<std::size_t>(
                    anpr::PLATE_CONFIG.output_features * anpr::PLATE_CONFIG.output_predictions);
                if (!anpr::collect_output(plate_runtime, 0, expected_plate,
                                          "plate YOLO26", plate_output))
                {
                    failed = true;
                    break;
                }
                std::vector<anpr::Detection> plates = anpr::decode_yolo(
                    plate_output.data(), plate_output.size(), plate_letterbox,
                    anpr::PLATE_CONFIG, config.output_layout);
                if (plates.empty()) continue;

                const anpr::Detection best_local = *std::max_element(
                    plates.begin(), plates.end(), [](const auto& left, const auto& right) {
                        return left.confidence < right.confidence;
                    });
                const anpr::Detection best_global = to_global_plate(best_local, vehicle_rect);
                const cv::Rect plate_rect = detection_rect(best_global, clean_frame.size());
                if (plate_rect.area() <= 10) continue;

                // If a background OCR job is currently running, skip submitting a new one
                if (async_ocr.valid() && async_ocr.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    continue;
                }

                // If a background OCR job just finished, process its results!
                if (async_ocr.valid() && async_ocr.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                    const anpr::OcrResult ocr_result = async_ocr.get();
                    stabilizer.observe(async_track_id, ocr_result.text, ocr_result.confidence,
                                       async_frame_index, static_cast<float>(async_plate_rect.width));
                    
                    if (track_states.find(async_track_id) != track_states.end()) {
                        const auto stable_plate = stabilizer.plate_for(async_track_id);
                        TrackState& state = track_states.at(async_track_id);
                        state.result.has_plate = true;
                        state.result.plate = async_best_global;
                        state.result.plate_confidence = async_best_local_conf;
                        state.result.ocr_confidence = ocr_result.confidence;
                        state.result.character_confidences = ocr_result.char_confidences;
                        state.result.plate_text = stable_plate.first;
                        state.result.confirmed = stable_plate.second;
                        state.result.list_status = stable_plate.second
                            ? plate_list.check(stable_plate.first)
                            : "unknown";
                    }
                }

                // Start a new background OCR job!
                stabilizer.note_submit(vehicle.track_id);
                ocr_this_frame++;
                
                async_track_id = vehicle.track_id;
                async_plate_rect = plate_rect;
                async_best_global = best_global;
                async_best_local_conf = best_local.confidence;
                async_frame_index = frame_index;
                
                // Copy the crop because the frame buffer will be overwritten
                cv::Mat async_crop = clean_frame(plate_rect).clone();
                async_ocr = std::async(std::launch::async, [&ocr, async_crop]() {
                    return ocr.read(async_crop);
                });
            }
            if (failed) break;
            last_inference_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - inference_start).count();
            stabilizer.prune(frame_index);
        }
        else
        {
            tracked = tracker.coast();
            for (const anpr::TrackedDetection& vehicle : tracked)
            {
                auto state = track_states.find(vehicle.track_id);
                if (state != track_states.end())
                {
                    state->second.result.vehicle = vehicle;
                    state->second.result.vehicle_class = vehicle_label(vehicle.class_id);
                    state->second.last_seen_frame = frame_index;
                }
            }
        }

        std::vector<anpr::AnprResult> results;
        results.reserve(tracked.size());
        for (const anpr::TrackedDetection& vehicle : tracked)
        {
            auto state = track_states.find(vehicle.track_id);
            if (state != track_states.end())
            {
                if (state->second.result.confirmed)
                {
                    state->second.result.list_status =
                        plate_list.check(state->second.result.plate_text);
                }
                results.push_back(state->second.result);
            }
        }
        for (auto state = track_states.begin(); state != track_states.end();)
        {
            if (frame_index > state->second.last_seen_frame &&
                frame_index - state->second.last_seen_frame > anpr::TRACK_STATE_TTL_FRAMES)
                state = track_states.erase(state);
            else
                ++state;
        }

        ++fps_frames;
        const double fps_elapsed = std::chrono::duration<double>(Clock::now() - fps_start).count();
        if (fps_elapsed >= 1.0)
        {
            measured_fps = fps_frames / fps_elapsed;
            fps_frames = 0;
            fps_start = Clock::now();
        }
        publish_results(publisher, config.lens, frame.size(), results, frame_index, measured_fps);
        draw_results(frame, results, last_inference_ms, measured_fps);

        for (const anpr::AnprResult& result : results)
        {
            TrackState& state = track_states.at(result.vehicle.track_id);
            if (result.confirmed && !state.published)
            {
                print_result_json(result, frame_index);
                if (config.save_alerts)
                {
                    const auto saved = alert_writer.save_if_due(clean_frame, frame, result, frame_index);
                    if (saved) std::cout << "[ALERT] Saved " << *saved << "\n";
                }
                state.published = true;
            }
        }

        if (writer.isOpened()) writer.write(frame);
        ++frame_index;

        int key = -1;
        if (config.display)
        {
            cv::imshow(window_name, frame);
            int wait_ms = 1;
            if (!source.is_live())
            {
                const double loop_ms = std::chrono::duration<double, std::milli>(
                    Clock::now() - loop_start).count();
                wait_ms = std::max(1, static_cast<int>(1000.0 / input_fps - loop_ms));
            }
            key = cv::waitKey(wait_ms) & 0xFF;
        }
        if (key == 'q' || key == 27) break;
    }

    if (writer.isOpened())
    {
        writer.release();
        std::cout << "[INFO] Output saved: " << config.output << "\n";
    }
    source.release();
    if (config.display) cv::destroyAllWindows();
    close(drpai_fd);
    std::cout << "[INFO] Processed frames: " << frame_index << "\n"
              << "[INFO] Application end.\n";
    return failed ? 1 : 0;
}
