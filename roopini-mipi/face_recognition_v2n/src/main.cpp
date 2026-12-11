/***********************************************************************************************************************
* Copyright (C) 2024 Renesas Electronics Corporation. All rights reserved.
* File Name    : main.cpp
* Description  : RZ/V2N automatic Face Recognition.
*   Based on Q02_face_authentication (OpenCV + DRP-AI, no PreRuntime/wayland),
*   with a YOLOv5-Face detector added for AUTOMATIC detection:
*
*     MIPI/RTSP/USB -> YOLOv5-Face (DRP-AI) -> crop -> FaceNet (DRP-AI, Q02 recipe)
*              -> SQLite gallery (cosine+euclidean) -> temporal voting -> name.
*
*   Keys (focus the video window):  a = enrol (type name in terminal) | l = list | q = quit
***********************************************************************************************************************/
#include <builtin_fp16.h>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <cstring>
#include <unistd.h>
#include <linux/drpai.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <tuple>
#include <thread>
#include <atomic>
#include <mutex>

#include "opencv2/opencv.hpp"
#include "opencv2/highgui.hpp"

#include "MeraDrpRuntimeWrapper.h"
#include "define.h"
#include "yolov5face.h"
#include "facenet.h"
#include "gallery.h"
#include "tracker.h"
#include "mipi_input.h"
#include "zmq_publisher.h"

/*****************************************
* Globals
******************************************/
MeraDrpRuntimeWrapper yolo_rt;       /* YOLOv5-Face */
MeraDrpRuntimeWrapper facenet_rt;    /* FaceNet     */
static int32_t drpai_freq;
static std::string gstreamer_pipeline;

static Gallery      gallery;
static FaceNet*     facenet = nullptr;
static FaceTracker  tracker;
static std::vector<float> yolo_out;   /* fp32 staging of detector output */

static const cv::Scalar GREEN(0,255,0), RED(0,0,255), WHITE(255,255,255);

/* ---- terminal command channel ----
 * The video window shows on the board's monitor, but control is over SSH, so
 * OpenCV waitKey (which only sees a keyboard attached to the board) can't be
 * used to enrol. This background thread reads commands from the SSH terminal:
 *   enroll <name>  (or  e <name>)  -> enrol the largest face in the current frame
 *   list           (or  l)         -> print enrolled names
 *   quit           (or  q)         -> exit
 */
static std::mutex        g_cmd_mtx;
static std::string       g_enroll_name;          /* non-empty => enrol request */
static std::atomic<bool> g_want_list{false};
static std::atomic<bool> g_want_quit{false};

static void stdin_command_thread()
{
    std::cout << "[CMD] terminal ready: 'enroll <name>' | 'list' | 'quit'\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line))
    {
        size_t s = line.find_first_not_of(" \t");
        if (s == std::string::npos) continue;
        size_t e = line.find_last_not_of(" \t");
        line = line.substr(s, e - s + 1);

        if (line == "quit" || line == "q") { g_want_quit = true; break; }
        else if (line == "list" || line == "l") { g_want_list = true; }
        else if (line.rfind("enroll ", 0) == 0 || line.rfind("e ", 0) == 0)
        {
            std::string name = line.substr(line.find(' ') + 1);
            size_t ns = name.find_first_not_of(" \t");
            if (ns == std::string::npos) { std::cout << "[CMD] usage: enroll <name>\n" << std::flush; continue; }
            name = name.substr(ns);
            { std::lock_guard<std::mutex> lk(g_cmd_mtx); g_enroll_name = name; }
            std::cout << "[CMD] enrolling largest face as '" << name << "'...\n" << std::flush;
        }
        else std::cout << "[CMD] commands: enroll <name> | list | quit\n" << std::flush;
    }
}

/*****************************************
* DRP-AI helpers (from Q02)
******************************************/
uint64_t get_drpai_start_addr(int drpai_fd)
{
    drpai_data_t d; errno = 0;
    if (ioctl(drpai_fd, DRPAI_GET_DRPAI_AREA, &d) == -1)
    { std::cerr << "[ERROR] DRP-AI area errno=" << errno << "\n"; return 0; }
    fprintf(stderr, "[INFO] DRP-AI reserved area: addr=0x%llx size=0x%llx (%llu MB)\n",
            (unsigned long long)d.address, (unsigned long long)d.size,
            (unsigned long long)(d.size >> 20));
    return d.address;
}

static double timedifference_msec(struct timespec t0, struct timespec t1)
{ return (t1.tv_sec-t0.tv_sec)*1000.0 + (t1.tv_nsec-t0.tv_nsec)/1000000.0; }

std::string query_device_status(std::string device_type)
{
    std::string port=""; FILE* pipe=popen("v4l2-ctl --list-devices","r"); if(!pipe) return port;
    char buf[128];
    while (fgets(buf,sizeof(buf),pipe)) { std::string s(buf);
        if (s.find(device_type)!=std::string::npos){ fgets(buf,sizeof(buf),pipe); port=std::string(buf); break; } }
    pclose(pipe); return port;
}

/* Build the capture pipeline from a source string:
 *   "MIPI"           -> MIPI camera (auto-detected /dev/video0fr)   [default]
 *   "/dev/video0fr"  -> MIPI camera, ISP output opened directly
 *   "*.sock"         -> MIPI frames shared by smartip_engine (/tmp/gst_shm/lens1_raw.sock)
 *   "USB"            -> USB camera (auto-detected /dev/videoN)
 *   "rtsp://..."     -> RTSP stream
 * Env FR_RTSP overrides to RTSP when the source is USB.
 */
int build_pipeline(std::string source)
{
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
        gstreamer_pipeline = mipi_input::build_pipeline(source);
        std::cout << "[INFO] Input: MIPI camera " << source << "\n"
                  << "[INFO] GStreamer pipeline: " << gstreamer_pipeline << "\n";
        return 0;
    }

    /* RTSP if the source (or FR_RTSP env) is an rtsp URL */
    std::string rtsp;
    if (source.rfind("rtsp://", 0) == 0) rtsp = source;
    else { const char* e = getenv("FR_RTSP"); if (e && strlen(e) > 0) rtsp = e; }

    if (!rtsp.empty())
    {
        gstreamer_pipeline = "rtspsrc location=" + rtsp +
            " latency=100 ! rtph264depay ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=2";
        std::cout << "[INFO] Input: RTSP " << rtsp << "\n";
        return 0;
    }

    /* USB camera — same pipeline the proven R02/intrusion app uses */
    std::string port = query_device_status("usb");
    if (port == "") { std::cerr << "[ERROR] USB camera not connected (and no FR_RTSP set).\n"; return -1; }
    /* strip stray whitespace/newline from the v4l2-ctl device path */
    while (!port.empty() && (port.back()=='\n' || port.back()=='\r' || port.back()==' ' || port.back()=='\t')) port.pop_back();
    size_t p = port.find("/dev/video");
    if (p != std::string::npos) port = port.substr(p);
    gstreamer_pipeline = "v4l2src device=" + port +
        " io-mode=dmabuf ! video/x-raw, width=640, height=480 ,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=2 sync=false";
    std::cout << "[INFO] Input: USB camera " << port << "\n";
    return 0;
}

/* Collect detector output(0) into fp32 yolo_out; returns detection-row count. */
int collect_yolo_output()
{
    std::tuple<InOutDataType, void*, int64_t> o = yolo_rt.GetOutput(0);
    int64_t cnt = std::get<2>(o);
    if ((int64_t)yolo_out.size() < cnt) yolo_out.resize(cnt);
    if (InOutDataType::FLOAT16 == std::get<0>(o))
    { uint16_t* p=(uint16_t*)std::get<1>(o);
      for (int64_t i=0;i<cnt;i++) yolo_out[i]=__extendXfYf2__<uint16_t,uint16_t,10,float,uint32_t,23>(p[i]); }
    else if (InOutDataType::FLOAT32 == std::get<0>(o))
    { float* p=(float*)std::get<1>(o); for (int64_t i=0;i<cnt;i++) yolo_out[i]=p[i]; }
    else { std::cerr << "[ERROR] detector output not float\n"; return -1; }
    return (int)(cnt / DET_ROW_STRIDE);
}

/* Clamp + expand a box, crop from frame (BGR). */
static cv::Mat crop_face(const cv::Mat& frame, float x1, float y1, float x2, float y2, float margin=0.15f)
{
    float w = x2-x1, h = y2-y1;
    int cx1 = std::max(0, (int)(x1 - w*margin));
    int cy1 = std::max(0, (int)(y1 - h*margin));
    int cx2 = std::min(frame.cols, (int)(x2 + w*margin));
    int cy2 = std::min(frame.rows, (int)(y2 + h*margin));
    if (cx2 <= cx1 || cy2 <= cy1) return cv::Mat();
    return frame(cv::Rect(cx1, cy1, cx2-cx1, cy2-cy1)).clone();
}

/* Pad the frame to a square (black below/right). The detector input is square, so resizing a
 * 16:9 frame directly would squeeze the faces. */
static cv::Mat pad_to_square(const cv::Mat& frame)
{
    const int side = std::max(frame.cols, frame.rows);
    cv::Mat square;
    cv::copyMakeBorder(frame, square, 0, side - frame.rows, 0, side - frame.cols,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return square;
}

/* Send the faces to smartip_engine (ZeroMQ) for the RTSP overlay. */
static void publish_results(ZmqCoordPublisher& publisher, const std::string& lens, const cv::Size& size,
                            const std::vector<TrackResult>& results, int frame_count, float fps)
{
    std::vector<DetectionCoord> coords;
    int known = 0;
    for (const auto& r : results)
    {
        coords.push_back({ (float)r.x1, (float)r.y1, (float)r.x2, (float)r.y2, (float)r.confidence,
                           r.name, r.is_known ? "#00FF00" : "#FF0000" });
        if (r.is_known) known++;
    }
    publisher.publish(lens, "face_recog", size.width, size.height, coords, frame_count, fps,
                      "\"faces\":" + std::to_string(results.size()) + ",\"known\":" + std::to_string(known));
}

int main(int argc, char** argv)
{
    #ifdef V2H
    unsigned long OCA_list[16]; for(int i=0;i<16;i++) OCA_list[i]=0; OCA_Activate(&OCA_list[0]);
    #endif
    std::cout << "RZ/V2N Automatic Face Recognition\n";

    /* Args:  ./face_recognition [MIPI | /dev/video0fr | /tmp/gst_shm/lens1_raw.sock | USB | rtsp://...]
     *                           [--gui] [--lens=lens1] [--zmq-port=5557] [--drpai_freq=N]
     * Default input = MIPI camera, no window. */
    std::string source = "MIPI";
    std::string lens = "lens1";
    int zmq_port = 5557;
    bool display = false;
    drpai_freq = DRPAI_FREQ_DEFAULT;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "MIPI" || a == "USB" || a.rfind("rtsp://", 0) == 0 || mipi_input::is_mipi_source(a)) source = a;
        else if (a == "--gui") display = true;
        else if (a.rfind("--lens=", 0) == 0) lens = a.substr(7);
        else if (a.rfind("--zmq-port=", 0) == 0) zmq_port = atoi(a.substr(11).c_str());
        else if (a.rfind("--drpai_freq=", 0) == 0)
        { int f = atoi(a.substr(13).c_str()); if (f >= 1 && f <= 127) drpai_freq = f; }
        else { std::cerr << "[ERROR] Invalid argument: " << a << "\n"; return -1; }
    }
    std::cout << "[INFO] usage: ./face_recognition [MIPI | /dev/video0fr | *.sock | USB | rtsp://...] "
                 "[--gui] [--lens=lens1] [--zmq-port=5557] [--drpai_freq=N]\n";
    std::cout << "[INFO] DRP-AI freq " << drpai_freq << "\n";

    if (build_pipeline(source) != 0) return -1;

    int drpai_fd = open("/dev/drpai0", O_RDWR);
    if (drpai_fd < 0){ std::cerr << "[ERROR] open drpai0\n"; return -1; }
    uint64_t mem = get_drpai_start_addr(drpai_fd);
    if (mem == 0){ std::cerr << "[ERROR] drpai mem\n"; return -1; }

    /* Two DRP-AI models at non-overlapping bases */
    fprintf(stderr, "[INFO] detector base=0x%llx  facenet base=0x%llx (offset 0x%llx)\n",
            (unsigned long long)mem,
            (unsigned long long)(mem + FACENET_DRPAI_MEM_OFFSET),
            (unsigned long long)FACENET_DRPAI_MEM_OFFSET);
    if (!yolo_rt.LoadModel(det_model_dir, mem))
    { std::cerr << "[ERROR] load " << det_model_dir << "\n"; return -1; }
    if (!facenet_rt.LoadModel(rec_model_dir, mem + FACENET_DRPAI_MEM_OFFSET))
    { std::cerr << "[ERROR] load " << rec_model_dir << " (check FACENET_DRPAI_MEM_OFFSET)\n"; return -1; }
    std::cout << "[INFO] models loaded\n";

    facenet = new FaceNet(&facenet_rt, drpai_freq);
    if (!gallery.open(gallery_db)) return -1;

    cv::VideoCapture cap(gstreamer_pipeline, cv::CAP_GSTREAMER);
    if (!cap.isOpened()){ std::cerr << "[ERROR] cannot open stream\n"; return -1; }

    const std::string win = "Face Recognition (enrol/list/quit from terminal)";
    if (display) cv::namedWindow(win, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);

    ZmqCoordPublisher publisher;
    publisher.init(zmq_port);
    int frame_count = 0;
    int read_failures = 0;

    /* control from the SSH terminal (see stdin_command_thread) */
    std::thread(stdin_command_thread).detach();

    static float det_in[3 * DET_MODEL_IN_W * DET_MODEL_IN_H];
    cv::Mat frame, last_frame;
    std::vector<FaceDet> last_faces;   /* in frame coords, for enrolment */

    while (true)
    {
        struct timespec loop_start, loop_end;
        timespec_get(&loop_start, TIME_UTC);
        if (!cap.read(frame) || frame.empty())
        {
            if (g_want_quit) break;
            if (++read_failures > 100) { std::cerr << "[ERROR] Camera stopped producing frames\n"; break; }
            usleep(10000);
            continue;
        }
        read_failures = 0;
        const cv::Mat det_frame = pad_to_square(frame);
        float sx = (float)det_frame.cols / DET_MODEL_IN_W;
        float sy = (float)det_frame.rows / DET_MODEL_IN_H;

        /* ---- detect (DRP-AI) ---- */
        yolov5face_preprocess(det_frame, det_in);
        yolo_rt.SetInput(0, det_in);
        yolo_rt.Run(drpai_freq);
        int rows = collect_yolo_output();
        std::vector<FaceDet> faces_640 = (rows > 0) ? yolov5face_decode(yolo_out.data(), rows)
                                                     : std::vector<FaceDet>();

        /* scale boxes/landmarks to frame coords */
        std::vector<FaceDet> faces;
        for (auto f : faces_640)
        {
            f.x1*=sx; f.x2*=sx; f.y1*=sy; f.y2*=sy;
            for (int k=0;k<NUM_KPS;k++){ f.kps[k*2]*=sx; f.kps[k*2+1]*=sy; }
            faces.push_back(f);
        }
        last_faces = faces; last_frame = frame.clone();

        /* ---- recognise each face (DRP-AI FaceNet + gallery) ---- */
        std::vector<TBox> dets; std::vector<TObs> obs;
        int processed = 0;
        for (auto& f : faces)
        {
            dets.push_back(TBox{ f.x1, f.y1, f.x2, f.y2 });
            if (gallery.size() > 0 && processed < MAX_FACES_PER_FRAME)
            {
                cv::Mat crop = crop_face(frame, f.x1, f.y1, f.x2, f.y2);
                std::vector<float> emb = crop.empty() ? std::vector<float>() : facenet->embed(crop);
                if (!emb.empty()) { MatchResult m = gallery.match(emb); obs.push_back(TObs{ m.name, m.confidence, true }); }
                else obs.push_back(TObs{ "", 0.0f, false });
                processed++;
            }
            else obs.push_back(TObs{ "", 0.0f, false });
        }
        std::vector<TrackResult> results = tracker.update(dets, obs);

        timespec_get(&loop_end, TIME_UTC);
        publish_results(publisher, lens, frame.size(), results, frame_count++,
                        (float)(1000.0 / std::max(1.0, timedifference_msec(loop_start, loop_end))));

        /* ---- draw ---- */
        for (auto& r : results)
        {
            cv::Scalar col = r.is_known ? GREEN : RED;
            cv::rectangle(frame, cv::Point((int)r.x1,(int)r.y1), cv::Point((int)r.x2,(int)r.y2), col, 2);
            std::string label = r.name;
            if (r.confidence > 0) { char b[32]; snprintf(b,sizeof(b)," %.2f", r.confidence); label += b; }
            cv::putText(frame, label, cv::Point((int)r.x1,(int)r.y1-8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, col, 2);
        }
        cv::putText(frame, "enrolled: " + std::to_string(gallery.persons().size()),
                    cv::Point(10,25), cv::FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2);

        int key = -1;
        if (display)
        {
            cv::imshow(win, frame);
            key = cv::waitKey(1) & 0xFF;   /* board-keyboard shortcuts (optional) */
        }

        /* ---- handle terminal commands (SSH) and window keys ---- */
        if (g_want_quit || key == 'q' || key == 27) break;

        if (g_want_list.exchange(false) || key == 'l')
        { auto ps = gallery.persons(); std::cout << "[INFO] enrolled: "; for(auto&s:ps) std::cout<<s<<" "; std::cout<<"\n" << std::flush; }

        if (key == 'a')
            std::cout << "[HINT] over SSH, type 'enroll <name>' in the terminal\n" << std::flush;

        std::string enroll_name;
        { std::lock_guard<std::mutex> lk(g_cmd_mtx); enroll_name.swap(g_enroll_name); }
        if (!enroll_name.empty())
        {
            /* enrol the largest face in the last frame */
            if (last_faces.empty()) { std::cout << "[WARN] no face detected to enrol\n" << std::flush; continue; }
            size_t bi=0; float ba=-1;
            for (size_t i=0;i<last_faces.size();i++)
            { float a=(last_faces[i].x2-last_faces[i].x1)*(last_faces[i].y2-last_faces[i].y1); if(a>ba){ba=a;bi=i;} }
            cv::Mat crop = crop_face(last_frame, last_faces[bi].x1, last_faces[bi].y1,
                                     last_faces[bi].x2, last_faces[bi].y2);
            std::vector<float> emb = crop.empty() ? std::vector<float>() : facenet->embed(crop);
            if (!emb.empty())
            { gallery.enroll(enroll_name, emb);
              std::cout << "[INFO] enrolled '" << enroll_name << "'  (total persons: "
                        << gallery.persons().size() << ")\n" << std::flush; }
            else std::cout << "[WARN] enrol failed (bad crop)\n" << std::flush;
        }
    }

    if (drpai_fd > 0) close(drpai_fd);
    if (facenet) { delete facenet; facenet = nullptr; }
    if (display) cv::destroyAllWindows();
    std::cout << "[INFO] Application End\n";
    return 0;
}
