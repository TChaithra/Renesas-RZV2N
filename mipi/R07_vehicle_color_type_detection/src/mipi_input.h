/***********************************************************************************************************************
* File Name    : mipi_input.h
* Description  : MIPI camera input for RZ/V2N, based on the R02_intrusion_detection_mipi reference.
*
*   Two MIPI sources are supported. Both deliver 16:9 BGR frames, scaled in hardware:
*     1. /dev/video0fr, /dev/video1fr   Renesas ISP output, opened directly (NV12 1920x1080 -> VSPM -> BGR)
*     2. /tmp/gst_shm/lens1_raw.sock    Shared memory from smartip_engine (already BGR 640x360)
*
*   Use 2 when smartip_engine is running, because the engine then owns the camera device.
***********************************************************************************************************************/
#ifndef MIPI_INPUT_H
#define MIPI_INPUT_H

#include <string>
#include <unistd.h>

namespace mipi_input
{

/* Frame size given to the application. smartip_engine publishes exactly this size. */
constexpr int FRAME_WIDTH = 640;
constexpr int FRAME_HEIGHT = 360;

/* ISP output format. */
constexpr int SENSOR_WIDTH = 1920;
constexpr int SENSOR_HEIGHT = 1080;

inline bool ends_with(const std::string& value, const std::string& suffix)
{
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool is_shm_socket(const std::string& source)
{
    return ends_with(source, ".sock");
}

inline bool is_isp_device(const std::string& source)
{
    return source.rfind("/dev/video", 0) == 0 && ends_with(source, "fr");
}

inline bool is_mipi_source(const std::string& source)
{
    return is_shm_socket(source) || is_isp_device(source);
}

/* Return the first ISP output node, or an empty string if there is none. */
inline std::string find_camera()
{
    for (const char* device : {"/dev/video0fr", "/dev/video1fr"})
    {
        if (0 == access(device, F_OK))
        {
            return device;
        }
    }
    return "";
}

/* GStreamer pipeline for a source accepted by is_mipi_source(). */
inline std::string build_pipeline(const std::string& source)
{
    const std::string bgr_caps = "video/x-raw,format=BGR,width=" + std::to_string(FRAME_WIDTH) +
                                 ",height=" + std::to_string(FRAME_HEIGHT);
    const std::string sink = " ! appsink drop=true max-buffers=1 sync=false";

    if (is_shm_socket(source))
    {
        return "shmsrc socket-path=" + source + " do-timestamp=true is-live=true ! " + bgr_caps + sink;
    }
    return "v4l2src device=" + source + " io-mode=dmabuf ! "
           "video/x-raw,format=NV12,width=" + std::to_string(SENSOR_WIDTH) +
           ",height=" + std::to_string(SENSOR_HEIGHT) + " ! "
           "vspmfilter dmabuf-use=true outbuf-alloc=true ! " + bgr_caps + sink;
}

}  // namespace mipi_input

#endif  // MIPI_INPUT_H
