#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include <opencv2/core.hpp>

#include "tracker.h"
#include "yolov8.h"

using namespace fire_smoke;

static void set_channels_first(std::vector<float>& output, int prediction, int feature, float value)
{
    output[static_cast<std::size_t>(feature) * OUTPUT_PREDICTIONS + prediction] = value;
}

static bool near(float left, float right, float tolerance = 0.01F)
{
    return std::fabs(left - right) <= tolerance;
}

int main()
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
    std::vector<float> input(3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT);
    const LetterboxInfo letterbox = preprocess_yolov8(frame, input.data());
    assert(near(letterbox.scale, 0.5F));
    assert(letterbox.pad_x == 0);
    assert(letterbox.pad_y == 40);
    assert(near(input[0], 114.0F / 255.0F));

    std::vector<float> output(OUTPUT_ELEMENTS, 0.0F);
    /* Fire candidate maps to [220,160,420,320] in the 640x480 source. */
    set_channels_first(output, 0, 0, 160.0F);
    set_channels_first(output, 0, 1, 160.0F);
    set_channels_first(output, 0, 2, 100.0F);
    set_channels_first(output, 0, 3, 80.0F);
    set_channels_first(output, 0, 4, 0.90F);
    set_channels_first(output, 0, 5, 0.10F);

    /* Same-class overlap must be removed by NMS. */
    set_channels_first(output, 1, 0, 161.0F);
    set_channels_first(output, 1, 1, 160.0F);
    set_channels_first(output, 1, 2, 100.0F);
    set_channels_first(output, 1, 3, 80.0F);
    set_channels_first(output, 1, 4, 0.80F);

    /* Same box but another class remains because NMS is class-aware. */
    set_channels_first(output, 2, 0, 160.0F);
    set_channels_first(output, 2, 1, 160.0F);
    set_channels_first(output, 2, 2, 100.0F);
    set_channels_first(output, 2, 3, 80.0F);
    set_channels_first(output, 2, 5, 0.85F);

    const auto detections = decode_yolov8(output.data(), output.size(), letterbox);
    assert(detections.size() == 2);
    assert(detections[0].class_id == 0);
    assert(near(detections[0].x1, 220.0F));
    assert(near(detections[0].y1, 160.0F));
    assert(near(detections[0].x2, 420.0F));
    assert(near(detections[0].y2, 320.0F));
    assert(detections[1].class_id == 1);

    StableTracker tracker;
    auto tracks = tracker.update({detections[0]});
    assert(tracks.size() == 1);
    const int track_id = tracks[0].track_id;
    Detection moved = detections[0];
    moved.x1 += 5.0F;
    moved.x2 += 5.0F;
    moved.confidence = 0.80F;
    tracks = tracker.update({moved});
    assert(tracks.size() == 1);
    assert(tracks[0].track_id == track_id);
    assert(tracks[0].class_id == 0);
    assert(near(tracks[0].confidence, 0.85F));
    assert(tracker.coast().size() == 1);

    std::cout << "PASS: letterbox, YOLOv8 decode, class-aware NMS, and stable tracking\n";
    return 0;
}
