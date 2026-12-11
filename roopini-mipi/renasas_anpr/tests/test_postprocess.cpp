#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include <opencv2/core.hpp>

#include "stabilizer.h"
#include "tracker.h"
#include "yolo.h"

using namespace anpr;

static void set_channels_first(std::vector<float>& output,
                               const ModelConfig& config,
                               int prediction,
                               int feature,
                               float value)
{
    output[static_cast<std::size_t>(feature) * config.output_predictions + prediction] = value;
}

static bool near(float left, float right, float tolerance = 0.01F)
{
    return std::fabs(left - right) <= tolerance;
}

int main()
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
    std::vector<float> input(3 * VEHICLE_CONFIG.input_width * VEHICLE_CONFIG.input_height);
    const LetterboxInfo letterbox = preprocess_yolo(frame, input.data(), VEHICLE_CONFIG);
    assert(near(letterbox.scale, 1.0F));
    assert(letterbox.pad_x == 0);
    assert(letterbox.pad_y == 80);
    assert(near(input[0], 114.0F / 255.0F));

    std::vector<float> output(
        VEHICLE_CONFIG.output_features * VEHICLE_CONFIG.output_predictions, 0.0F);
    /* Source [220,160,420,320] maps to model cx=320, cy=320, w=200, h=160. */
    set_channels_first(output, VEHICLE_CONFIG, 0, 0, 320.0F);
    set_channels_first(output, VEHICLE_CONFIG, 0, 1, 320.0F);
    set_channels_first(output, VEHICLE_CONFIG, 0, 2, 200.0F);
    set_channels_first(output, VEHICLE_CONFIG, 0, 3, 160.0F);
    set_channels_first(output, VEHICLE_CONFIG, 0, 4, 0.90F);

    /* Same-class overlap is suppressed. */
    set_channels_first(output, VEHICLE_CONFIG, 1, 0, 322.0F);
    set_channels_first(output, VEHICLE_CONFIG, 1, 1, 320.0F);
    set_channels_first(output, VEHICLE_CONFIG, 1, 2, 200.0F);
    set_channels_first(output, VEHICLE_CONFIG, 1, 3, 160.0F);
    set_channels_first(output, VEHICLE_CONFIG, 1, 4, 0.80F);

    /* Same box, class 1 remains because NMS is class-aware. */
    set_channels_first(output, VEHICLE_CONFIG, 2, 0, 320.0F);
    set_channels_first(output, VEHICLE_CONFIG, 2, 1, 320.0F);
    set_channels_first(output, VEHICLE_CONFIG, 2, 2, 200.0F);
    set_channels_first(output, VEHICLE_CONFIG, 2, 3, 160.0F);
    set_channels_first(output, VEHICLE_CONFIG, 2, 5, 0.85F);

    const auto detections = decode_yolo(output.data(), output.size(), letterbox, VEHICLE_CONFIG);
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
    assert(tracks.size() == 1 && tracks[0].track_id == track_id);
    assert(near(tracks[0].confidence, 0.85F));

    assert(normalize_plate(" mh-15 ab 1234 ") == "MH15AB1234");
    assert(is_valid_indian_plate("MH15AB1234"));
    assert(is_valid_indian_plate("22BH1234AA"));
    assert(!is_valid_indian_plate("INVALID"));
    OcrStabilizer stabilizer;
    assert(stabilizer.should_ocr(track_id));
    stabilizer.note_submit(track_id);
    stabilizer.observe(track_id, "MH15AB1234", 0.75F, 10, 80.0F);
    const auto stable = stabilizer.plate_for(track_id);
    assert(stable.first == "MH15AB1234" && stable.second);
    assert(!stabilizer.should_ocr(track_id));

    std::cout << "PASS: tensor contracts, letterbox, NMS, tracking and OCR stabilization\n";
    return 0;
}
