#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/videoio.hpp>

#include "yolo.h"

using namespace anpr;

static cv::Mat run_model(cv::dnn::Net& network,
                         const cv::Mat& frame,
                         const ModelConfig& config,
                         LetterboxInfo& letterbox)
{
    std::vector<float> input(static_cast<std::size_t>(3) * config.input_width * config.input_height);
    letterbox = preprocess_yolo(frame, input.data(), config);
    const int dimensions[] = {1, 3, config.input_height, config.input_width};
    cv::Mat tensor(4, dimensions, CV_32F, input.data());
    network.setInput(tensor);
    return network.forward();
}

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::cerr << "usage: test_model_integration VEHICLE_ONNX PLATE_ONNX VIDEO\n";
        return 2;
    }
    cv::VideoCapture capture(argv[3]);
    cv::Mat frame;
    assert(capture.isOpened() && capture.read(frame));

    cv::dnn::Net vehicle_network = cv::dnn::readNetFromONNX(argv[1]);
    LetterboxInfo vehicle_letterbox;
    cv::Mat vehicle_output = run_model(vehicle_network, frame, VEHICLE_CONFIG, vehicle_letterbox);
    assert(vehicle_output.isContinuous());
    assert(vehicle_output.total() == static_cast<std::size_t>(
        VEHICLE_CONFIG.output_features * VEHICLE_CONFIG.output_predictions));
    auto vehicles = decode_yolo(vehicle_output.ptr<float>(), vehicle_output.total(),
                                vehicle_letterbox, VEHICLE_CONFIG);
    vehicles.erase(std::remove_if(vehicles.begin(), vehicles.end(), [](const Detection& item) {
        return item.class_id < FIRST_VEHICLE_CLASS || item.class_id > LAST_VEHICLE_CLASS;
    }), vehicles.end());
    assert(!vehicles.empty());
    std::sort(vehicles.begin(), vehicles.end(), [](const auto& left, const auto& right) {
        return (left.x2 - left.x1) * (left.y2 - left.y1) >
               (right.x2 - right.x1) * (right.y2 - right.y1);
    });

    cv::dnn::Net plate_network = cv::dnn::readNetFromONNX(argv[2]);
    bool found_associated_plate = false;
    for (std::size_t index = 0; index < std::min<std::size_t>(vehicles.size(), 8); ++index)
    {
        const Detection& vehicle = vehicles[index];
        const cv::Rect vehicle_rect(
            cv::Point(std::max(0, static_cast<int>(vehicle.x1)),
                      std::max(0, static_cast<int>(vehicle.y1))),
            cv::Point(std::min(frame.cols, static_cast<int>(vehicle.x2)),
                      std::min(frame.rows, static_cast<int>(vehicle.y2))));
        if (vehicle_rect.area() < 100) continue;
        LetterboxInfo plate_letterbox;
        cv::Mat plate_output = run_model(plate_network, frame(vehicle_rect),
                                         PLATE_CONFIG, plate_letterbox);
        assert(plate_output.total() == static_cast<std::size_t>(
            PLATE_CONFIG.output_features * PLATE_CONFIG.output_predictions));
        const auto plates = decode_yolo(plate_output.ptr<float>(), plate_output.total(),
                                        plate_letterbox, PLATE_CONFIG);
        if (!plates.empty())
        {
            const Detection& plate = plates.front();
            assert(plate.x1 >= 0.0F && plate.x2 < vehicle_rect.width);
            assert(plate.y1 >= 0.0F && plate.y2 < vehicle_rect.height);
            found_associated_plate = true;
            break;
        }
    }
    assert(found_associated_plate);
    std::cout << "PASS: supplied YOLO26 models detected a vehicle and a plate inside its crop\n";
    return 0;
}
