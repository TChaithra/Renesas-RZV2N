#include <cassert>
#include <iostream>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/videoio.hpp>

#include "yolov8.h"

using namespace fire_smoke;

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: test_model_integration MODEL_ONNX VIDEO\n";
        return 2;
    }

    cv::VideoCapture capture(argv[2]);
    cv::Mat frame;
    assert(capture.isOpened());
    assert(capture.read(frame));

    std::vector<float> input(3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT);
    const LetterboxInfo letterbox = preprocess_yolov8(frame, input.data());
    const int dimensions[] = {1, 3, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH};
    cv::Mat tensor(4, dimensions, CV_32F, input.data());

    cv::dnn::Net network = cv::dnn::readNetFromONNX(argv[1]);
    network.setInput(tensor);
    cv::Mat output = network.forward();
    assert(output.isContinuous());
    assert(output.total() == OUTPUT_ELEMENTS);

    const auto detections = decode_yolov8(output.ptr<float>(), output.total(), letterbox);
    assert(!detections.empty());
    for (const Detection& detection : detections)
    {
        assert(detection.class_id >= 0 && detection.class_id < NUM_CLASSES);
        assert(detection.confidence >= CONFIDENCE_THRESHOLD);
        assert(detection.x1 >= 0.0F && detection.x2 < frame.cols);
        assert(detection.y1 >= 0.0F && detection.y2 < frame.rows);
    }
    std::cout << "PASS: ONNX + C++ preprocessing/postprocessing produced "
              << detections.size() << " detections on a reference frame\n";
    return 0;
}
