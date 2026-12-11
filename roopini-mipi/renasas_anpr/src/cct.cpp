#include "cct.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

#include "runtime_utils.h"

namespace anpr
{
    static const std::string ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    static constexpr int PAD_IDX = 36;

    static bool is_cpu_only_bundle(const std::string& model_dir)
    {
        const std::filesystem::path graph_path = std::filesystem::path(model_dir) / "deploy.json";
        std::ifstream graph(graph_path);
        if (!graph)
        {
            std::cerr << "[ERROR] OCR model is missing " << graph_path << ".\n";
            return false;
        }
        const std::string content((std::istreambuf_iterator<char>(graph)),
                                  std::istreambuf_iterator<char>());
        if (content.find("mera_drp") != std::string::npos)
        {
            std::cerr << "[ERROR] OCR bundle contains DRP operators. Compile cct.onnx "
                         "as a CPU-only TVM bundle so it cannot overwrite either detector.\n";
            return false;
        }
        return true;
    }

    PlateOCR::PlateOCR(const std::string& model_dir)
    {
        load(model_dir);
    }

    bool PlateOCR::load(const std::string& model_dir)
    {
        loaded_ = false;
        input_buffer.resize(3 * CCT_INPUT_HEIGHT * CCT_INPUT_WIDTH);
        if (!is_cpu_only_bundle(model_dir))
        {
            return false;
        }
        loaded_ = runtime.LoadModel(model_dir, static_cast<std::uint64_t>(0));
        if (!loaded_)
        {
            return false;
        }
        if (runtime.GetInputDataType(0) != InOutDataType::FLOAT32)
        {
            std::cerr << "[ERROR] OCR bundle input must be FLOAT32.\n";
            loaded_ = false;
        }
        return loaded_;
    }

    OcrResult PlateOCR::read(const cv::Mat& plate_bgr)
    {
        OcrResult result;
        if (!loaded_ || plate_bgr.empty())
        {
            return result;
        }

        cv::Mat resized;
        cv::resize(plate_bgr, resized, cv::Size(CCT_INPUT_WIDTH, CCT_INPUT_HEIGHT));
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);

        /* cct.onnx contract: RGB NCHW float32, scale=1, bias=0 (0..255). */
        std::size_t index = 0;
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < CCT_INPUT_HEIGHT; ++y) {
                for (int x = 0; x < CCT_INPUT_WIDTH; ++x) {
                    input_buffer[index++] = static_cast<float>(resized.at<cv::Vec3b>(y, x)[c]);
                }
            }
        }

        runtime.SetInput(0, input_buffer.data());
        runtime.Run();
        if (!collect_output(runtime, 0, CCT_OUTPUT_ELEMENTS, "CCT OCR", output_buffer))
        {
            return result;
        }

        float total_conf = 0.0F;
        int valid_chars = 0;

        for (int s = 0; s < CCT_OUTPUT_SLOTS; ++s) {
            float max_val = -1.0e30F;
            int max_idx = -1;
            const float* row = output_buffer.data() + s * CCT_OUTPUT_CLASSES;
            float row_sum = 0.0F;
            bool probability_row = true;
            
            for (int c = 0; c < CCT_OUTPUT_CLASSES; ++c) {
                if (row[c] > max_val) {
                    max_val = row[c];
                    max_idx = c;
                }
                row_sum += row[c];
                probability_row = probability_row && std::isfinite(row[c]) &&
                                  row[c] >= -1.0e-4F && row[c] <= 1.0001F;
            }

            /* The supplied ONNX ends in Softmax. Retain compatibility with a
               logits-producing compiler by applying softmax only when needed. */
            float probability = max_val;
            if (!probability_row || std::fabs(row_sum - 1.0F) > 0.02F)
            {
                float sum_exp = 0.0F;
                for (int c = 0; c < CCT_OUTPUT_CLASSES; ++c) {
                    sum_exp += std::exp(row[c] - max_val);
                }
                probability = sum_exp > 0.0F ? 1.0F / sum_exp : 0.0F;
            }

            if (max_idx >= 0 && max_idx != PAD_IDX) {
                result.text += ALPHABET[max_idx];
                result.char_confidences.push_back(probability);
                total_conf += probability;
                valid_chars++;
            }
        }
        
        if (valid_chars > 0) {
            result.confidence = total_conf / static_cast<float>(valid_chars);
        }

        return result;
    }
}
