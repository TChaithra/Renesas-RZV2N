#ifndef ANPR_CCT_H
#define ANPR_CCT_H

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "define.h"
#include "drp-ai_tvm_v251/MeraDrpRuntimeWrapper.h"

namespace anpr
{
    struct OcrResult
    {
        std::string text;
        float confidence = 0.0F;
        std::vector<float> char_confidences;
    };

    class PlateOCR
    {
    public:
        PlateOCR() = default;
        explicit PlateOCR(const std::string& model_dir);
        bool load(const std::string& model_dir);
        OcrResult read(const cv::Mat& plate_bgr);
        bool loaded() const { return loaded_; }

    private:
        MeraDrpRuntimeWrapper runtime;
        std::vector<float> input_buffer;
        std::vector<float> output_buffer;
        bool loaded_ = false;
    };
}

#endif  // ANPR_CCT_H
