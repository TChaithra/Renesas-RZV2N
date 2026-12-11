/***********************************************************************************************************************
* File Name    : facenet.h
* Description  : FaceNet embedder (DRP-AI) — reuses Q02's compiled facenet_model
*                and reproduces Q02's exact pre-processing.
***********************************************************************************************************************/
#ifndef FACENET_H
#define FACENET_H

#include <vector>
#include <opencv2/opencv.hpp>
#include "define.h"
#include "MeraDrpRuntimeWrapper.h"

class FaceNet
{
public:
    FaceNet(MeraDrpRuntimeWrapper* rt, int freq) : rt_(rt), freq_(freq) {}

    /* A face crop (BGR) -> 512-d embedding (RAW, not L2-normalised — the matcher
     * normalises, exactly like Q02). Returns empty vector on failure. */
    std::vector<float> embed(const cv::Mat& crop_bgr);

private:
    MeraDrpRuntimeWrapper* rt_;
    int freq_;
};

#endif
