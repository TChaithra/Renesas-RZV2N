/***********************************************************************************************************************
* File Name    : facenet.cpp
* Description  : FaceNet embedding — byte-for-byte the same pre-processing Q02 uses
*                (Q02 src/main.cpp run_inference): per-channel equalizeHist ->
*                resize 160 -> BGR2RGB -> HWC->CHW -> MinMax[0,1] -> SetInput.
*                Output = 512-d raw embedding.
***********************************************************************************************************************/
#include "facenet.h"
#include <tuple>

/* HWC (160x160x3) -> CHW flat row [R.. G.. B..], exactly like Q02 hwc2chw(). */
static cv::Mat hwc2chw(const cv::Mat& image)
{
    std::vector<cv::Mat> ch;
    cv::split(image, ch);
    cv::Mat r = ch[0].reshape(1, 1);
    cv::Mat g = ch[1].reshape(1, 1);
    cv::Mat b = ch[2].reshape(1, 1);
    cv::Mat arr[] = { r, g, b };
    cv::Mat flat;
    cv::hconcat(arr, 3, flat);
    return flat;
}

std::vector<float> FaceNet::embed(const cv::Mat& crop_bgr)
{
    std::vector<float> out;
    if (rt_ == nullptr || crop_bgr.empty()) return out;

    /* --- Q02 recipe --- */
    /* 1. per-channel histogram equalisation (lighting robustness) */
    std::vector<cv::Mat> bgr;
    cv::split(crop_bgr, bgr);
    cv::Mat eb, eg, er;
    cv::equalizeHist(bgr[0], eb);
    cv::equalizeHist(bgr[1], eg);
    cv::equalizeHist(bgr[2], er);
    std::vector<cv::Mat> eqc = { eb, eg, er };
    cv::Mat eq;
    cv::merge(eqc, eq);

    /* 2. resize 160, 3. BGR->RGB, 4. HWC->CHW */
    cv::Mat resized, rgb;
    cv::resize(eq, resized, cv::Size(REC_MODEL_IN, REC_MODEL_IN), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    cv::Mat chw = hwc2chw(rgb);                 /* 1 x (3*160*160), CV_8UC1 */
    cv::Mat cont = chw.isContinuous() ? chw : chw.clone();

    /* 5. MinMax normalise to [0,1] (single global min/max, like Q02) */
    cv::Mat norm;
    cv::normalize(cont, norm, 0.0, 1.0, cv::NORM_MINMAX, CV_32FC1);

    const int N = REC_MODEL_IN * REC_MODEL_IN * 3;   /* 76800 */
    static float input[REC_MODEL_IN * REC_MODEL_IN * 3];
    memcpy(input, norm.ptr<float>(), N * sizeof(float));

    rt_->SetInput(0, input);
    rt_->Run(freq_);

    std::tuple<InOutDataType, void*, int64_t> o = rt_->GetOutput(0);
    int64_t n = std::get<2>(o);
    if (n <= 0) return out;
    float* p = reinterpret_cast<float*>(std::get<1>(o));   /* FaceNet output is FP32 */
    out.assign(p, p + n);                                  /* raw embedding (512) */
    return out;
}
