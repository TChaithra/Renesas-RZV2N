/***********************************************************************************************************************
* File Name    : yolov5face.cpp
* Description  : YOLOv5-Face decode. Assumes a single DECODED output tensor
*                [N, 16] per row: [cx,cy,w,h, obj, lm(10), cls] in 640-pixel
*                coords (deepcam yolov5-face export). If your export instead
*                emits 3 raw grid tensors, decode each grid with anchors first
*                (see notes at bottom) and feed the concatenated rows here.
***********************************************************************************************************************/
#include "yolov5face.h"
#include <algorithm>

/* resize 640, BGR->RGB, /255, HWC->CHW float32 (yolov5 input). */
void yolov5face_preprocess(const cv::Mat& frame_bgr, float* input)
{
    cv::Mat rez, rgb;
    cv::resize(frame_bgr, rez, cv::Size(DET_MODEL_IN_W, DET_MODEL_IN_H), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(rez, rgb, cv::COLOR_BGR2RGB);
    const int HW = DET_MODEL_IN_W * DET_MODEL_IN_H;
    for (int y = 0; y < DET_MODEL_IN_H; y++)
    {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < DET_MODEL_IN_W; x++)
        {
            const cv::Vec3b& px = row[x];               /* RGB order */
            int idx = y * DET_MODEL_IN_W + x;
            input[0 * HW + idx] = px[0] / 255.0f;
            input[1 * HW + idx] = px[1] / 255.0f;
            input[2 * HW + idx] = px[2] / 255.0f;
        }
    }
}

static float iou_xyxy(const FaceDet& a, const FaceDet& b)
{
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return inter / ua;
}

std::vector<FaceDet> yolov5face_decode(const float* out, int n_rows)
{
    std::vector<FaceDet> faces;
    const int S = DET_ROW_STRIDE;   /* 16 */

    for (int i = 0; i < n_rows; i++)
    {
        const float* r = out + (size_t)i * S;
        float obj = r[4];
        float cls = r[15];
        float score = obj * cls;               /* box conf * class conf */
        if (score < TH_DET_CONF) continue;

        float cx = r[0], cy = r[1], w = r[2], h = r[3];
        FaceDet f;
        f.x1 = cx - w * 0.5f;
        f.y1 = cy - h * 0.5f;
        f.x2 = cx + w * 0.5f;
        f.y2 = cy + h * 0.5f;
        f.score = score;
        for (int k = 0; k < NUM_KPS; k++)
        {
            f.kps[k * 2 + 0] = r[5 + k * 2 + 0];   /* landmark x */
            f.kps[k * 2 + 1] = r[5 + k * 2 + 1];   /* landmark y */
        }
        faces.push_back(f);
    }

    if (faces.empty()) return faces;

    std::sort(faces.begin(), faces.end(),
              [](const FaceDet& a, const FaceDet& b) { return a.score > b.score; });

    std::vector<FaceDet> kept;
    std::vector<char> removed(faces.size(), 0);
    for (size_t i = 0; i < faces.size(); i++)
    {
        if (removed[i]) continue;
        kept.push_back(faces[i]);
        for (size_t j = i + 1; j < faces.size(); j++)
            if (!removed[j] && iou_xyxy(faces[i], faces[j]) > TH_NMS) removed[j] = 1;
    }
    return kept;
}

/* --------------------------------------------------------------------------
 * If your exported yolov5-face has 3 RAW outputs (strides 8/16/32), each of
 * shape [1, 3, gh, gw, 16] (anchors x grid), decode like this per cell/anchor
 * before NMS (sigmoid already applied in most exports):
 *
 *   x = (2*sig(px) - 0.5 + gx) * stride
 *   y = (2*sig(py) - 0.5 + gy) * stride
 *   w = (2*sig(pw))^2 * anchor_w
 *   h = (2*sig(ph))^2 * anchor_h
 *   lm_i_x = (p_lm_i_x * anchor_w + gx*stride)      (yolov5-face landmark decode)
 *   lm_i_y = (p_lm_i_y * anchor_h + gy*stride)
 *
 * anchors (yolov5-face): s8 {4,5,8,10,13,16} s16 {23,29,43,55,73,105}
 *                        s32 {146,217,231,300,335,433}
 * Fill a FaceDet per surviving row, then call the same NMS above.
 * ------------------------------------------------------------------------ */
