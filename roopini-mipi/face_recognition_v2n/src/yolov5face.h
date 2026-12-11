/***********************************************************************************************************************
* File Name    : yolov5face.h
* Description  : YOLOv5-Face — CPU pre-processing + decode (boxes + 5 landmarks + NMS).
***********************************************************************************************************************/
#ifndef YOLOV5FACE_H
#define YOLOV5FACE_H

#include <vector>
#include <cstdint>
#include <opencv2/opencv.hpp>
#include "define.h"

/* One detected face, in DET input (640x640) pixel coordinates. */
typedef struct
{
    float x1, y1, x2, y2;
    float kps[NUM_KPS * 2];
    float score;
} FaceDet;

/* CPU pre-process a BGR frame into the detector input tensor:
 * resize 640x640, BGR->RGB, /255, HWC->CHW (float32). Writes 3*640*640 floats. */
void yolov5face_preprocess(const cv::Mat& frame_bgr, float* input);

/* Decode the flat FLOAT32 detector output [N x 16] -> faces (640-px coords). */
std::vector<FaceDet> yolov5face_decode(const float* out, int n_rows);

#endif
