/***********************************************************************************************************************
* File Name    : define.h
* Description  : RZ/V2N Face Recognition (RTSP) — configuration.
*                Built on the Q02_face_authentication pipeline (OpenCV + DRP-AI,
*                no PreRuntime/wayland/dmabuf), with a YOLOv5-Face detector added:
*                  RTSP -> YOLOv5-Face (DRP-AI) -> crop -> FaceNet (DRP-AI, Q02 recipe)
*                       -> SQLite gallery -> cosine/euclidean -> temporal voting -> name.
***********************************************************************************************************************/
#ifndef DEFINE_MACRO_H
#define DEFINE_MACRO_H

#include <string>
#include <vector>

/*****************************************
* Model object directories (next to the app binary, like Q02)
******************************************/
const static std::string det_model_dir = "yolov5face_onnx";   /* compiled from yolov5n-face.onnx */
const static std::string rec_model_dir = "facenet_model";     /* copied from Q02 (already V2N)   */
const static std::string gallery_db    = "gallery.db";

/*****************************************
* ---- YOLOv5-Face detector ----
* Compiled ONNX output = single tensor [1, 25200, 16] per row:
*   [cx, cy, w, h, obj, lm0x,lm0y,...,lm4x,lm4y (10), cls]  in 640-pixel coords.
* Input fed CPU-preprocessed (resize 640, RGB, /255, CHW), like Q02 feeds FaceNet.
******************************************/
#define DET_MODEL_IN_W          (640)
#define DET_MODEL_IN_H          (640)
#define DET_ROW_STRIDE          (16)
#define NUM_KPS                 (5)
#define TH_DET_CONF             (0.5f)
#define TH_NMS                  (0.45f)
#define MAX_FACES_PER_FRAME     (10)

/*****************************************
* ---- FaceNet embedder (Q02 recipe — matched exactly to Q02 run_inference) ----
*   per-channel equalizeHist -> resize 160 -> BGR2RGB -> HWC->CHW -> MinMax[0,1]
*   output: 512-d embedding (NOT L2-normalised; the matcher normalises).
******************************************/
#define REC_MODEL_IN            (160)
#define EMBED_DIM               (512)

/*****************************************
* ---- Matching (Q02 metric) ----
*   match requires cosine > TH_COSINE AND euclidean < TH_EUCLID.
*   NOTE: 0.23 is FaceNet-specific (from Q02). TUNE on your enrolled data.
******************************************/
#define TH_COSINE               (0.23f)
#define TH_EUCLID               (10.0f)
/* aliases used by the temporal voter (tracker.cpp) */
#define SIM_THRESHOLD           (TH_COSINE)
#define UNCERTAIN_THRESHOLD     (TH_COSINE - 0.05f)

/*****************************************
* ---- Temporal voting (identity stability) ----
******************************************/
#define TRACK_WINDOW            (7)
#define TRACK_IOU               (0.3f)
#define TRACK_MAX_AGE           (10)
#define TRACK_MIN_VOTES         (2)
#define TRACK_SWITCH_MARGIN     (0.15f)
#define TRACK_COAST             (3)

/*****************************************
* ---- Display / DRP-AI ----
******************************************/
#ifdef V2H   /* V2N also defines V2H */
    #define DRPAI_FREQ_DEFAULT  (2)
#endif
/* Second-model (FaceNet) DRP-AI memory base = reserved start + this offset.
 * Must exceed the YOLOv5-face model's footprint. Verify on-device. */
/* FaceNet is loaded at (drpai_base + this offset) so its DRP-AI memory region
 * does NOT overlap the detector's. A 640x640 YOLO's footprint can exceed 64 MB,
 * so 64 MB was too small and corrupted the detector (DRP-AI Timeout on Run).
 * 256 MB clears any plausible detector footprint. Raise if FaceNet LoadModel
 * fails; lower only if it exceeds the reserved DRP-AI area (see dmesg size). */
#define FACENET_DRPAI_MEM_OFFSET (0x10000000)  /* 256 MB */

#define IMAGE_OUTPUT_WIDTH      (1280)
#define IMAGE_OUTPUT_HEIGHT     (720)

#endif
