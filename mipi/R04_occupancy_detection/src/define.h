/*
 * Original Code (C) Copyright Edgecortix, Inc. 2022
 * Modified Code (C) Copyright Renesas Electronics Corporation 2023
 * Occupancy Detection Adaptation Copyright 2024
 *
 *  *1 DRP-AI TVM is powered by EdgeCortix MERA(TM) Compiler Framework.
 *
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 *
 */
/***********************************************************************************************************************
* DISCLAIMER
* This software is supplied by Renesas Electronics Corporation and is only intended for use with Renesas products. No
* other uses are authorized. This software is owned by Renesas Electronics Corporation and is protected under all
* applicable laws, including copyright laws.
* THIS SOFTWARE IS PROVIDED "AS IS" AND RENESAS MAKES NO WARRANTIES REGARDING
* THIS SOFTWARE, WHETHER EXPRESS, IMPLIED OR STATUTORY, INCLUDING BUT NOT LIMITED TO WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. ALL SUCH WARRANTIES ARE EXPRESSLY DISCLAIMED. TO THE MAXIMUM
* EXTENT PERMITTED NOT PROHIBITED BY LAW, NEITHER RENESAS ELECTRONICS CORPORATION NOR ANY OF ITS AFFILIATED COMPANIES
* SHALL BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, INCIDENTAL OR CONSEQUENTIAL DAMAGES FOR ANY REASON RELATED TO THIS
* SOFTWARE, EVEN IF RENESAS OR ITS AFFILIATES HAVE BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
* Renesas reserves the right, without notice, to make changes to this software and to discontinue the availability of
* this software. By using this software, you agree to the additional terms and conditions found by accessing the
* following link:
* http://www.renesas.com/disclaimer
*
* Copyright (C) 2024 Renesas Electronics Corporation. All rights reserved.
***********************************************************************************************************************/
/***********************************************************************************************************************
* File Name    : define.h
* Version      : v1.00
* Description  : RZ/V AI SDK Sample Application for Occupancy Detection
***********************************************************************************************************************/

#ifndef DEFINE_MACRO_H
#define DEFINE_MACRO_H

/* Uncomment to display the camera framerate on application window. */
// #define DISP_CAM_FRAME_RATE

/*****************************************
* includes
******************************************/
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <vector>
#include <map>
#include <fstream>
#include <iomanip>
#include <cstring>
#include <float.h>
#include <atomic>
#include <semaphore.h>
#include <math.h>
#include <sys/time.h>
#include <climits>
#include <builtin_fp16.h>
/* Camera control and GUI control */
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#ifdef DISP_CAM_FRAME_RATE
#include <numeric>
#endif

/*****************************************
* Static Variables for YOLOv8n (Person Detection)
*
* This application uses a YOLOv8n ONNX model compiled for DRP-AI and applies
* occupancy detection on top of person detections.
*
* Following variables need to be changed to customise the AI model:
*  - model_dir = directory name of DRP-AI TVM[*1] Model Object files
******************************************/
/* Model Binary */
const static std::string model_dir = "occupancy_detection_onnx";
/* Pre-processing Runtime Object */
const static std::string pre_dir = model_dir + "/preprocess";
/* Legacy YOLOv3 anchor data is kept only for unused helper compatibility. */
const static double anchors[] =
{
    10, 13,
    16, 30,
    33, 23,
    30, 61,
    62, 45,
    59, 119,
    116, 90,
    156, 198,
    373, 326
};
/* Class labels */
const static std::string label_list = "coco-labels-2014_2017.txt";
/* Empty since labels will be loaded from label_list file */
static std::vector<std::string> label_file_map = {};

/*****************************************
* Macro for YOLOv8n (Person Detection)
******************************************/

/* Target class: person = COCO class 0 */
#define PERSON_CLASS_ID             (0)

/* Camera Capture Information */
#ifdef V2H    /* V2H and V2N */
#define INPUT_CAM_NAME              "MIPI Camera"

/* Wayland Display Image Information */
#define IMAGE_OUTPUT_WIDTH          (1280)
#define IMAGE_OUTPUT_HEIGHT         (720)

/* Result text. It is drawn on the 640x360 image, which the GPU enlarges to the HDMI window. */
#define CHAR_SCALE_LARGE            (0.35)
#define CHAR_SCALE_SMALL            (0.35)
#define CHAR_SCALE_VERY_SMALL       (0.25)
#define LINE_HEIGHT                 (15) /* in pixel */
#define LINE_HEIGHT_OFFSET          (10) /* in pixel */
#define TEXT_START_X                (445)
#else /* for V2L */
/* DRP-AI memory area offset for model objects */
#define DRPAI_MEM_OFFSET            (0x38E0000)
#define INPUT_CAM_NAME              "MIPI Camera"

/* Wayland Display Image Information */
#define IMAGE_OUTPUT_WIDTH          (1280)
#define IMAGE_OUTPUT_HEIGHT         (720)

/* Image text scale information */
#define CHAR_SCALE_LARGE            (0.7)
#define CHAR_SCALE_SMALL            (0.6)
#define CHAR_SCALE_VERY_SMALL       (0.43)
#define LINE_HEIGHT                 (30) /* in pixel */
#define LINE_HEIGHT_OFFSET          (20) /* in pixel */
#endif /* V2H */

/* Resize scale */
#define RESIZE_SCALE                (1.5)

#define NUM_CLASS                   (1)
#define YOLOV8_NUM_PRED             (2100)
#define YOLOV8_NUM_ATTR             (5)
#define YOLOV8_OUTPUT_XYWH          (1)
/* Legacy YOLOv3 helper constants are unused by YOLOv8 post-processing. */
#define NUM_BB                      (3)
#define NUM_INF_OUT_LAYER           (3)

/* Detection thresholds */
#define TH_PROB                     (0.08f)
#define CONF_THRESHOLD_HIGH         (0.30f)
#define CONF_THRESHOLD_LOW          (0.08f)
#define TH_NMS                      (0.30f)

/* Size of input image to the model */
#define MODEL_IN_W                  (320)
#define MODEL_IN_H                  (320)
/* Part of the camera image width that the model sees */
#ifdef V2N  /* The compiled preprocess crops the centre 480x480 of the 640x480 input */
#define AI_CROP_X                   (80)
#define AI_CROP_WIDTH               (480)
#else
#define AI_CROP_X                   (0)
#define AI_CROP_WIDTH               (CAM_IMAGE_WIDTH)
#endif

/* Legacy YOLOv3 grid data is unused by YOLOv8 post-processing. */
const static uint8_t num_grids[] = { 13, 26, 52 };
/* Number of DRP-AI output */
const static uint32_t INF_OUT_SIZE  = YOLOV8_NUM_ATTR * YOLOV8_NUM_PRED;

/*****************************************
* Occupancy Detection Configuration
******************************************/
#define OCCUPANCY_CAPACITY          (2)
#define OCCUPANCY_NEAR_CAPACITY_PCT (75.0f)
#define OCCUPANCY_COUNT_WINDOW      (7)

/* NXP occupancy-final-nocpu.py person filters. */
#define PERSON_MIN_ASPECT           (0.18f)
#define PERSON_MAX_ASPECT           (0.90f)
#define PERSON_MIN_AREA             (600.0f)
#define PERSON_MIN_BOTTOM_FRAC      (0.20f)
#define SAME_PERSON_IOU             (0.40f)
#define SAME_PERSON_CONTAINMENT     (0.65f)
#define ZONE_OVERLAP_FRAC           (0.30f)
#define DRAW_ALL_PERSON_TRACKS      (1)
#define SAVE_OCCUPANCY_SNAPSHOTS    (1)

/* ByteTrack tuning, ported from the NXP Python use case */
#define BT_MAX_AGE                  (40)
#define BT_MIN_HITS                 (3)
#define GHOST_MAX_AGE               (8)
#define MAX_CENTRE_DIST             (80.0f)
#define MATCH_MAX_COST              (0.85f)

/* Maximum box area as fraction of total frame area. */
#define MAX_BOX_AREA_FRAC           (0.18f)

/* Minimum box size in pixels on the visible camera frame */
#define MIN_BOX_WIDTH               (18)
#define MIN_BOX_HEIGHT              (35)

/*****************************************
* Macro for Application
******************************************/
/* Maximum DRP-AI Timeout threshold */
#define DRPAI_TIMEOUT               (10)

/* Camera Capture Image Information */
#define CAM_IMAGE_WIDTH             (640)
#define CAM_IMAGE_HEIGHT            (480)
#define CAM_IMAGE_CHANNEL_BGR       (3)
/* Camera Capture stabilisation count */
#define CAPTURE_STABLE_COUNT        (30)

/* Visible 16:9 scene used for occupancy geometry.
 * The board keeps the stable 640x480 camera path for DRP-AI, but displays and
 * applies occupancy logic to a centered 640x360 crop.
 */
#define OCCUPANCY_FRAME_WIDTH       (640)
#define OCCUPANCY_FRAME_HEIGHT      (360)
#define OCCUPANCY_FRAME_X_OFFSET    ((CAM_IMAGE_WIDTH - OCCUPANCY_FRAME_WIDTH) / 2)
#define OCCUPANCY_FRAME_Y_OFFSET    ((CAM_IMAGE_HEIGHT - OCCUPANCY_FRAME_HEIGHT) / 2)

/* Default six-point monitored zone from occupancy-final-nocpu.py.
 * Coordinates are normalised against the visible 640x360 frame.
 */
const static float OCCUPANCY_ZONE_NORM[][2] = {
    {0.00f, 0.00f},
    {0.62f, 0.00f},
    {0.65f, 0.30f},
    {0.58f, 0.65f},
    {0.52f, 1.00f},
    {0.00f, 1.00f}
};
#define OCCUPANCY_ZONE_POINT_COUNT  (6)

/* DRP-AI Input image information */
#define DRPAI_IN_WIDTH              (CAM_IMAGE_WIDTH)
#define DRPAI_IN_HEIGHT             (CAM_IMAGE_WIDTH)
#define IMAGE_OUTPUT_CHANNEL_BGRA   (4)

/* DRP-AI Output image information */
#define DRPAI_OUT_WIDTH             (IMAGE_OUTPUT_WIDTH)
#define DRPAI_OUT_HEIGHT            (IMAGE_OUTPUT_HEIGHT)

/* Text drawing */
#define CHAR_THICKNESS              (2)
#define CHAR_SCALE_BB               (0.4)
#define CHAR_THICKNESS_BB           (1)
#define TEXT_WIDTH_OFFSET           (10) /* in pixel */
#define WHITE_DATA                  (0xFFFFFFu) /* RGB */
#define BLACK_DATA                  (0x000000u) /* RGB */
#define GREEN_DATA                  (0x00FF00u) /* RGB */
#define RED_DATA                    (0xFF0000u) /* RGB */
#define YELLOW_DATA                 (0xFFFF00u) /* RGB */
#define RGB_FILTER                  (0x0000FFu) /* RGB */
#define BOX_LINE_SIZE               (2)  /* in pixel — thicker for persons */
#define BOX_DOUBLE_LINE_SIZE        (1)  /* in pixel */
#define ALIGHN_LEFT                 (1)
#define ALIGHN_RIGHT                (2)

/* DRP-AI frequency settings */
#define DRPAI_FREQ                  (2)
/* DRPAI_FREQ can be set from 1 to 127   */
/* 1,2: 1GHz                             */
/* 3: 630MHz                             */
/* 4: 420MHz                             */
/* 5: 315MHz                             */

/* Retry transient DRP-AI_START failures before terminating the application. */
#define DRPAI_RUN_RETRY_COUNT       (1)
#define DRPAI_RUN_RETRY_WAIT_US     (200000)
#define DRPAI_RECOVERY_WAIT_US      (500000)
#define DRPAI_RECOVERY_LOG_INTERVAL (10)

/* Timer Related */
#define CAPTURE_TIMEOUT         (20)  /* seconds */
#define AI_THREAD_TIMEOUT       (20)  /* seconds */
#define IMAGE_THREAD_TIMEOUT    (20)  /* seconds */
#define DISPLAY_THREAD_TIMEOUT  (20)  /* seconds */
#define KEY_THREAD_TIMEOUT      (5)   /* seconds */
#define TIME_COEF               (1)
/* Waiting Time */
#define WAIT_TIME               (10000) /* microseconds (10ms to prevent CPU saturation) */

/* Array size helper */
#define SIZE_OF_ARRAY(array) (sizeof(array)/sizeof(array[0]))

/* Snapshot directory for captured occupancy alerts */
#define SNAPSHOT_DIR            "occupancy_snapshots"
#define SNAPSHOT_LOG_FILE       SNAPSHOT_DIR "/occupancy_log.csv"

/* Maximum number of recent alert messages shown on overlay */
#define MAX_ALERT_LINES         (5)

#endif /* DEFINE_MACRO_H */
