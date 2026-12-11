/*
 * Original Code (C) Copyright Edgecortix, Inc. 2022
 * Modified Code (C) Copyright Renesas Electronics Corporation 2023
 * Intrusion Detection Adaptation Copyright 2024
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
* File Name    : main.cpp
* Version      : v5.00
* Description  : RZ/V AI SDK Sample Application for Human Intrusion Detection
***********************************************************************************************************************/

/*****************************************
* Includes
******************************************/
/*DRP-AI TVM[*1] Runtime*/
#include "MeraDrpRuntimeWrapper.h"
/*Pre-processing Runtime Header*/
#include "PreRuntime.h"
/*Definition of Macros & other variables*/
#include "define.h"
/*Image control*/
#include "image.h"
/*Wayland control*/
#include "wayland.h"
/*box drawing*/
#include "box.h"
/*dmabuf for Pre-processing Runtime input data*/
#include "dmabuf.h"
/*Mutual exclusion*/
#include <mutex>
#include <set>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <exception>
#include <sys/stat.h>
/* Intrusion Zone definitions */
#include "intrusion_zone.h"
#include "bytetrack.h"
#include "mipi_input.h"
#include "app_options.h"
#include "zmq_publisher.h"

#if defined(V2H) || defined(V2N)
#define IS_V2H_OR_V2N
#endif

/*****************************************
* Global Variables
******************************************/
static AppOptions g_options;
static ZmqCoordPublisher g_zmq_pub;
static bool g_headless_mode = true; /* Default headless: stream to ZMQ for RTSP overlay, no HDMI window */
static int g_input_frame_height = CAM_IMAGE_HEIGHT;
static inline int get_y_offset() {
    return (g_input_frame_height > INTRUSION_FRAME_HEIGHT)
               ? ((g_input_frame_height - INTRUSION_FRAME_HEIGHT) / 2)
               : 0;
}

/*Multithreading*/
static sem_t terminate_req_sem;
static pthread_t ai_inf_thread;
static pthread_t kbhit_thread;
static pthread_t capture_thread;
#ifdef IS_V2H_OR_V2N
static pthread_t img_thread;
static pthread_t hdmi_thread;
#endif /* IS_V2H_OR_V2N */
static std::mutex mtx;

/*Flags*/
static std::atomic<uint8_t> inference_start (0);
static std::atomic<uint8_t> img_obj_ready   (0);
static std::atomic<uint8_t> hdmi_obj_ready  (0);
/*Global Variables*/
static float drpai_output_buf[INF_OUT_SIZE];

static Image img;
/*Image to be displayed on GUI*/
cv::Mat input_image;
cv::Mat capture_image;
cv::Mat proc_image;
cv::Mat display_image;

/*GStreamer pipeline for camera capture*/
static std::string gstreamer_pipeline = "";

/*AI Inference for DRP-AI*/
/* DRP-AI TVM[*1] Runtime object */
MeraDrpRuntimeWrapper runtime;
/* Pre-processing Runtime object */
PreRuntime preruntime;
/*MMNGR buffer for DRP-AI Pre-processing*/
static dma_buffer *drpai_buf;

/*Processing Time*/
static double pre_time = 0;
static double post_time = 0;
static double ai_time = 0;

#ifdef DISP_CAM_FRAME_RATE
static double cap_fps = 0;
static double proc_time_capture = 0;
static uint32_t array_cap_time[30] = {1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000};
#endif /* DISP_CAM_FRAME_RATE */

/*DRP-AI Frequency setting*/
static int32_t drpai_freq;

static Wayland wayland;

/* All detected objects in the frame */
static std::vector<detection> det;
static std::vector<detection> print_det;

/* Confirmed person detections in the zone */
static ByteTracker person_tracker;
static std::vector<TrackResult> tracked_persons;
static std::vector<PersonDetection> zone_intruders;
static uint32_t total_intrusions = 0;
static std::set<int32_t> saved_events; /* Track IDs that have already been saved to avoid duplicate saves */
static std::set<int32_t> snapshot_saved_events;
static std::vector<std::string> alert_log;
static uint32_t frame_count = 0;
static uint32_t last_intrusion_event_frame = 0;

static bool display_padding = false;

static bool clamp_to_visible_frame(float& x1, float& y1, float& x2, float& y2)
{
    x1 = std::max(0.0f, std::min(x1, (float)(CAM_IMAGE_WIDTH - 1)));
    x2 = std::max(0.0f, std::min(x2, (float)(CAM_IMAGE_WIDTH - 1)));
    y1 = std::max(0.0f, std::min(y1, (float)(CAM_IMAGE_HEIGHT - 1)));
    y2 = std::max(0.0f, std::min(y2, (float)(CAM_IMAGE_HEIGHT - 1)));

    return ((x2 - x1) >= MIN_BOX_WIDTH) && ((y2 - y1) >= MIN_BOX_HEIGHT);
}

static bool file_exists_and_not_empty(const std::string& path)
{
    struct stat st;
    return (0 == stat(path.c_str(), &st)) && S_ISREG(st.st_mode) && (0 < st.st_size);
}

static bool dir_exists(const std::string& path)
{
    struct stat st;
    return (0 == stat(path.c_str(), &st)) && S_ISDIR(st.st_mode);
}

static bool validate_runtime_bundle()
{
    std::vector<std::string> required_files = {
        label_list,
        model_dir + "/deploy.json",
        model_dir + "/deploy.params",
        pre_dir + "/drp_param_info.txt"
    };

    #ifdef V2N
    required_files.push_back(model_dir + "/deploy.so");
    #elif defined(V2H)
    if (file_exists_and_not_empty(model_dir + "/deploy.so"))
    {
        required_files.push_back(model_dir + "/deploy.so");
    }
    #else
    required_files.push_back(model_dir + "/deploy.so");
    #endif

    bool ok = true;
    if (!dir_exists(model_dir))
    {
        fprintf(stderr, "[ERROR] Missing model directory: %s\n", model_dir.c_str());
        ok = false;
    }
    if (!dir_exists(pre_dir))
    {
        fprintf(stderr, "[ERROR] Missing preprocess directory: %s\n", pre_dir.c_str());
        ok = false;
    }
    for (const auto& file : required_files)
    {
        if (!file_exists_and_not_empty(file))
        {
            fprintf(stderr, "[ERROR] Missing or empty runtime file: %s\n", file.c_str());
            ok = false;
        }
    }
    if (!ok)
    {
        fprintf(stderr, "[ERROR] Copy the matched executable, %s, and %s together from the same build output.\n",
                model_dir.c_str(), label_list.c_str());
    }
    return ok;
}

static const char* build_target_name()
{
    #ifdef V2N
    return "V2N";
    #elif defined(V2H)
    return "V2H";
    #else
    return "V2L";
    #endif
}

/*****************************************
 * Function Name : query_device_status
 * Description   : function to check USB/MIPI device is connectod.
 * Return value  : media_port, media port that device is connectod. 
 ******************************************/
std::string query_device_status(std::string device_type)
{
    std::string media_port = "";
    std::transform(device_type.begin(), device_type.end(), device_type.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    /* Linux command to be executed */
    const char* command = "v4l2-ctl --list-devices";
    /* Open a pipe to the command and execute it */ 
    errno = 0;
    FILE* pipe = popen(command, "r");
    if (!pipe) 
    {
        fprintf(stderr, "[ERROR] Unable to open the pipe.\n");
        return media_port;
    }
    /* Read the command output line by line */
    char buffer[128];
    size_t found;
    while (nullptr != fgets(buffer, sizeof(buffer), pipe)) 
    {
        std::string response = std::string(buffer);
        std::transform(response.begin(), response.end(), response.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        found = response.find(device_type);
        if (std::string::npos != found)
        {
            fgets(buffer, sizeof(buffer), pipe);
            media_port = std::string(buffer);
            pclose(pipe);
            /* return media port*/
            return media_port;
        } 
    }
    pclose(pipe);
    /* return media port*/
    return media_port;
}

/*****************************************
* Function Name     : float16_to_float32
* Description       : Function by Edgecortex. Cast uint16_t a into float value.
* Arguments         : a = uint16_t number
* Return value      : float = float32 number
******************************************/
float float16_to_float32(uint16_t a)
{
    return __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(a);
}

/*****************************************
* Function Name : timedifference_msec
* Description   : compute the time differences in ms between two moments
* Arguments     : t0 = start time
*                 t1 = stop time
* Return value  : the time difference in ms
******************************************/
static double timedifference_msec(struct timespec t0, struct timespec t1)
{
    return (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1000000.0;
}

/*****************************************
* Function Name : wait_join
* Description   : waits for a fixed amount of time for the thread to exit
* Arguments     : p_join_thread = thread that the function waits for to Exit
*                 join_time = the timeout time for the thread for exiting
* Return value  : 0 if successful
*                 not 0 otherwise
******************************************/
static int8_t wait_join(pthread_t *p_join_thread, uint32_t join_time)
{
    int8_t ret_err;
    struct timespec join_timeout;
    ret_err = clock_gettime(CLOCK_REALTIME, &join_timeout);
    if ( 0 == ret_err )
    {
        join_timeout.tv_sec += join_time;
        ret_err = pthread_timedjoin_np(*p_join_thread, NULL, &join_timeout);
    }
    return ret_err;
}

/*****************************************
* Function Name     : load_label_file
* Description       : Load label list text file and return the label list that contains the label.
* Arguments         : label_file_name = filename of label list. must be in txt format
* Return value      : std::vector<string> list = list contains labels
*                     empty if error occured
******************************************/
std::vector<std::string> load_label_file(std::string label_file_name)
{
    std::vector<std::string> list = {};
    std::vector<std::string> empty = {};
    std::ifstream infile(label_file_name);

    if (!infile.is_open())
    {
        return list;
    }

    std::string line = "";
    while (getline(infile,line))
    {
        list.push_back(line);
        if (infile.fail())
        {
            return empty;
        }
    }

    return list;
}

/*****************************************
* Function Name : get_result
* Description   : Get DRP-AI Output from memory via DRP-AI Driver
* Arguments     : -
* Return value  : 0 if succeeded
*                 not 0 otherwise
******************************************/
int8_t get_result()
{
    int8_t ret = 0;
    int32_t i = 0;
    int32_t output_num = 0;
    std::tuple<InOutDataType, void*, int64_t> output_buffer;
    int64_t output_size;
    uint32_t size_count = 0;
    /* Get the number of output of the target model. */
    output_num = runtime.GetNumOutput();
    size_count = 0;
    /*GetOutput loop*/
    for (i = 0;i<output_num;i++)
    {
        /* output_buffer below is tuple, which is { data type, address of output data, number of elements } */
        output_buffer = runtime.GetOutput(i);
        /*Output Data Size = std::get<2>(output_buffer). */
        output_size = std::get<2>(output_buffer);
        if ((size_count + output_size) > INF_OUT_SIZE)
        {
            fprintf(stderr, "[ERROR] Runtime output size mismatch: got at least %u elements, buffer holds %u.\n",
                    (uint32_t)(size_count + output_size), INF_OUT_SIZE);
            ret = -1;
            break;
        }

        /*Output Data Type = std::get<0>(output_buffer)*/
        if (InOutDataType::FLOAT16 == std::get<0>(output_buffer))
        {
            /*Output Data = std::get<1>(output_buffer)*/
            uint16_t* data_ptr = reinterpret_cast<uint16_t*>(std::get<1>(output_buffer));
            for (int j = 0; j<output_size; j++)
            {
                /*FP16 to FP32 conversion*/
                drpai_output_buf[j + size_count]=float16_to_float32(data_ptr[j]);
            }
        }
        else if (InOutDataType::FLOAT32 == std::get<0>(output_buffer))
        {
            /*Output Data = std::get<1>(output_buffer)*/
            float* data_ptr = reinterpret_cast<float*>(std::get<1>(output_buffer));
            for (int j = 0; j<output_size; j++)
            {
                drpai_output_buf[j + size_count]=data_ptr[j];
            }
        }
        else
        {
            fprintf(stderr, "[ERROR] Output data type : not floating point.\n");
            ret = -1;
            break;
        }
        size_count += output_size;
    }
    return ret;
}

/*****************************************
* Function Name : sigmoid
* Description   : Helper function for YOLO Post Processing
* Arguments     : x = input argument for the calculation
* Return value  : sigmoid result of input x
******************************************/
double sigmoid(double x)
{
    return 1.0/(1.0 + exp(-x));
}

/*****************************************
* Function Name : softmax
* Description   : Helper function for YOLO Post Processing
* Arguments     : val[] = array to be computed softmax
* Return value  : -
******************************************/
void softmax(float val[NUM_CLASS])
{
    float max_num = -FLT_MAX;
    float sum = 0;
    int32_t i;
    for ( i = 0 ; i<NUM_CLASS ; i++ )
    {
        max_num = std::max(max_num, val[i]);
    }

    for ( i = 0 ; i<NUM_CLASS ; i++ )
    {
        val[i]= (float) exp(val[i] - max_num);
        sum+= val[i];
    }

    for ( i = 0 ; i<NUM_CLASS ; i++ )
    {
        val[i]= val[i]/sum;
    }
    return;
}

/*****************************************
* Function Name : yolo_index
* Description   : Get the index of the bounding box attributes based on the input offset
* Arguments     : n = output layer number
                  offs = offset to access the bounding box attributes
*                 channel = channel to access each bounding box attribute.
* Return value  : index to access the bounding box attribute.
******************************************/
int32_t yolo_index(uint8_t n, int32_t offs, int32_t channel)
{
    uint8_t num_grid = num_grids[n];
    return offs + channel * num_grid *  num_grid;
}

/*****************************************
* Function Name : yolo_offset
* Description   : Get the offset nuber to access the bounding box attributes
*                 To get the actual value of bounding box attributes, use yolo_index() after this function.
* Arguments     : n = output layer number [0~2].
                  b = Number to indicate which bounding box in the region [0~4]
*                 y = Number to indicate which region [0~13]
*                 x = Number to indicate which region [0~13]
* Return value  : offset to access the bounding box attributes.
******************************************/
int32_t yolo_offset(uint8_t n, int32_t b, int32_t y, int32_t x)
{
    uint8_t num = num_grids[n];
    uint32_t prev_layer_num = 0;
    int32_t i = 0;

    for (i = 0 ; i < n; i++)
    {
        prev_layer_num += NUM_BB *(NUM_CLASS + 5)* num_grids[i] * num_grids[i];
    }
    return prev_layer_num + b *(NUM_CLASS + 5)* num * num + y * num + x;
}

/*****************************************
* Function Name : R_Post_Proc
* Description   : Process CPU post-processing for YOLOv8n (Person Only + Intrusion Logic)
* Arguments     : floatarr = drpai output address
* Return value  : -
******************************************/
void R_Post_Proc(float* floatarr)
{
    /* This mutex processing is for measuring the exact processing time and is not suitable for production. */
    mtx.lock();

    int32_t i = 0;
    float center_x = 0;
    float center_y = 0;
    float box_w = 0;
    float box_h = 0;
    float probability = 0;
    detection d;

    /* Clear the detected result list */
    det.clear();
    
    /* YOLOv8 output layout from deploy.json: [1, 5, 2100].
       The compiled graph decodes the DFL head, so attributes are cx, cy, w, h, person_score. */
    for (i = 0; i < YOLOV8_NUM_PRED; i++)
    {
        center_x = floatarr[i];
        center_y = floatarr[YOLOV8_NUM_PRED + i];
        box_w = floatarr[(2 * YOLOV8_NUM_PRED) + i];
        box_h = floatarr[(3 * YOLOV8_NUM_PRED) + i];
        probability = floatarr[(4 * YOLOV8_NUM_PRED) + i];

        if ((probability < 0.0f) || (probability > 1.0f))
        {
            probability = sigmoid(probability);
        }

        if (probability <= TH_PROB)
        {
            continue;
        }

        if ((center_x <= 1.5f) && (center_y <= 1.5f) && (box_w <= 1.5f) && (box_h <= 1.5f))
        {
            center_x *= AI_CROP_WIDTH;
            center_y *= CAM_IMAGE_HEIGHT;
            box_w *= AI_CROP_WIDTH;
            box_h *= CAM_IMAGE_HEIGHT;
        }
        else
        {
            center_x *= ((float)AI_CROP_WIDTH / (float)MODEL_IN_W);
            center_y *= ((float)CAM_IMAGE_HEIGHT / (float)MODEL_IN_H);
            box_w *= ((float)AI_CROP_WIDTH / (float)MODEL_IN_W);
            box_h *= ((float)CAM_IMAGE_HEIGHT / (float)MODEL_IN_H);
        }

#if !YOLOV8_OUTPUT_XYWH
        box_w = box_w - center_x;
        box_h = box_h - center_y;
        center_x = center_x + (box_w / 2.0f);
        center_y = center_y + (box_h / 2.0f);
#endif
        center_x += AI_CROP_X;

        if (box_w < MIN_BOX_WIDTH || box_h < MIN_BOX_HEIGHT)
        {
            continue;
        }

        float frame_area = CAM_IMAGE_WIDTH * CAM_IMAGE_HEIGHT;
        float box_area = box_w * box_h;
        if (box_area > (MAX_BOX_AREA_FRAC * frame_area))
        {
            continue;
        }

        Box bb = {round(center_x), round(center_y), round(box_w), round(box_h)};
        d = {bb, PERSON_CLASS_ID, probability};
        det.push_back(d);
    }
    /* Non-Maximum Supression filter */
    filter_boxes_nms(det, det.size(), TH_NMS);
    
    /* Track all person detections before zone filtering, matching the NXP flow. */
    std::vector<DetectionWithScore> person_detections;
    for (i = 0; i < det.size(); i++)
    {
        if (det[i].prob == 0) continue;

        float bx1 = det[i].bbox.x - (det[i].bbox.w / 2.0f);
        float by1 = det[i].bbox.y - (det[i].bbox.h / 2.0f);
        float bx2 = det[i].bbox.x + (det[i].bbox.w / 2.0f);
        float by2 = det[i].bbox.y + (det[i].bbox.h / 2.0f);

        if (!clamp_to_visible_frame(bx1, by1, bx2, by2))
        {
            continue;
        }

        person_detections.push_back({bx1, by1, bx2, by2, det[i].prob});
    }

    tracked_persons = person_tracker.update(person_detections);

    /* Intrusion Zone Processing */
    zone_intruders.clear();
    float zx1 = INTRUSION_FRAME_X_OFFSET + (ZONE_X1_NORM * INTRUSION_FRAME_WIDTH);
    float zy1 = get_y_offset() + (ZONE_Y1_NORM * INTRUSION_FRAME_HEIGHT);
    float zx2 = INTRUSION_FRAME_X_OFFSET + (ZONE_X2_NORM * INTRUSION_FRAME_WIDTH);
    float zy2 = get_y_offset() + (ZONE_Y2_NORM * INTRUSION_FRAME_HEIGHT);
    
    for (i = 0; i < tracked_persons.size(); i++)
    {
        float bx1 = tracked_persons[i].x1;
        float by1 = tracked_persons[i].y1;
        float bx2 = tracked_persons[i].x2;
        float by2 = tracked_persons[i].y2;

        if (!clamp_to_visible_frame(bx1, by1, bx2, by2))
        {
            continue;
        }

        float box_area = (bx2 - bx1) * (by2 - by1);
        float frame_area = CAM_IMAGE_WIDTH * CAM_IMAGE_HEIGHT;
        if (box_area > (MAX_BOX_AREA_FRAC * frame_area))
        {
            continue;
        }
        
        float overlap = box_zone_overlap_frac(bx1, by1, bx2, by2, zx1, zy1, zx2, zy2);
        
        if (overlap >= ZONE_OVERLAP_FRAC)
        {
            PersonDetection pd;
            pd.track_id = tracked_persons[i].id;
            pd.x1 = bx1 - INTRUSION_FRAME_X_OFFSET;
            pd.y1 = by1 - get_y_offset();
            pd.x2 = bx2 - INTRUSION_FRAME_X_OFFSET;
            pd.y2 = by2 - get_y_offset();
            pd.prob = tracked_persons[i].score;
            pd.in_zone = true;
            pd.zone_overlap = overlap;
            zone_intruders.push_back(pd);
        }
    }
    
    /* Deduplicate overlapping bounding boxes representing the same person */
    deduplicate_zone_detections(zone_intruders, SAME_PERSON_IOU);

    for (i = 0; i < zone_intruders.size(); i++)
    {
        int32_t track_id = zone_intruders[i].track_id;
        if (saved_events.find(track_id) == saved_events.end())
        {
            saved_events.insert(track_id);
            bool event_ready = (0 == total_intrusions) ||
                               ((frame_count - last_intrusion_event_frame) >= EVENT_COOLDOWN_FRAMES);
            if (event_ready)
            {
                last_intrusion_event_frame = frame_count;
                total_intrusions++;
                std::string entry = "Frame " + std::to_string(frame_count) +
                                    " - Intruder ID" + std::to_string(track_id);
                alert_log.push_back(entry);
                if (alert_log.size() > MAX_ALERT_LINES)
                {
                    alert_log.erase(alert_log.begin());
                }
                printf("[INTRUSION] ID%d @ frame %u\n", track_id, frame_count);
            }
        }
    }
    
    mtx.unlock();
    return;
}

/*****************************************
* Function Name : draw_bounding_box
* Description   : Draw bounding box on image and intrusion zone logic. 
*                 Must be called before resizing the display image.
* Arguments     : -
* Return value  : 0 if succeeded
*               not 0 otherwise
******************************************/
void draw_bounding_box(void)
{
    /* This mutex processing is for measuring the exact processing time and is not suitable for production. */
    mtx.lock();
    std::stringstream stream;
    std::string result_str;
    size_t i = 0;
    
    /* 1. Draw the Intrusion Zone */
    int zx1 = (int)(ZONE_X1_NORM * INTRUSION_FRAME_WIDTH);
    int zy1 = (int)(ZONE_Y1_NORM * INTRUSION_FRAME_HEIGHT);
    int zx2 = (int)(ZONE_X2_NORM * INTRUSION_FRAME_WIDTH);
    int zy2 = (int)(ZONE_Y2_NORM * INTRUSION_FRAME_HEIGHT);
    int zw = zx2 - zx1;
    int zh = zy2 - zy1;
    
    uint32_t zone_color = (zone_intruders.size() > 0) ? RED_DATA : YELLOW_DATA;
    if (!g_headless_mode)
    {
        img.draw_rect(zx1 + (zw/2), zy1 + (zh/2), zw, zh, "RESTRICTED ZONE", zone_color, BLACK_DATA);
    }

    print_det.clear();

    /* 2. Optional debug view for tracked persons outside the zone. */
#if DRAW_NON_INTRUDER_TRACKS
    if (!g_headless_mode)
    {
        for (i = 0; i < tracked_persons.size(); i++)
        {
            bool is_intruder = false;
            for (size_t j = 0; j < zone_intruders.size(); j++)
            {
                if (tracked_persons[i].id == zone_intruders[j].track_id)
                {
                    is_intruder = true;
                    break;
                }
            }
            if (is_intruder)
            {
                continue;
            }

            stream.str("");
            stream << "ID" << tracked_persons[i].id << " "
                   << std::fixed << std::setprecision(2) << tracked_persons[i].score;
            result_str = stream.str();

            float w = tracked_persons[i].x2 - tracked_persons[i].x1;
            float h = tracked_persons[i].y2 - tracked_persons[i].y1;
            float cx = tracked_persons[i].x1 - INTRUSION_FRAME_X_OFFSET + (w / 2.0f);
            float cy = tracked_persons[i].y1 - get_y_offset() + (h / 2.0f);

            img.draw_rect((int)cx, (int)cy, (int)w, (int)h,
                result_str.c_str(), GREEN_DATA, BLACK_DATA);
        }
    }
#endif
    
    /* 3. Draw bounding boxes for intruders and save each new event once. */
    for (i = 0; i < zone_intruders.size(); i++)
    {
        if (!g_headless_mode)
        {
            /* Clear string stream for bounding box labels */
            stream.str("");
            stream << "INTRUDER ID" << zone_intruders[i].track_id << " "
                   << std::fixed << std::setprecision(2) << zone_intruders[i].prob;
            result_str = stream.str();
            
            float w = zone_intruders[i].x2 - zone_intruders[i].x1;
            float h = zone_intruders[i].y2 - zone_intruders[i].y1;
            float cx = zone_intruders[i].x1 + (w/2.0f);
            float cy = zone_intruders[i].y1 + (h/2.0f);
            
            img.draw_rect((int)cx, (int)cy, (int)w, (int)h, 
                result_str.c_str(), RED_DATA, WHITE_DATA);
        }

#if SAVE_INTRUSION_SNAPSHOTS
        int32_t track_id = zone_intruders[i].track_id;
        if (snapshot_saved_events.find(track_id) == snapshot_saved_events.end())
        {
            mkdir(SNAPSHOT_DIR, 0755);
            std::string image_path = std::string(SNAPSHOT_DIR) + "/intruder_id" +
                                     std::to_string(track_id) + "_frame" +
                                     std::to_string(frame_count) + ".jpg";
            cv::imwrite(image_path, img.get_mat());

            std::ofstream log_file(SNAPSHOT_LOG_FILE, std::ios::app);
            if (log_file.is_open())
            {
                log_file << "frame_" << frame_count << ","
                         << track_id << ","
                         << zone_intruders[i].prob << ","
                         << zone_intruders[i].x1 << ","
                         << zone_intruders[i].y1 << ","
                         << zone_intruders[i].x2 << ","
                         << zone_intruders[i].y2 << "\n";
            }
            snapshot_saved_events.insert(track_id);
        }
#endif
    }
    
    /* 4. Publish zone + all tracked detections via ZeroMQ for SmartIP engine Cairo overlay */
    std::vector<DetectionCoord> zmq_coords;

    /* Restricted Zone rectangle */
    {
        DetectionCoord zc;
        zc.x1 = (float)zx1;
        zc.y1 = (float)zy1;
        zc.x2 = (float)zx2;
        zc.y2 = (float)zy2;
        zc.conf = 1.0f;
        zc.label = "RESTRICTED ZONE";
        zc.color = (zone_intruders.size() > 0) ? "#FF0000" : "#FFFF00";
        zmq_coords.push_back(zc);
    }

    /* Intruders inside zone (Red) */
    for (size_t k = 0; k < zone_intruders.size(); k++)
    {
        DetectionCoord dc;
        dc.x1 = zone_intruders[k].x1;
        dc.y1 = zone_intruders[k].y1;
        dc.x2 = zone_intruders[k].x2;
        dc.y2 = zone_intruders[k].y2;
        dc.conf = zone_intruders[k].prob;
        dc.label = "INTRUDER ID" + std::to_string(zone_intruders[k].track_id);
        dc.color = "#FF0000";
        zmq_coords.push_back(dc);
    }

    /* Tracked persons outside zone (Green) */
    for (size_t k = 0; k < tracked_persons.size(); k++)
    {
        bool is_intruder = false;
        for (size_t j = 0; j < zone_intruders.size(); j++)
        {
            if (tracked_persons[k].id == zone_intruders[j].track_id)
            {
                is_intruder = true;
                break;
            }
        }
        if (is_intruder) continue;

        DetectionCoord dc;
        dc.x1 = std::max(0.0f, tracked_persons[k].x1 - INTRUSION_FRAME_X_OFFSET);
        dc.y1 = std::max(0.0f, tracked_persons[k].y1 - get_y_offset());
        dc.x2 = std::min((float)INTRUSION_FRAME_WIDTH, tracked_persons[k].x2 - INTRUSION_FRAME_X_OFFSET);
        dc.y2 = std::min((float)INTRUSION_FRAME_HEIGHT, tracked_persons[k].y2 - get_y_offset());
        dc.conf = tracked_persons[k].score;
        dc.label = "PERSON ID" + std::to_string(tracked_persons[k].id);
        dc.color = "#00FF00";
        zmq_coords.push_back(dc);
    }

    g_zmq_pub.publish_coords(g_options.lens, "intrusion_detection",
                            INTRUSION_FRAME_WIDTH, INTRUSION_FRAME_HEIGHT,
                            zmq_coords, frame_count, 30.0f,
                            (int)zone_intruders.size(), (int)total_intrusions);

    mtx.unlock();
    return;
}

/*****************************************
* Function Name : print_result
* Description   : print the result on display.
* Arguments     : -
* Return value  : 0 if succeeded
*               not 0 otherwise
******************************************/
int8_t print_result(Image* img, cv::Mat& proc_image)
{
    /* This mutex processing is for measuring the exact processing time and is not suitable for production. */
    mtx.lock();
    std::stringstream stream;
    std::string str = "";
    double total_time = ai_time + pre_time + post_time;
    uint8_t str_count = 1;
    #ifdef IS_V2H_OR_V2N
    bool gpu_scaled_display = (proc_image.cols <= INTRUSION_FRAME_WIDTH);
    uint32_t draw_offset_x = gpu_scaled_display ? TEXT_WIDTH_OFFSET : (TEXT_START_X + TEXT_WIDTH_OFFSET);
    #else /* for V2L */
    bool gpu_scaled_display = false;
    uint32_t draw_offset_x = DRPAI_IN_WIDTH * RESIZE_SCALE + TEXT_WIDTH_OFFSET;
    str_count--;
    #endif
    uint32_t display_text_bottom = gpu_scaled_display ? proc_image.rows : IMAGE_OUTPUT_HEIGHT;
    uint8_t time_width = 5;
    uint8_t time_precision = 1;
    uint32_t i = 0;

    /* Intrusion Alert Banner */
    if (zone_intruders.size() > 0)
    {
        stream.str("");
        stream << "!! INTRUSION: " << zone_intruders.size() << " person(s) !!";
        str = stream.str();
        img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_LARGE, RED_DATA, proc_image);
    }
    else
    {
        stream.str("");
        stream << "Monitoring Area (Secure)";
        str = stream.str();
        img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_LARGE, GREEN_DATA, proc_image);
    }

    str_count++;

    /* Draw Total Time Result on BGR image.*/
    stream.str("");
    stream << "Total AI Time [ms]: " << std::setw(time_width)<< std::setfill(' ') << std::fixed << std::setprecision(time_precision) << std::round(total_time * 10) / 10;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

     /* Draw Inference Time on BGR image.*/
    stream.str("");
    stream << "  Inference : " << std::setw(time_width) << std::fixed << std::setprecision(time_precision) << std::round(ai_time * 10) / 10;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

    /* Draw PreProcess Time on BGR image.*/
    stream.str("");
    stream << "  PreProcess : " << std::setw(time_width) << std::fixed << std::setprecision(time_precision) << std::round(pre_time * 10) / 10;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

    /* Draw PostProcess Time on BGR image.*/
    stream.str("");
    stream << "  PostProcess : " << std::setw(time_width) << std::fixed << std::setprecision(time_precision) << std::round(post_time * 10) / 10;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

    /* Insert empty lines.*/
    str_count++;
#ifdef DISP_CAM_FRAME_RATE
    /* Draw Camera Frame Rate on BGR image.*/
    uint8_t framerate_width = 3;
    stream.str("");
    stream << "Camera Frame Rate [fps]: " << std::setw(framerate_width) << (uint32_t)cap_fps;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);
#endif /* DISP_CAM_FRAME_RATE */
    /* Insert empty lines.*/
    str_count++;

    stream.str("");
    stream << "Tracked Persons: " << tracked_persons.size();
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

    stream.str("");
    stream << "In-Zone: " << zone_intruders.size();
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

    stream.str("");
    stream << "Events: " << total_intrusions;
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);

#if SAVE_INTRUSION_SNAPSHOTS
    stream.str("");
    stream << "Snapshots: " << snapshot_saved_events.size();
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);
#else
    stream.str("");
    stream << "Snapshots: OFF";
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++), CHAR_SCALE_SMALL, WHITE_DATA, proc_image);
#endif

    if (!alert_log.empty())
    {
        str_count++;
        for (i = 0; i < alert_log.size(); i++)
        {
            img->write_string_rgb(alert_log[i], ALIGHN_LEFT, draw_offset_x,
                                  LINE_HEIGHT_OFFSET + (LINE_HEIGHT * str_count++),
                                  CHAR_SCALE_SMALL, YELLOW_DATA, proc_image);
        }
    }

    /* Draw the termination method at the bottom.*/
    stream.str("");
    stream << "To terminate the application,";
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, 
                            display_text_bottom - LINE_HEIGHT*3, CHAR_SCALE_VERY_SMALL, WHITE_DATA, proc_image);
    stream.str("");
    stream << "press [Super]+[Tab] and press ENTER key.";
    str = stream.str();
    img->write_string_rgb(str, ALIGHN_LEFT, draw_offset_x, 
                            display_text_bottom - LINE_HEIGHT*2, CHAR_SCALE_VERY_SMALL, WHITE_DATA, proc_image);

    mtx.unlock();
    return 0;
}

/*****************************************
 * Function Name : mipi_cam_init
 * Description   : function to open camera or video source with respect to the source pipeline.
 ******************************************/
#ifndef IS_V2H_OR_V2N /* V2L */
void mipi_cam_init(void)
{
    int8_t ret = 0;
    const char* commands[7] =
    {
        "media-ctl -d /dev/media0 -r",
        "media-ctl -d /dev/media0 -l \"\'csi-10830400.csi2\':1 -> \'cru-ip-10830000.video\':0 [1]\"",
        "media-ctl -d /dev/media0 -l \"\'cru-ip-10830000.video\':1 -> \'CRU output\':0 [1]\"",
        "media-ctl -d /dev/media0 -V \"\'csi-10830400.csi2\':1 [fmt:UYVY8_2X8/640x480 field:none]\"",
        "media-ctl -d /dev/media0 -V \"\'ov5645 0-003c\':0 [fmt:UYVY8_2X8/640x480 field:none]\"",
        "media-ctl -d /dev/media0 -V \"\'cru-ip-10830000.video\':0 [fmt:UYVY8_2X8/640x480 field:none]\"",
        "media-ctl -d /dev/media0 -V \"\'cru-ip-10830000.video\':1 [fmt:UYVY8_2X8/640x480 field:none]\""    
    };

    /* media-ctl command */
    for (int i=0; i<7; i++)
    {
        printf("%s\n", commands[i]);
        ret = system(commands[i]);
        printf("system ret = %d\n", ret);
        if (ret<0)
        {
            printf("%s: failed media-ctl commands. index = %d\n", __func__, i);
            return;
        }
    }
}
#endif /* V2L */

/*****************************************
* Function Name : R_Inf_Thread
* Description   : Executes the DRP-AI inference thread
* Arguments     : threadid = thread identification
* Return value  : -
******************************************/
void *R_Inf_Thread(void *threadid)
{
    /*Semaphore Variable*/
    int32_t inf_sem_check = 0;

    /*Variable for getting Inference output data*/
    void* output_ptr;
    uint32_t out_size;

    /*Variable for Pre-processing parameter configuration*/
    s_preproc_param_t in_param;

    /*Variable for checking return value*/
    int8_t ret = 0;
    /*Variable for Performance Measurement*/
    static struct timespec start_time;
    static struct timespec inf_end_time;
    static struct timespec pre_start_time;
    static struct timespec pre_end_time;
    static struct timespec post_start_time;
    static struct timespec post_end_time;
    uint32_t drpai_recovery_count = 0;

    printf("Inference Thread Starting\n");
    in_param.pre_in_shape_w = DRPAI_IN_WIDTH;
    in_param.pre_in_shape_h = DRPAI_IN_HEIGHT;

    printf("Inference Loop Starting\n");
    /*Inference Loop Start*/
    while(1)
    {
        while(1)
        {
            /*Gets the Termination request semaphore value. If different then 1 Termination was requested*/
            /*Checks if sem_getvalue is executed wihtout issue*/
            errno = 0;
            ret = sem_getvalue(&terminate_req_sem, &inf_sem_check);
            if (0 != ret)
            {
                fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
                goto err;
            }
            /*Checks the semaphore value*/
            if (1 != inf_sem_check)
            {
                goto ai_inf_end;
            }
            /*Checks if image frame from Capture Thread is ready.*/
            if (inference_start.load())
            {
                break;
            }
            usleep(WAIT_TIME);
        }

        /*Gets Pre-process Start time*/
        ret = timespec_get(&pre_start_time, TIME_UTC);
        if (0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Pre-process Start Time\n");
            goto err;
        }

        in_param.pre_in_addr = (uintptr_t) drpai_buf->phy_addr;

        try
        {
            ret = preruntime.Pre(&in_param, &output_ptr, &out_size);
            if (0 < ret)
            {
                drpai_recovery_count++;
                if ((1 == drpai_recovery_count) ||
                    (0 == (drpai_recovery_count % DRPAI_RECOVERY_LOG_INTERVAL)))
                {
                    fprintf(stderr,
                            "[WARN] PreRuntime Pre() failed; skipping frame and continuing. recovery_count=%u\n",
                            drpai_recovery_count);
                }
                inference_start.store(0);
                usleep(DRPAI_RECOVERY_WAIT_US);
                continue;
            }
        }
        catch (const std::exception& e)
        {
            drpai_recovery_count++;
            if ((1 == drpai_recovery_count) ||
                (0 == (drpai_recovery_count % DRPAI_RECOVERY_LOG_INTERVAL)))
            {
                fprintf(stderr,
                        "[WARN] Exception during PreRuntime Pre(); skipping frame and continuing. recovery_count=%u: %s\n",
                        drpai_recovery_count, e.what());
            }
            inference_start.store(0);
            usleep(DRPAI_RECOVERY_WAIT_US);
            continue;
        }
        /*Gets AI Pre-process End Time*/
        ret = timespec_get(&pre_end_time, TIME_UTC);
        if ( 0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to Get Pre-process End Time\n");
            goto err;
        }

        /*Set Pre-processing output to be inference input. */
        try
        {
            runtime.SetInput(0, (float*)output_ptr);
        }
        catch (const std::exception& e)
        {
            fprintf(stderr, "[ERROR] Exception during runtime SetInput(): %s\n", e.what());
            goto err;
        }

        /*Pre-process Time Result*/
        pre_time = (timedifference_msec(pre_start_time, pre_end_time) * TIME_COEF);

        /*Gets inference starting time*/
        ret = timespec_get(&start_time, TIME_UTC);
        if (0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Inference Start Time\n");
            goto err;
        }

        bool run_success = false;
        std::string run_error;
        for (int32_t run_try = 1; run_try <= DRPAI_RUN_RETRY_COUNT; run_try++)
        {
            try
            {
                #ifdef IS_V2H_OR_V2N
                runtime.Run(drpai_freq);
                #else /* for V2L */
                runtime.Run();
                #endif
                run_success = true;
                break;
            }
            catch (const std::exception& e)
            {
                run_error = e.what();
                fprintf(stderr, "[WARN] runtime Run() failed on attempt %d/%d: %s\n",
                        run_try, DRPAI_RUN_RETRY_COUNT, run_error.c_str());

                if ((std::string::npos == run_error.find("DRPAI_START")) ||
                    (run_try >= DRPAI_RUN_RETRY_COUNT))
                {
                    break;
                }
                usleep(DRPAI_RUN_RETRY_WAIT_US);
            }
        }
        if (!run_success)
        {
            drpai_recovery_count++;
            if ((1 == drpai_recovery_count) ||
                (0 == (drpai_recovery_count % DRPAI_RECOVERY_LOG_INTERVAL)))
            {
                fprintf(stderr,
                        "[WARN] runtime Run() did not complete; skipping frame and continuing. recovery_count=%u: %s\n",
                        drpai_recovery_count, run_error.c_str());
            }
            inference_start.store(0);
            usleep(DRPAI_RECOVERY_WAIT_US);
            continue;
        }
        if (0 != drpai_recovery_count)
        {
            fprintf(stderr, "[INFO] DRP-AI recovered after %u skipped frame(s).\n", drpai_recovery_count);
            drpai_recovery_count = 0;
        }

        /*Gets AI Inference End Time*/
        ret = timespec_get(&inf_end_time, TIME_UTC);
        if ( 0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to Get Inference End Time\n");
            goto err;
        }
        /*Inference Time Result*/
        ai_time = (timedifference_msec(start_time, inf_end_time) * TIME_COEF);

        /*Gets Post-process starting time*/
        ret = timespec_get(&post_start_time, TIME_UTC);
        if (0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Post-process Start Time\n");
            goto err;
        }

        inference_start.store(0);

        /*Process to read the DRPAI output data.*/
        try
        {
            ret = get_result();
        }
        catch (const std::exception& e)
        {
            fprintf(stderr, "[ERROR] Exception while reading runtime output: %s\n", e.what());
            goto err;
        }
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get result from memory.\n");
            goto err;
        }

        /*CPU Post-Processing For YOLOv8n*/
        R_Post_Proc(drpai_output_buf);
        
        /* In Headless Mode, publish detections to ZeroMQ right after post-processing */
        if (g_headless_mode)
        {
            draw_bounding_box();
        }

        /*Gets Post-process End Time*/
        ret = timespec_get(&post_end_time, TIME_UTC);
        if ( 0 == ret)
        {
            fprintf(stderr, "[ERROR] Failed to Get Post-process End Time\n");
            goto err;
        }
        /*Post-process Time Result*/
        post_time = (timedifference_msec(post_start_time, post_end_time)*TIME_COEF);

        frame_count++;
    }
    /*End of Inference Loop*/

/*Error Processing*/
err:
    /*Set Termination Request Semaphore to 0*/
    sem_trywait(&terminate_req_sem);
    goto ai_inf_end;
/*AI Thread Termination*/
ai_inf_end:
    /*To terminate the loop in Capture Thread.*/
    printf("AI Inference Thread Terminated\n");
    pthread_exit(NULL);
}

/*****************************************
* Function Name : R_Capture_Thread
* Description   : Executes the V4L2 capture with Capture thread.
* Arguments     : threadid = thread identification
* Return value  : -
******************************************/
void *R_Capture_Thread(void *threadid)
{
    std::string &gstream = gstreamer_pipeline;
    printf("[INFO] GStreamer pipeline: %s\n", gstream.c_str());

    /*Semaphore Variable*/
    int32_t capture_sem_check = 0;
    int8_t ret = 0;
    /* Counter to wait for the camera to stabilize */
    uint8_t capture_stabe_cnt = CAPTURE_STABLE_COUNT;

#ifdef DISP_CAM_FRAME_RATE
    int32_t cap_cnt = -1;
    static struct timespec capture_time;
    static struct timespec capture_time_prev = { .tv_sec = 0, .tv_nsec = 0, };
#endif /* DISP_CAM_FRAME_RATE */

    cv::VideoCapture g_cap;
    cv::Mat g_frame;

    printf("Capture Thread Starting\n");

    g_cap.open(gstream, cv::CAP_GSTREAMER);
    if (!g_cap.isOpened())
    {
        fprintf(stderr, "[ERROR] Failed to open camera.\n");
        goto err;
    }

    while(1)
    {
        /*Gets the Termination request semaphore value. If different then 1 Termination was requested*/
        /*Checks if sem_getvalue is executed wihtout issue*/
        errno = 0;
        ret = sem_getvalue(&terminate_req_sem, &capture_sem_check);
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
            goto err;
        }
        /*Checks the semaphore value*/
        if (1 != capture_sem_check)
        {
            goto capture_end;
        }

        /* Capture camera image and stop updating the capture buffer */
        g_cap.read(g_frame);

#ifdef DISP_CAM_FRAME_RATE
        cap_cnt++;
        ret = timespec_get(&capture_time, TIME_UTC);
        proc_time_capture = (timedifference_msec(capture_time_prev, capture_time) * TIME_COEF);
        capture_time_prev = capture_time;

        int idx = cap_cnt % SIZE_OF_ARRAY(array_cap_time);
        array_cap_time[idx] = (uint32_t)proc_time_capture;
        int arraySum = std::accumulate(array_cap_time, array_cap_time + SIZE_OF_ARRAY(array_cap_time), 0);
        double arrayAvg = 1.0 * arraySum / SIZE_OF_ARRAY(array_cap_time);
        cap_fps = 1.0 / arrayAvg * 1000.0 + 0.5;
#endif /* DISP_CAM_FRAME_RATE */

        /* Breaking the loop if no video frame is detected */
        if (g_frame.empty())
        {
            fprintf(stderr, "[ERROR] Failed to get capture image.\n");
            goto err;
        }
        else
        {
            /* The frame is copied as raw bytes, so its layout must match the pipeline. */
            if ((CV_8UC3 != g_frame.type()) || !g_frame.isContinuous() ||
                (CAM_IMAGE_WIDTH != g_frame.cols) || (g_input_frame_height != g_frame.rows))
            {
                fprintf(stderr, "[ERROR] Unexpected frame %dx%d type %d, expected %dx%d BGR.\n",
                        g_frame.cols, g_frame.rows, g_frame.type(), CAM_IMAGE_WIDTH, g_input_frame_height);
                goto err;
            }
            /* Do not process until the camera stabilizes, because the image is unreliable until the camera stabilizes. */
            if( capture_stabe_cnt > 0 )
            {
                capture_stabe_cnt--;
            }
            else
            {
                if (!inference_start.load())
                {
                    mtx.lock();
                    /* The area below the frame stays black: drpai_buf is zeroed at startup. */
                    memcpy(drpai_buf->mem, g_frame.data, g_frame.total() * g_frame.elemSize());
                    /* Flush buffer */
                    ret = buffer_flush_dmabuf(drpai_buf->idx, drpai_buf->size);
                    if (0 != ret)
                    {
                        mtx.unlock();
                        goto err;
                    }
                    mtx.unlock();
                    inference_start.store(1); /* Flag for AI Inference Thread. */
                }

                if (!g_headless_mode && !img_obj_ready.load())
                {
                    mtx.lock();
                    capture_image = g_frame(cv::Rect(INTRUSION_FRAME_X_OFFSET,
                                                     get_y_offset(),
                                                     INTRUSION_FRAME_WIDTH,
                                                     INTRUSION_FRAME_HEIGHT)).clone();
                    img.set_mat(capture_image);
                    mtx.unlock();
                    img_obj_ready.store(1); /* Flag for Img Thread. */
                }
            }
        }
    } /*End of Loop*/

/*Error Processing*/
err:
    sem_trywait(&terminate_req_sem);
    goto capture_end;

capture_end:
    g_cap.release();
    /*To terminate the loop in AI Inference Thread.*/
    inference_start.store(1);

    printf("Capture Thread Terminated\n");
    pthread_exit(NULL);
}

/*****************************************
* Function Name : R_Img_Thread
* Description   : Executes img proc with img thread
* Arguments     : threadid = thread identification
* Return value  : -
******************************************/
#ifdef IS_V2H_OR_V2N
void *R_Img_Thread(void *threadid)
{
    /*Semaphore Variable*/
    int32_t hdmi_sem_check = 0;
    /*Variable for checking return value*/
    int8_t ret = 0;
    
    printf("Image Thread Starting\n");
    while(1)
    {
        /*Gets The Termination Request Semaphore Value, If Different Then 1 Termination Is Requested*/
        /*Checks If sem_getvalue Is Executed Without Issue*/
        errno = 0;
        ret = sem_getvalue(&terminate_req_sem, &hdmi_sem_check);
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
            goto err;
        }
        /*Checks the semaphore value*/
        if (1 != hdmi_sem_check)
        {
            goto hdmi_end;
        }
        /* Check img_obj_ready flag which is set in Capture Thread. */
        if (img_obj_ready.load())
        {
            try
            {
                /* Draw bounding box on image. */
                draw_bounding_box();

                /* GLES/Wayland scales the smaller texture to the HDMI window on GPU. */
                proc_image = img.get_mat().clone();
                print_result(&img, proc_image);
            }
            catch (const cv::Exception& e)
            {
                fprintf(stderr, "[WARN] OpenCV display processing failed; skipping frame: %s\n", e.what());
                img_obj_ready.store(0);
                continue;
            }

            if (!hdmi_obj_ready.load())
            {
                hdmi_obj_ready.store(1); /* Flag for Display Thread. */
            }
            img_obj_ready.store(0);
        }
        usleep(WAIT_TIME); //wait 1 tick time
    } /*End Of Loop*/

/*Error Processing*/
err:
    /*Set Termination Request Semaphore To 0*/
    sem_trywait(&terminate_req_sem);
    goto hdmi_end;

hdmi_end:
    /*To terminate the loop in Capture Thread.*/
    img_obj_ready.store(0);
    printf("Img Thread Terminated\n");
    pthread_exit(NULL);
}
#endif /* IS_V2H_OR_V2N */

/*****************************************
* Function Name : R_Display_Thread
* Description   : Executes the HDMI Display with Display thread
* Arguments     : threadid = thread identification
* Return value  : -
******************************************/
#ifdef IS_V2H_OR_V2N
void *R_Display_Thread(void *threadid)
{
    /*Semaphore Variable*/
    int32_t hdmi_sem_check = 0;
    /*Variable for checking return value*/
    int8_t ret = 0;
    /* Initialize waylad */
    ret = wayland.init(IMAGE_OUTPUT_WIDTH, IMAGE_OUTPUT_HEIGHT, CAM_IMAGE_CHANNEL_BGR,
                       false, INTRUSION_FRAME_WIDTH, INTRUSION_FRAME_HEIGHT);
    if(0 != ret)
    {
        fprintf(stderr, "[ERROR] Failed to initialize Image for Wayland\n");
        goto err;
    }
    printf("Display Thread Starting\n");
    while(1)
    {
        /*Gets The Termination Request Semaphore Value, If Different Then 1 Termination Is Requested*/
        /*Checks If sem_getvalue Is Executed Without Issue*/
        errno = 0;
        ret = sem_getvalue(&terminate_req_sem, &hdmi_sem_check);
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
            goto err;
        }
        /*Checks the semaphore value*/
        if (1 != hdmi_sem_check)
        {
            goto hdmi_end;
        }
        /* Check hdmi_obj_ready flag which is set in Capture Thread. */
        if (hdmi_obj_ready.load())
        {
            /*Update Wayland. GLES uploads BGR texture and scales it on GPU. */
            wayland.commit(proc_image.data, NULL);
            hdmi_obj_ready.store(0);
        }
        usleep(WAIT_TIME); //wait 1 tick timedg
    } /*End Of Loop*/

/*Error Processing*/
err:
    /*Set Termination Request Semaphore To 0*/
    sem_trywait(&terminate_req_sem);
    goto hdmi_end;

hdmi_end:
    /*To terminate the loop in Capture Thread.*/
    hdmi_obj_ready.store(0);
    printf("Display Thread Terminated\n");
    pthread_exit(NULL);
}
#endif /* IS_V2H_OR_V2N */

/*****************************************
* Function Name : R_Kbhit_Thread
* Description   : Executes the Keyboard hit thread (checks if enter key is hit)
* Arguments     : threadid = thread identification
* Return value  : -
******************************************/
void *R_Kbhit_Thread(void *threadid)
{
    /*Semaphore Variable*/
    int32_t kh_sem_check = 0;
    /*Variable to store the getchar() value*/
    int32_t c = 0;
    /*Variable for checking return value*/
    int8_t ret = 0;

    printf("Key Hit Thread Starting\n");

    printf("************************************************\n");
    printf("* Press ENTER key to quit. *\n");
    printf("************************************************\n");

    /*Set Standard Input to Non Blocking*/
    errno = 0;
    ret = fcntl(0, F_SETFL, O_NONBLOCK);
    if (-1 == ret)
    {
        fprintf(stderr, "[ERROR] Failed to run fctnl(): errno=%d\n", errno);
        goto err;
    }

    while(1)
    {
        /*Gets the Termination request semaphore value. If different then 1 Termination was requested*/
        /*Checks if sem_getvalue is executed wihtout issue*/
        errno = 0;
        ret = sem_getvalue(&terminate_req_sem, &kh_sem_check);
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
            goto err;
        }
        /*Checks the semaphore value*/
        if (1 != kh_sem_check)
        {
            goto key_hit_end;
        }

        c = getchar();
        if (EOF != c)
        {
            /* When key is pressed. */
            printf("[INFO] Key Detected.\n");
            goto err;
        }
        else
        {
            /* When nothing is pressed. */
            usleep(WAIT_TIME);
        }
    }

/*Error Processing*/
err:
    /*Set Termination Request Semaphore to 0*/
    sem_trywait(&terminate_req_sem);
    goto key_hit_end;

key_hit_end:
    printf("Key Hit Thread Terminated\n");
    pthread_exit(NULL);
}

/*****************************************
* Function Name : R_Main_Process
* Description   : Runs the main process loop
* Arguments     : -
* Return value  : 0 if succeeded
*                 not 0 otherwise
******************************************/
int8_t R_Main_Process()
{
    /*Main Process Variables*/
    int8_t main_ret = 0;
    /*Semaphore Related*/
    int32_t sem_check = 0;
    /*Variable for checking return value*/
    int8_t ret = 0;

    #ifndef IS_V2H_OR_V2N /* for V2L */
    /* Initialize waylad */
    ret = wayland.init(IMAGE_OUTPUT_WIDTH, IMAGE_OUTPUT_HEIGHT, IMAGE_OUTPUT_CHANNEL_BGRA);
    if(0 != ret)
    {
        fprintf(stderr, "[ERROR] Failed to initialize Image for Wayland\n");
        goto err;
    }
    #endif

    printf("Main Loop Starts\n");
    while(1)
    {
        /*Gets the Termination request semaphore value. If different then 1 Termination was requested*/
        errno = 0;
        ret = sem_getvalue(&terminate_req_sem, &sem_check);
        if (0 != ret)
        {
            fprintf(stderr, "[ERROR] Failed to get Semaphore Value: errno=%d\n", errno);
            goto err;
        }
        /*Checks the semaphore value*/
        if (1 != sem_check)
        {
            goto main_proc_end;
        }

        #ifndef IS_V2H_OR_V2N /* for V2L */
        /* Check img_obj_ready flag which is set in Capture Thread. */
        if (img_obj_ready.load())
        {
            try
            {
                /* Draw bounding box on image. */
                draw_bounding_box();

                /* Convert output image size. */
                img.convert_size(INTRUSION_FRAME_WIDTH, DRPAI_OUT_WIDTH, display_padding);

                /*Displays AI Inference Results on display.*/
                proc_image = img.get_mat().clone();
                print_result(&img, proc_image);

                /*Update Wayland*/
                display_image = proc_image;
                cv::cvtColor(display_image, display_image, cv::COLOR_BGR2BGRA);
                wayland.commit(display_image.data, NULL);
            }
            catch (const cv::Exception& e)
            {
                fprintf(stderr, "[WARN] OpenCV display processing failed; skipping frame: %s\n", e.what());
            }
            img_obj_ready.store(0);
        }
        #endif /* V2L */

        /*Wait for 1 TICK.*/
        usleep(WAIT_TIME);
    }

/*Error Processing*/
err:
    sem_trywait(&terminate_req_sem);
    main_ret = 1;
    goto main_proc_end;
/*Main Processing Termination*/
main_proc_end:
    /*To terminate the loop in Capture Thread.*/
    img_obj_ready.store(0);
    printf("Main Process Terminated\n");
    return main_ret;
}

/*****************************************
* Function Name : get_drpai_start_addr
* Description   : Function to get the start address of DRPAImem.
* Arguments     : drpai_fd: DRP-AI file descriptor
* Return value  : If non-zero, DRP-AI memory start address.
*                 0 is failure.
******************************************/
uint64_t get_drpai_start_addr(int drpai_fd)
{
    int ret = 0;
    drpai_data_t drpai_data;

    errno = 0;
    ret = ioctl(drpai_fd , DRPAI_GET_DRPAI_AREA, &drpai_data);
    if (-1 == ret)
    {
        fprintf(stderr, "[ERROR] Failed to get DRP-AI Memory Area : errno=%d\n", errno);
        return 0;
    }

    return drpai_data.address;
}

/*****************************************
* Function Name : init_drpai
* Description   : Function to initialize DRP-AI.
* Arguments     : drpai_fd: DRP-AI file descriptor
* Return value  : If non-zero, DRP-AI memory start address.
*                 0 is failure.
******************************************/
uint64_t init_drpai(int drpai_fd)
{
    uint64_t drpai_addr = 0;

    drpai_addr = get_drpai_start_addr(drpai_fd);
    if (drpai_addr == 0)
    {
        return 0;
    }

    return drpai_addr;
}

int32_t main(int32_t argc, char * argv[])
{
    /* Configure TVM threading to PASSIVE so it doesn't spin at 100% CPU */
    setenv("TVM_THREAD_POOL_SPIN_COUNT", "0", 0);
    setenv("TVM_NUM_THREADS", "1", 0);
    setenv("TVM_BIND_THREADS", "0", 0);

    int8_t ret = 0;
    int8_t main_proc = 0;
    int drpai_fd = -1;
    uint64_t drpaimem_addr_start = 0;
    bool runtime_status = false;
    bool dmabuf_allocated = false;
    InOutDataType input_data_type;
    std::string media_port = "";
    
    /* Default DRPAI Frequency */
    drpai_freq = DRPAI_FREQ;
    
    printf("RZ/V AI SDK Sample Application: Human Intrusion Detection\n");
    printf("[INFO] Build target %s\n", build_target_name());
    printf("[INFO] Runtime bundle %s\n", model_dir.c_str());

    if (!parse_app_options(argc, argv, g_options))
    {
        return -1;
    }
    g_headless_mode = g_options.headless;
    #ifndef IS_V2H_OR_V2N
    g_headless_mode = false; /* V2L always uses the display */
    #endif
    printf("[INFO] Output: %s\n", g_headless_mode ? "headless (ZMQ -> smartip_engine)" : "HDMI window + ZMQ");
    if (0 != g_options.drpai_freq)
    {
        drpai_freq = g_options.drpai_freq;
    }
    printf("[INFO] DRP-AI Frequency %d\n", drpai_freq);
    if (!validate_runtime_bundle())
    {
        ret = -1;
        goto end_main;
    }

    /* Load Label from label_list file */
    label_file_map = load_label_file(label_list);
    if (label_file_map.empty())
    {
        fprintf(stderr,"[ERROR] Failed to load label file: %s\n", label_list.c_str());
        ret = -1;
        goto end_main;
    }

    #ifdef IS_V2H_OR_V2N
    /* Disable OpenCVA so OpenCV resize/draw does not compete with DRP-AI. */
    unsigned long OCA_list[OCA_LIST_NUM];
    for (int i = 0; i < OCA_LIST_NUM; i++)
    {
        OCA_list[i] = 0;
    }
    OCA_Activate(&OCA_list[0]);
    printf("Disable OpenCVA\n");
    #endif /* IS_V2H_OR_V2N */

    #ifndef IS_V2H_OR_V2N /* V2L */
    /* MIPI Camera Setup */
    mipi_cam_init();
    #endif /* V2L */

    /* Get camera input: command line, then MIPI (ISP output), then USB */
    media_port = g_options.source;
    if (media_port == "")
    {
        media_port = mipi_input::find_camera();
    }
    if (media_port == "")
    {
        #ifdef IS_V2H_OR_V2N
        fprintf(stderr, "[WARN] No MIPI camera (/dev/video0fr, /dev/video1fr). Trying USB camera.\n");
        media_port = query_device_status("usb");
        #else /* for V2L */
        media_port = query_device_status("RZG2L_CRU");
        #endif
    }
    if (media_port == "")
    {
        if (0 == access("/dev/video0", F_OK))
        {
            media_port = "/dev/video0";
            fprintf(stderr, "[WARN] %s was not found by v4l2-ctl. Falling back to %s.\n",
                    INPUT_CAM_NAME, media_port.c_str());
        }
        else
        {
            fprintf(stderr,"[ERROR] %s is not connected.\n", INPUT_CAM_NAME);
            ret = -1;
            goto end_main;
        }
    }
    
    /* Remove line break in media_port */
    media_port.erase(std::remove(media_port.begin(), media_port.end(), '\n'), media_port.end());
    /* Set Gstreamer Pipeline */
    if (mipi_input::is_mipi_source(media_port))
    {
        gstreamer_pipeline = mipi_input::build_pipeline(media_port);
        g_input_frame_height = mipi_input::FRAME_HEIGHT;
    }
    else
    {
        gstreamer_pipeline = "v4l2src device=" + media_port + " io-mode=dmabuf ! video/x-raw, width=" +
                             std::to_string(CAM_IMAGE_WIDTH) + ", height=" + std::to_string(CAM_IMAGE_HEIGHT) +
                             " ,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! "
                             "appsink drop=true max-buffers=1 sync=false";
    }
    printf("[INFO] Camera source: %s\n", media_port.c_str());
    /* Keep the full 4:3 camera frame visible inside the 16:9 HDMI surface. */
    display_padding = true;

    errno = 0;
    drpai_fd = open("/dev/drpai0", O_RDWR);
    if (0 > drpai_fd)
    {
        fprintf(stderr, "[ERROR] Failed to open DRP-AI Driver : errno=%d\n", errno);
        ret = -1;
        goto end_main;
    }

    drpaimem_addr_start = init_drpai(drpai_fd);
    if ((uint64_t)NULL == drpaimem_addr_start)
    {
        fprintf(stderr, "[ERROR] Failed to get DRP-AI memory area start address.\n");
        ret = -1;
        goto end_main;
    }

    /*Initialize DRP-AI (Get DRP-AI memory address and set DRP-AI frequency)*/
    /*Initialize Pre-processing Runtime (Load Pre-processing Runtime Object files)*/
    try
    {
        #ifdef IS_V2H_OR_V2N
        ret = preruntime.Load(pre_dir);
        #else /* for V2L */
        ret = preruntime.Load(pre_dir, DRPAI_MEM_OFFSET);
        #endif
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "[ERROR] Exception during PreRuntime Load(): %s\n", e.what());
        ret = -1;
        goto end_main;
    }
    if (0 < ret)
    {
        fprintf(stderr, "[ERROR] Failed to run Pre-processing Runtime Load().\n");
        ret = -1;
        goto end_main;
    }

    /*Initialize DRP-AI TVM[*1] Runtime object */
    /*Load DRP-AI TVM[*1] Model Object files */
    try
    {
        #ifdef IS_V2H_OR_V2N
        runtime_status = runtime.LoadModel(model_dir, drpaimem_addr_start);
        #else /* for V2L */
        runtime_status = runtime.LoadModel(model_dir, drpaimem_addr_start + DRPAI_MEM_OFFSET);
        #endif
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "[ERROR] Exception during runtime LoadModel(): %s\n", e.what());
        ret = -1;
        goto end_main;
    }
    if (!runtime_status)
    {
        fprintf(stderr, "[ERROR] Failed to load model.\n");
        ret = -1;
        goto end_main;
    }

    input_data_type = runtime.GetInputDataType(0);
    if (InOutDataType::FLOAT32 == input_data_type)
    {
        /* Do nothing. */
    }
    else if (InOutDataType::FLOAT16 == input_data_type)
    {
        fprintf(stderr, "[ERROR] Input data type is FP16. This application expects FP32 pre-runtime output.\n");
        ret = -1;
        goto end_main;
    }
    else
    {
        fprintf(stderr, "[ERROR] Input data type is neither FP32 nor FP16.\n");
        ret = -1;
        goto end_main;
    }

    /* Allocate DMA buffer after model load, matching the stable R01 startup order. */
    drpai_buf = (dma_buffer *)malloc(sizeof(dma_buffer));
    if (NULL == drpai_buf)
    {
        fprintf(stderr, "[ERROR] Failed to allocate drpai_buf object\n");
        ret = -1;
        goto end_main;
    }
    ret = buffer_alloc_dmabuf(drpai_buf, CAM_IMAGE_WIDTH*CAM_IMAGE_WIDTH*CAM_IMAGE_CHANNEL_BGR);
    if (-1 == ret)
    {
        fprintf(stderr, "[ERROR] Failed to Allocate DMA buffer for the drpai_buf\n");
        ret = -1;
        goto end_main;
    }
    memset(drpai_buf->mem, 0, drpai_buf->size);
    dmabuf_allocated = true;

    ret = img.init(INTRUSION_FRAME_WIDTH, INTRUSION_FRAME_HEIGHT, CAM_IMAGE_CHANNEL_BGR,
                   IMAGE_OUTPUT_WIDTH, IMAGE_OUTPUT_HEIGHT, IMAGE_OUTPUT_CHANNEL_BGRA);
    if (0 != ret)
    {
        fprintf(stderr, "[ERROR] Failed to initialize Image object.\n");
        ret = -1;
        goto end_main;
    }

    /* Initialize ZeroMQ publisher on port 5557 (relayed by ai_engine.py to 5555) */
    g_zmq_pub.init(g_options.zmq_port);

    /*Termination Request Semaphore Initialization*/
    /*Initialized value at 1.*/
    sem_init(&terminate_req_sem, 0, 1);

    /*Create Key Hit Thread*/
    ret = pthread_create(&kbhit_thread, NULL, R_Kbhit_Thread, NULL);
    if (0 != ret)
    {
        fprintf(stderr, "[ERROR] Failed to create Key Hit Thread.\n");
        ret = -1;
        goto end_threads;
    }

    /*Create Capture Thread*/
    ret = pthread_create(&capture_thread, NULL, R_Capture_Thread, NULL);
    if (0 != ret)
    {
        sem_trywait(&terminate_req_sem);
        fprintf(stderr, "[ERROR] Failed to create Capture Thread.\n");
        ret = -1;
        goto end_threads;
    }

    /*Create AI Inference Thread*/
    ret = pthread_create(&ai_inf_thread, NULL, R_Inf_Thread, NULL);
    if (0 != ret)
    {
        sem_trywait(&terminate_req_sem);
        fprintf(stderr, "[ERROR] Failed to create AI Inference Thread.\n");
        ret = -1;
        goto end_threads;
    }

#ifdef IS_V2H_OR_V2N
    if (!g_headless_mode)
    {
        /*Create Img Proc Thread*/
        ret = pthread_create(&img_thread, NULL, R_Img_Thread, NULL);
        if (0 != ret)
        {
            sem_trywait(&terminate_req_sem);
            fprintf(stderr, "[ERROR] Failed to create Image Proc Thread.\n");
            ret = -1;
            goto end_threads;
        }

        /*Create Display Thread*/
        ret = pthread_create(&hdmi_thread, NULL, R_Display_Thread, NULL);
        if (0 != ret)
        {
            sem_trywait(&terminate_req_sem);
            fprintf(stderr, "[ERROR] Failed to create Display Thread.\n");
            ret = -1;
            goto end_threads;
        }
    }
    else
    {
        printf("[INFO] Running in Headless Mode: HDMI display threads disabled to save CPU!\n");
    }
#endif /* IS_V2H_OR_V2N */

    /*Main Processing*/
    main_proc = R_Main_Process();
    if (0 != main_proc)
    {
        fprintf(stderr, "[ERROR] Error during Main Process\n");
        ret = -1;
    }
    goto end_threads;

end_threads:
    if(0 == wait_join(&kbhit_thread, KEY_THREAD_TIMEOUT))
    {
        printf("Key Hit Thread exited normally.\n");
    }
    else
    {
        printf("Key Hit Thread exited with Error.\n");
        ret = -1;
    }

    if(0 == wait_join(&capture_thread, CAPTURE_TIMEOUT))
    {
        printf("Capture Thread exited normally.\n");
    }
    else
    {
        printf("Capture Thread exited with Error.\n");
        ret = -1;
    }

    if(0 == wait_join(&ai_inf_thread, AI_THREAD_TIMEOUT))
    {
        printf("AI Inference Thread exited normally.\n");
    }
    else
    {
        printf("AI Inference Thread exited with Error.\n");
        ret = -1;
    }

#ifdef IS_V2H_OR_V2N
    if (!g_headless_mode)
    {
        if(0 == wait_join(&img_thread, IMAGE_THREAD_TIMEOUT))
        {
            printf("Image Proc Thread exited normally.\n");
        }
        else
        {
            printf("Image Proc Thread exited with Error.\n");
            ret = -1;
        }

        if(0 == wait_join(&hdmi_thread, DISPLAY_THREAD_TIMEOUT))
        {
            printf("Display Thread exited normally.\n");
        }
        else
        {
            printf("Display Thread exited with Error.\n");
            ret = -1;
        }
    }
#endif /* IS_V2H_OR_V2N */

    sem_destroy(&terminate_req_sem);
    goto end_main;
end_main:
    if (!g_headless_mode)
    {
        wayland.exit();
    }
    if (dmabuf_allocated)
    {
        buffer_free_dmabuf(drpai_buf);
    }
    if (NULL != drpai_buf)
    {
        free(drpai_buf);
        drpai_buf = NULL;
    }
    if (0 < drpai_fd)
    {
        errno = 0;
        int close_ret = close(drpai_fd);
        if (0 != close_ret)
        {
            fprintf(stderr, "[ERROR] Failed to close DRP-AI Driver: errno=%d\n", errno);
            ret = -1;
        }
    }
    printf("Application End\n");
    return ret;
}
