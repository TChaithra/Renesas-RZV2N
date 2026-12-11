#!/usr/bin/env python3
"""
Occupancy Counting — NXP i.MX8MP, Cairo overlay, RTSP  [v8]
=============================================================
v8 fixes over v7:
  - Tracking stability: GHOST_MAX_AGE raised 2→8, tracks survive brief occlusions
  - BT_MIN_HITS lowered 6→3: boxes appear faster, fewer "late pop-in" artifacts
  - MAX_CENTRE_DIST raised 40→80px: re-ID works across larger frame movements
  - BOX_EMA_ALPHA raised 0.18→0.35: boxes follow moving people without lag
  - BT_STABLE_HITS raised 15→25: stability freeze kicks in later (less lag)
  - Two-stage cost matrix rewritten: pure IoU first, centre-dist only as tiebreak
  - BT_MAX_AGE raised 25→40: confirmed tracks survive longer occlusions
  - OCC_WINDOW lowered 11→7: faster response while still smoothing spikes
  - Added STRONG_IOU_THRESH gating — bad matches rejected cleanly

v9 CHANGES (this pass):
  - STRICT NPU-ONLY inference. The CPU-interpreter fallback path has been
    removed entirely. If the vx NPU delegate fails to load, the process
    prints an error and exits — it will never silently continue running
    inference on the CPU.
  - SystemResourceMonitor added (ported from the reference intrusion.py
    pipeline). Samples CPU%, NPU%, GPU% (via i.MX8MP galcore/gc sysfs
    counters) and process memory once a second on a background thread.
    Live stats are printed every 30 frames and shown in the cairo overlay
    header; a full averaged + peak summary prints on exit. NPU% in the
    final summary is additionally cross-checked against the actual
    accumulated interpreter.invoke() time for accuracy.

ALERT LOGIC (unchanged from v7 — dead simple):
    count > limit  →  ALERT fires (once per overcapacity episode)
    count <= limit →  alert resolves, system re-arms immediately

Board usage:
    python3 occupancy_counting_v8.py -m yolov8n_int8_320.tflite -r
    python3 occupancy_counting_v8.py -m yolov8n_int8_320.tflite -v /dev/video3 -r
    python3 occupancy_counting_v8.py -m yolov8n_int8_320.tflite -v /dev/video3 -o out.mp4
    python3 occupancy_counting_v8.py -m yolov8n_int8_320.tflite --zone "0.2,0.2,0.8,0.2,0.8,0.8,0.2,0.8"
    python3 occupancy_counting_v8.py -m yolov8n_int8_320.tflite --max-limit 10

PC viewer:
    ffplay -rtsp_transport tcp rtsp://<board-ip>:8614/occupancy
"""

import os
import csv
import time
import threading
import numpy as np
import cairo
import cv2
import psutil
from collections import deque
from datetime import datetime

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import Gst, GLib, GstRtspServer

# ── Strict NPU-only import ───────────────────────────────────────────────────
# No CPU-interpreter fallback anywhere in this file. tflite_runtime + the vx
# delegate are hard requirements; if either is missing, fail fast at import
# time / at delegate-load time rather than silently degrading to CPU.
from tflite_runtime.interpreter import Interpreter, load_delegate

# ============================================================================
# CONFIGURATION
# ============================================================================
CAMERA        = "/dev/video3"
WIDTH, HEIGHT = 1920, 1080

CONF_THRESHOLD     = 0.30
CONF_THRESHOLD_LOW = 0.08

NMS_THRESHOLD = 0.30

MIN_BOX_WIDTH  = 18
MIN_BOX_HEIGHT = 35
MAX_BOX_AREA_FRAC = 0.18

PERSON_MIN_ASPECT   = 0.18
PERSON_MAX_ASPECT   = 0.90
PERSON_MIN_AREA     = 600
PERSON_MIN_BOTTOM_F = 0.20

DEFAULT_ZONE_NORM = [
    (0.00, 0.00),
    (0.62, 0.00),
    (0.65, 0.30),
    (0.58, 0.65),
    (0.52, 1.00),
    (0.00, 1.00),
]

ZONE_OVERLAP_FRAC = 0.30
PERSON_CLASS_IDS  = [0]

OCCUPANCY_MAX_LIMIT = 5
ALERT_DIR           = "occupancy_alerts"

RTSP_PORT  = "8614"
RTSP_MOUNT = "/occupancy"

# ── ByteTrack tuning v8 ────────────────────────────────────────────────────
# KEY FIXES vs v7:
#   GHOST_MAX_AGE: 2 → 8   (tracks survive brief occlusions / missed detections)
#   BT_MIN_HITS:   6 → 3   (boxes appear faster, no "late pop-in")
#   MAX_CENTRE_DIST: 40→80 (re-ID works when person moves between frames)
#   BOX_EMA_ALPHA: 0.18→0.35 (box follows moving person without lag)
#   BT_STABLE_HITS: 15→25  (stability freeze deferred, less display lag)
#   BT_MAX_AGE:    25→40   (confirmed tracks survive longer gaps)
#   OCC_WINDOW:    11→7    (faster response, still smooths isolated spikes)

BT_MAX_AGE       = 40   # ↑ was 25 — tracks survive longer occlusions
BT_MIN_HITS      = 3    # ↓ was 6  — boxes appear faster
BT_IOU_THRESH_HI = 0.20
BT_IOU_THRESH_LO = 0.08
BT_STABLE_HITS   = 25   # ↑ was 15 — stability freeze kicks in later

MAX_CENTRE_DIST  = 80   # ↑ was 40 — handles faster-moving people

BOX_EMA_ALPHA        = 0.35   # ↑ was 0.18 — boxes track moving people
BOX_EMA_ALPHA_STABLE = 0.15   # ↑ was 0.08 — still smooth when stable

GHOST_MAX_AGE = 8   # ↑↑ was 2 — CRITICAL FIX: tracks survive missed detections

# Median window — shorter for faster response
OCC_WINDOW = 7   # ↓ was 11

# Deduplication
SAME_PERSON_IOU = 0.40
CONTAIN_THRESH  = 0.65

# Re-ID gating: max cost to accept a match (prevents bad cross-person matches)
MATCH_MAX_COST = 0.85


# ============================================================================
# HUNGARIAN ASSIGNMENT
# ============================================================================
try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
    def _linear_assignment(cost_matrix):
        if cost_matrix.size == 0:
            return []
        r, c = _scipy_lsa(cost_matrix)
        return list(zip(r.tolist(), c.tolist()))
    print("[INFO] Using scipy Hungarian assignment")
except ImportError:
    def _linear_assignment(cost_matrix):
        if cost_matrix.size == 0:
            return []
        n_rows, n_cols = cost_matrix.shape
        n = max(n_rows, n_cols)
        C = np.full((n, n), cost_matrix.max() + 1.0)
        C[:n_rows, :n_cols] = cost_matrix
        u = np.zeros(n + 1); v = np.zeros(n + 1)
        p = np.zeros(n + 1, dtype=int); way = np.zeros(n + 1, dtype=int)
        for i in range(1, n + 1):
            p[0] = i; j0 = 0
            minval = np.full(n + 1, np.inf); used = np.zeros(n + 1, dtype=bool)
            while True:
                used[j0] = True; i0 = p[j0]; delta = np.inf; j1 = -1
                for j in range(1, n + 1):
                    if not used[j]:
                        cur = C[i0-1, j-1] - u[i0] - v[j]
                        if cur < minval[j]:
                            minval[j] = cur; way[j] = j0
                        if minval[j] < delta:
                            delta = minval[j]; j1 = j
                for j in range(n + 1):
                    if used[j]:  u[p[j]] += delta; v[j] -= delta
                    else:        minval[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while j0:
                p[j0] = p[way[j0]]; j0 = way[j0]
        matches = []
        for j in range(1, n + 1):
            if p[j] != 0 and p[j]-1 < n_rows and j-1 < n_cols:
                matches.append((p[j]-1, j-1))
        return matches
    print("[INFO] Using pure-numpy Hungarian assignment")


# ============================================================================
# KALMAN FILTER
# ============================================================================
class KalmanBoxTracker:
    _count = 0

    def __init__(self, bbox):
        # State: [cx, cy, area, aspect, vx, vy, va]
        self.F = np.array([
            [1,0,0,0,1,0,0],[0,1,0,0,0,1,0],[0,0,1,0,0,0,1],[0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],[0,0,0,0,0,1,0],[0,0,0,0,0,0,1]], dtype=np.float32)
        self.H = np.array([
            [1,0,0,0,0,0,0],[0,1,0,0,0,0,0],[0,0,1,0,0,0,0],[0,0,0,1,0,0,0]],
            dtype=np.float32)
        self.R = np.diag([1.0, 1.0, 15., 15.]).astype(np.float32)
        self.Q = np.diag([1., 1., 1., 1., 0.01, 0.01, 0.0001]).astype(np.float32)
        self.P = np.diag([10., 10., 10., 10., 1e4, 1e4, 1e4]).astype(np.float32)
        self.x = np.zeros((7, 1), dtype=np.float32)
        self.x[:4] = self._bbox_to_z(bbox)

        self.time_since_update = 0
        self.hit_streak        = 0
        self.hits              = 0
        self.consecutive_hits  = 0
        self.age               = 0
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1
        self.ema_box = np.array(bbox, dtype=np.float32)

    @staticmethod
    def _bbox_to_z(bbox):
        x1, y1, x2, y2 = bbox
        w = x2 - x1; h = y2 - y1
        cx = x1 + w/2.; cy = y1 + h/2.
        return np.array([[cx],[cy],[float(w*h)],[w/float(h) if h>0 else 1.]],
                        dtype=np.float32)

    @staticmethod
    def _z_to_bbox(x):
        cx,cy = float(x[0]),float(x[1])
        area  = max(float(x[2]),1.)
        ratio = max(float(x[3]),0.1)
        w = np.sqrt(area*ratio); h = area/w
        return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

    def predict(self):
        if self.time_since_update > 0:
            self.hit_streak = 0
            self.consecutive_hits = 0
        self.time_since_update += 1
        self.age += 1
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        pred_box = self._z_to_bbox(self.x)
        # Only drift EMA box toward prediction when ACTUALLY missing
        # (not just a normal inter-frame gap)
        if self.time_since_update > 1:
            drift_alpha = min(0.3 + 0.08*(self.time_since_update-2), 0.7)
            self.ema_box = (drift_alpha * pred_box.astype(np.float32)
                           + (1.-drift_alpha) * self.ema_box)
        return pred_box

    def update(self, bbox, is_high_conf=True):
        stable = self.consecutive_hits >= BT_STABLE_HITS
        if not (stable and not is_high_conf):
            self.time_since_update = 0
            self.hits += 1; self.hit_streak += 1; self.consecutive_hits += 1
            z = self._bbox_to_z(bbox)
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(7, dtype=np.float32) - K @ self.H) @ self.P
        else:
            self.time_since_update = 0
            self.hits += 1; self.hit_streak += 1; self.consecutive_hits += 1

        if is_high_conf:
            alpha = BOX_EMA_ALPHA_STABLE if stable else BOX_EMA_ALPHA
            self.ema_box = alpha*np.array(bbox,dtype=np.float32) + (1.-alpha)*self.ema_box

    def get_state(self):
        return self._z_to_bbox(self.x)

    def get_display_box(self):
        """
        v8 FIX: Use GHOST_MAX_AGE=8 so box stays visible through brief
        occlusions / missed detections instead of vanishing after 2 frames.
        When ghosting, show Kalman-predicted position (not stale EMA).
        """
        if self.time_since_update > GHOST_MAX_AGE:
            return None
        if self.time_since_update > 1:
            # Show Kalman prediction while detection is missing
            return self._z_to_bbox(self.x).astype(np.float32)
        return self.ema_box.copy()


# ============================================================================
# IoU + CENTRE-DIST HELPERS
# ============================================================================
def _iou_batch(bb_test, bb_gt):
    bb_gt   = bb_gt[np.newaxis,:,:]
    bb_test = bb_test[:,np.newaxis,:]
    xx1 = np.maximum(bb_test[...,0], bb_gt[...,0])
    yy1 = np.maximum(bb_test[...,1], bb_gt[...,1])
    xx2 = np.minimum(bb_test[...,2], bb_gt[...,2])
    yy2 = np.minimum(bb_test[...,3], bb_gt[...,3])
    w = np.maximum(0., xx2-xx1); h = np.maximum(0., yy2-yy1)
    inter = w*h
    a_t = (bb_test[...,2]-bb_test[...,0])*(bb_test[...,3]-bb_test[...,1])
    a_g = (bb_gt[...,2]  -bb_gt[...,0])  *(bb_gt[...,3]  -bb_gt[...,1])
    return inter/(a_t+a_g-inter+1e-6)

def _centre_dist_cost(bb_test, bb_gt, max_dist=MAX_CENTRE_DIST):
    cx_t = (bb_test[:,0]+bb_test[:,2])/2.
    cy_t = (bb_test[:,1]+bb_test[:,3])/2.
    cx_g = (bb_gt[:,0]  +bb_gt[:,2])  /2.
    cy_g = (bb_gt[:,1]  +bb_gt[:,3])  /2.
    dx = cx_t[:,None]-cx_g[None,:]; dy = cy_t[:,None]-cy_g[None,:]
    return np.clip(np.sqrt(dx**2+dy**2)/max_dist, 0., 1.)


def _build_cost_matrix(dets, preds):
    """
    v8 REWRITE: cleaner two-metric cost matrix.

    Strategy:
      - Primary: 1 - IoU  (best when boxes overlap)
      - Fallback: centre_dist  (when IoU=0, i.e. boxes don't overlap yet)
      - Combined: 0.6*(1-iou) + 0.4*centre_dist, clamped to [0,1]
      - If BOTH metrics are terrible (iou<0.01 AND dist>1.0), cost=2.0 (rejected)

    This avoids the v7 bug where cost=1+cd for non-overlapping pairs,
    which mixed IoU-scale and distance-scale costs inconsistently.
    """
    if len(dets) == 0 or len(preds) == 0:
        return np.empty((len(dets), len(preds)))

    iou_mat = _iou_batch(dets, preds)      # shape (D, T), higher=better
    cd_mat  = _centre_dist_cost(dets, preds)  # shape (D, T), lower=better, 0..1+

    # Weighted blend: lower is better
    cost = 0.6*(1.0 - iou_mat) + 0.4*cd_mat

    # Gate: if there is truly no spatial relationship at all, mark as impossible
    impossible = (iou_mat < 0.01) & (cd_mat >= 1.0)
    cost[impossible] = 2.0

    return cost


# ============================================================================
# ZONE MASK
# ============================================================================
def _build_zone_mask(zone_norm, ml_w, ml_h):
    pts = np.array([(int(x*ml_w),int(y*ml_h)) for x,y in zone_norm], dtype=np.int32)
    mask = np.zeros((ml_h,ml_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

def _box_zone_overlap_frac(box, zone_mask):
    x1,y1,x2,y2 = box
    mh,mw = zone_mask.shape
    cx1=max(0,int(x1)); cy1=max(0,int(y1))
    cx2=min(mw,int(x2)); cy2=min(mh,int(y2))
    if cx2<=cx1 or cy2<=cy1: return 0.0
    roi = zone_mask[cy1:cy2,cx1:cx2]
    return int(roi.sum()) / max((x2-x1)*(y2-y1), 1)


# ============================================================================
# DEDUPLICATION
# ============================================================================
def _deduplicate_zone_tracks(zone_tracks):
    if len(zone_tracks) <= 1:
        return zone_tracks
    boxes = np.array([t[1] for t in zone_tracks], dtype=np.float32)
    areas = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
    n = len(zone_tracks); suppressed = [False]*n
    for i in range(n):
        if suppressed[i]: continue
        for j in range(i+1, n):
            if suppressed[j]: continue
            ix1=max(boxes[i,0],boxes[j,0]); iy1=max(boxes[i,1],boxes[j,1])
            ix2=min(boxes[i,2],boxes[j,2]); iy2=min(boxes[i,3],boxes[j,3])
            if ix2<=ix1 or iy2<=iy1: continue
            inter = (ix2-ix1)*(iy2-iy1)
            iou         = inter/(areas[i]+areas[j]-inter+1e-6)
            containment = inter/(min(areas[i],areas[j])+1e-6)
            if iou > SAME_PERSON_IOU or containment > CONTAIN_THRESH:
                if areas[i] >= areas[j]: suppressed[j] = True
                else: suppressed[i] = True; break
    return [t for t,s in zip(zone_tracks,suppressed) if not s]


# ============================================================================
# BYTETRACK  v8
# ============================================================================
class ByteTracker:
    def __init__(self):
        self.trackers    = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def update(self, detections_with_scores):
        self.frame_count += 1

        # --- Kalman predict all existing tracks ---
        predicted_boxes = []
        alive = []
        for t in self.trackers:
            pred = t.predict()
            if not np.any(np.isnan(pred)):
                predicted_boxes.append(pred)
                alive.append(t)
        self.trackers = alive

        # --- Split detections into high / low confidence ---
        dets_hi = [d for d in detections_with_scores if d[4] >= CONF_THRESHOLD]
        dets_lo = [d for d in detections_with_scores
                   if CONF_THRESHOLD_LOW <= d[4] < CONF_THRESHOLD]

        dets_hi_arr = np.array([d[:4] for d in dets_hi]) if dets_hi else np.empty((0,4))
        dets_lo_arr = np.array([d[:4] for d in dets_lo]) if dets_lo else np.empty((0,4))
        pred_arr    = np.array(predicted_boxes) if predicted_boxes else np.empty((0,4))

        unmatched_trackers = list(range(len(self.trackers)))
        unmatched_dets_hi  = list(range(len(dets_hi)))

        # === Stage 1: high-conf detections → all existing tracks ===
        if len(dets_hi_arr) > 0 and len(pred_arr) > 0:
            cost_mat = _build_cost_matrix(dets_hi_arr, pred_arr)
            matched  = _linear_assignment(cost_mat)

            matched_t, matched_d = set(), set()
            for d_idx, t_idx in matched:
                if cost_mat[d_idx, t_idx] < MATCH_MAX_COST:
                    self.trackers[t_idx].update(dets_hi_arr[d_idx], is_high_conf=True)
                    matched_t.add(t_idx)
                    matched_d.add(d_idx)

            unmatched_trackers = [i for i in range(len(self.trackers)) if i not in matched_t]
            unmatched_dets_hi  = [i for i in range(len(dets_hi_arr))  if i not in matched_d]

        # === Stage 2: low-conf detections → remaining unmatched tracks ===
        if len(dets_lo_arr) > 0 and len(unmatched_trackers) > 0:
            rem_pred  = pred_arr[unmatched_trackers]
            cost_mat2 = _build_cost_matrix(dets_lo_arr, rem_pred)
            matched2  = _linear_assignment(cost_mat2)

            matched_t2 = set()
            for d_idx, r_idx in matched2:
                t_idx = unmatched_trackers[r_idx]
                if cost_mat2[d_idx, r_idx] < MATCH_MAX_COST:
                    self.trackers[t_idx].update(dets_lo_arr[d_idx], is_high_conf=False)
                    matched_t2.add(r_idx)

            unmatched_trackers = [unmatched_trackers[i]
                                  for i in range(len(unmatched_trackers))
                                  if i not in matched_t2]

        # --- Update time_since_update for unmatched tracks ---
        for t_idx in unmatched_trackers:
            self.trackers[t_idx].time_since_update += 1
            self.trackers[t_idx].consecutive_hits   = 0

        # --- Remove dead tracks ---
        self.trackers = [t for t in self.trackers if t.time_since_update <= BT_MAX_AGE]

        # --- Spawn new tracks from unmatched high-conf detections ---
        for d_idx in unmatched_dets_hi:
            self.trackers.append(KalmanBoxTracker(dets_hi_arr[d_idx]))

        # --- Return confirmed, visible tracks ---
        result = []
        for t in self.trackers:
            if t.hits >= BT_MIN_HITS:
                box = t.get_display_box()
                if box is not None:
                    result.append((t.id, box.astype(int).tolist()))
        return result


# ============================================================================
# CPU PREPROCESSOR
# ============================================================================
class CPUPreprocessor:
    def __init__(self, target_width, target_height, input_dtype):
        self.tw = target_width; self.th = target_height
        self.input_dtype = input_dtype
        self.buf = np.zeros((1, target_height, target_width, 3), dtype=input_dtype)

    def process(self, frame):
        orig_h, orig_w = frame.shape[:2]
        scale = min(self.tw/orig_w, self.th/orig_h)
        new_w = int(orig_w*scale); new_h = int(orig_h*scale)
        pad_x = (self.tw-new_w)//2; pad_y = (self.th-new_h)//2
        if new_w != orig_w or new_h != orig_h:
            frame = cv2.resize(frame, (new_w,new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.th,self.tw,3), 114, dtype=np.uint8)
        padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = frame
        if   self.input_dtype == np.uint8:  np.copyto(self.buf[0], padded)
        elif self.input_dtype == np.int8:   np.subtract(padded,128,out=self.buf[0],casting='unsafe')
        else:                                self.buf[0] = padded.astype(np.float32)/255.
        return self.buf, scale, pad_x, pad_y


# ============================================================================
# POSTPROCESSOR
# ============================================================================
class OptimizedPostprocessor:
    def __init__(self, conf_threshold=0.08, nms_threshold=NMS_THRESHOLD, topk=800):
        self.conf_threshold = conf_threshold
        self.nms_threshold  = nms_threshold
        self.topk           = topk

    def _nms_numpy(self, boxes, scores, iou_threshold):
        if boxes.shape[0] == 0: return np.array([], dtype=int)
        x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
        areas=(x2-x1+1)*(y2-y1+1); order=scores.argsort()[::-1]; keep=[]
        while order.size > 0:
            i=order[0]; keep.append(i)
            if order.size==1: break
            xx1=np.maximum(x1[i],x1[order[1:]]); yy1=np.maximum(y1[i],y1[order[1:]])
            xx2=np.minimum(x2[i],x2[order[1:]]); yy2=np.minimum(y2[i],y2[order[1:]])
            w=np.maximum(0.,xx2-xx1+1); h=np.maximum(0.,yy2-yy1+1)
            inter=w*h; iou=inter/(areas[i]+areas[order[1:]]-inter)
            order=order[np.where(iou<=iou_threshold)[0]+1]
        return np.array(keep, dtype=int)

    def process(self, output_data, frame_shape, input_shape, scale_params, scale, pad_x, pad_y):
        out = output_data
        if scale_params['scale'] is not None:
            out = (out.astype(np.float32)-scale_params['zero_point'])*scale_params['scale']
        out = np.squeeze(out)
        if len(out.shape)==2 and out.shape[1]>out.shape[0]: out = out.T
        if out.ndim==1: out = np.expand_dims(out,0)
        if out.shape[0]==0 or out.shape[1]<5: return [],[],[]

        frame_h,frame_w = frame_shape
        in_h,in_w = input_shape
        class_scores = out[:,4:]
        max_scores   = class_scores.max(axis=1)
        class_ids    = class_scores.argmax(axis=1)
        conf_mask    = max_scores > self.conf_threshold
        if not np.any(conf_mask): return [],[],[]
        valid = np.where(conf_mask)[0]
        valid = valid[class_ids[valid] == 0]   # person class only
        if len(valid)==0: return [],[],[]

        sel_scores = max_scores[valid]; sel_cls = class_ids[valid]; sel_preds = out[valid,:4]
        if sel_scores.shape[0] > self.topk:
            idx = np.argpartition(-sel_scores,self.topk)[:self.topk]
            sel_scores=sel_scores[idx]; sel_cls=sel_cls[idx]; sel_preds=sel_preds[idx]

        cx=(sel_preds[:,0]*in_w-pad_x)/scale; cy=(sel_preds[:,1]*in_h-pad_y)/scale
        bw=(sel_preds[:,2]*in_w)/scale;        bh=(sel_preds[:,3]*in_h)/scale
        x1=np.clip(cx-bw/2.,0,frame_w-1); y1=np.clip(cy-bh/2.,0,frame_h-1)
        x2=np.clip(cx+bw/2.,0,frame_w-1); y2=np.clip(cy+bh/2.,0,frame_h-1)

        box_areas = (x2-x1)*(y2-y1)
        with np.errstate(divide='ignore',invalid='ignore'):
            aspect = np.where((y2-y1)>0,(x2-x1)/(y2-y1),0.)
        mask = (
            ((x2-x1) >= MIN_BOX_WIDTH) &
            ((y2-y1) >= MIN_BOX_HEIGHT) &
            (box_areas < MAX_BOX_AREA_FRAC*frame_w*frame_h) &
            (aspect >= PERSON_MIN_ASPECT) &
            (aspect <= PERSON_MAX_ASPECT) &
            (box_areas >= PERSON_MIN_AREA) &
            ((y2/frame_h) >= PERSON_MIN_BOTTOM_F)
        )
        if not np.any(mask): return [],[],[]
        x1,y1,x2,y2 = x1[mask],y1[mask],x2[mask],y2[mask]
        sel_scores=sel_scores[mask]; sel_cls=sel_cls[mask]
        boxes = np.stack([x1,y1,x2,y2],axis=1).astype(np.float32)
        keep  = self._nms_numpy(boxes, sel_scores.astype(np.float32), self.nms_threshold)
        if keep.size==0: return [],[],[]
        return boxes[keep].astype(np.int32).tolist(), sel_scores[keep].tolist(), sel_cls[keep].tolist()


# ============================================================================
# SYSTEM RESOURCE MONITOR  (CPU / NPU / GPU / memory, sampled every 1s)
# ============================================================================
class SystemResourceMonitor:
    """
    Background sampler for CPU%, NPU%, GPU% and process memory. Ported from
    the reference intrusion.py monitoring pipeline. NPU/GPU numbers come
    from the i.MX8MP galcore/gc sysfs 'idle' or 'load' counters when
    available on the board; otherwise they report 0%.

    get_results() returns averaged + peak stats (call after stop()).
    get_latest()  returns the most recent single sample, for live logging
    while the pipeline is still running.
    """
    def __init__(self):
        self._running = False
        self._thread  = None
        self._samples = []
        self._lock    = threading.Lock()
        self._process  = psutil.Process(os.getpid())
        self.total_cores    = psutil.cpu_count(logical=True)
        self.physical_cores = psutil.cpu_count(logical=False)
        self.avg_cpu = self.avg_npu = self.avg_gpu = 0.0
        self.avg_active_cores = 0
        self.avg_memory_mb = self.peak_memory_mb = 0.0

        self._npu_idle_path = self._npu_load_path = None
        self.npu_available = self.gpu_available = False
        self._prev_npu_on = self._prev_npu_total = None
        self._gpu_idle_path = None

        for p in ['/sys/kernel/debug/gc/idle', '/sys/kernel/debug/galcore/idle']:
            if os.path.exists(p):
                self._npu_idle_path = p
                self.npu_available  = True
                print(f"[INFO] NPU Monitor: idle at {p}")
                break
        for p in ['/sys/kernel/debug/gc/load', '/sys/kernel/debug/galcore/load']:
            if os.path.exists(p):
                self._npu_load_path = p
                if not self.npu_available:
                    self.npu_available = True
                    print(f"[INFO] NPU Monitor: load at {p}")
                break
        if not self.npu_available:
            print("[WARN] NPU Monitor: no sysfs stats found. NPU sysfs%=0 "
                  "(invoke-time based NPU% is still tracked separately).")
        for p in ['/sys/kernel/debug/gc/gpu_idle', '/sys/kernel/debug/dri/0/gpu_usage']:
            if os.path.exists(p):
                self._gpu_idle_path = p
                self.gpu_available  = True
                break
        if not self.gpu_available and self._npu_load_path:
            self.gpu_available = True

    def _parse_idle_ns(self, content):
        vals = {}
        for line in content.strip().split('\n'):
            sep = ':' if ':' in line else ('=' if '=' in line else None)
            if sep:
                k, v = line.split(sep, 1)
                try:
                    vals[k.strip().lower()] = int(
                        v.strip().replace('ns', '').replace(',', '').strip())
                except ValueError:
                    pass
        return vals.get('on', 0), sum(vals.values())

    def _read_npu(self):
        if self._npu_idle_path:
            try:
                with open(self._npu_idle_path) as f:
                    c = f.read()
                on, tot = self._parse_idle_ns(c)
                if self._prev_npu_on is not None:
                    d_on  = on - self._prev_npu_on
                    d_tot = tot - self._prev_npu_total
                    self._prev_npu_on, self._prev_npu_total = on, tot
                    return (d_on / d_tot * 100) if d_tot > 0 else 0.0
                self._prev_npu_on, self._prev_npu_total = on, tot
                return 0.0
            except Exception:
                pass
        if self._npu_load_path:
            try:
                with open(self._npu_load_path) as f:
                    c = f.read()
                loads = [float(l.split(':')[-1].strip().replace('%', '').strip())
                         for l in c.split('\n') if 'load' in l.lower() and '%' in l]
                return max(loads) if loads else 0.0
            except Exception:
                pass
        return 0.0

    def _read_gpu(self):
        if self._gpu_idle_path and os.path.exists(self._gpu_idle_path):
            try:
                with open(self._gpu_idle_path) as f:
                    c = f.read()
                on, tot = self._parse_idle_ns(c)
                if tot > 0:
                    return (on / tot) * 100
            except Exception:
                pass
        if self._npu_load_path:
            try:
                with open(self._npu_load_path) as f:
                    c = f.read()
                g = [float(l.split(':')[-1].strip().replace('%', '').strip())
                     for l in c.split('\n')
                     if any(k in l.lower() for k in
                            ['gc7000', 'gc520', 'gpu', '3d', '2d', 'g2d']) and '%' in l]
                if g:
                    return max(g)
            except Exception:
                pass
        return 0.0

    def _sample_loop(self):
        while self._running:
            try:
                pc  = psutil.cpu_percent(interval=None, percpu=True)
                cpu = sum(pc) / len(pc) if pc else 0.0
                mem = self._process.memory_info().rss / (1024 * 1024)
                with self._lock:
                    self._samples.append({
                        'cpu': cpu, 'npu': self._read_npu(), 'gpu': self._read_gpu(),
                        'active_cores': sum(1 for c in pc if c > 5.0), 'memory_mb': mem
                    })
            except Exception:
                pass
            time.sleep(1.0)

    def _compute_averages(self):
        with self._lock:
            if not self._samples:
                return
            n = len(self._samples)
            self.avg_cpu = sum(s['cpu'] for s in self._samples) / n
            self.avg_npu = sum(s['npu'] for s in self._samples) / n
            self.avg_gpu = sum(s['gpu'] for s in self._samples) / n
            self.avg_active_cores = round(
                sum(s['active_cores'] for s in self._samples) / n)
            self.avg_memory_mb = sum(s['memory_mb'] for s in self._samples) / n
            self.peak_memory_mb = max(s['memory_mb'] for s in self._samples)

    def start(self):
        psutil.cpu_percent(percpu=True)
        self._process.cpu_percent()
        self._samples = []
        self._prev_npu_on = self._prev_npu_total = None
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        print("[INFO] SystemResourceMonitor started.")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self._compute_averages()

    def get_results(self):
        return {
            'cpu_percent':    round(self.avg_cpu, 1),
            'npu_percent':    round(self.avg_npu, 1),
            'gpu_percent':    round(self.avg_gpu, 1),
            'active_cores':   self.avg_active_cores,
            'total_cores':    self.total_cores,
            'memory_used_mb': round(self.avg_memory_mb, 1),
            'peak_memory_mb': round(self.peak_memory_mb, 1),
        }

    def get_latest(self):
        """Most recent single sample — used for live per-frame logging."""
        with self._lock:
            if not self._samples:
                return {'cpu_percent': 0.0, 'npu_percent': 0.0,
                         'gpu_percent': 0.0, 'memory_used_mb': 0.0}
            s = self._samples[-1]
            return {
                'cpu_percent':    round(s['cpu'], 1),
                'npu_percent':    round(s['npu'], 1),
                'gpu_percent':    round(s['gpu'], 1),
                'memory_used_mb': round(s['memory_mb'], 1),
            }


# ============================================================================
# SNAPSHOT RENDERER
# ============================================================================
def _render_snapshot(frame_rgb, zone_norm, zone_tracks, count, max_limit, alert_count,
                     snap_w=1280, snap_h=720):
    ml_h,ml_w = frame_rgb.shape[:2]
    sx=snap_w/ml_w; sy=snap_h/ml_h
    snap = cv2.resize(cv2.cvtColor(frame_rgb,cv2.COLOR_RGB2BGR),(snap_w,snap_h),
                      interpolation=cv2.INTER_CUBIC)
    poly_pts = np.array([(int(x*snap_w),int(y*snap_h)) for x,y in zone_norm],dtype=np.int32)
    overlay = snap.copy()
    cv2.fillPoly(overlay,[poly_pts],(0,0,180))
    cv2.addWeighted(overlay,0.25,snap,0.75,0,snap)
    cv2.polylines(snap,[poly_pts],True,(0,0,255),3,cv2.LINE_AA)
    lx=int(zone_norm[0][0]*snap_w)+6; ly=int(zone_norm[0][1]*snap_h)+28
    cv2.putText(snap,"MONITORED ZONE",(lx,ly),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2,cv2.LINE_AA)
    for tid,bbox in zone_tracks:
        x1,y1,x2,y2=bbox
        bx1=int(x1*sx); by1=int(y1*sy); bx2=int(x2*sx); by2=int(y2*sy)
        cv2.rectangle(snap,(bx1,by1),(bx2,by2),(50,50,255),2,cv2.LINE_AA)
        label=f"ID{tid}"; (lw,lh),bl=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
        cv2.rectangle(snap,(bx1,by1-lh-bl-4),(bx1+lw+6,by1),(0,0,0),-1)
        cv2.putText(snap,label,(bx1+3,by1-bl-2),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
    cv2.rectangle(snap,(0,0),(snap_w,54),(0,0,180),-1)
    ts_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(snap,
        f"OCCUPANCY ALERT #{alert_count}  |  {count} persons (limit {max_limit})  |  {ts_str}",
        (10,36),cv2.FONT_HERSHEY_SIMPLEX,0.80,(255,255,255),2,cv2.LINE_AA)
    return snap


# ============================================================================
# ALERT MANAGER  — pure count-driven, no timers
# ============================================================================
class OccupancyAlertManager:
    _NORMAL       = "NORMAL"
    _OVERCAPACITY = "OVERCAPACITY"

    def __init__(self, alert_dir, max_limit):
        self.alert_dir   = alert_dir
        self.max_limit   = max_limit
        self.alert_count = 0
        self._state      = self._NORMAL
        os.makedirs(alert_dir, exist_ok=True)

        self.csv_path = os.path.join(alert_dir, "occupancy_alerts.csv")
        csv_exists    = os.path.isfile(self.csv_path)
        self._csv_fh  = open(self.csv_path, "a", newline="")
        self._csv_wr  = csv.writer(self._csv_fh)
        if not csv_exists:
            self._csv_wr.writerow(["alert_number","timestamp","image_path","person_count"])
            self._csv_fh.flush()
        print(f"[INFO] CSV alert log: {self.csv_path}")
        print(f"[INFO] Alert rule: count > {max_limit} → ALERT, count <= {max_limit} → NORMAL")

    @property
    def active(self):
        return self._state == self._OVERCAPACITY

    def update(self, frame, count, zone_norm=None, zone_tracks=None):
        log_line = None
        if self._state == self._NORMAL:
            if count > self.max_limit:
                self._state       = self._OVERCAPACITY
                self.alert_count += 1
                img_path = self._save_snapshot(
                    frame, count, zone_norm or [], zone_tracks or [])
                ts_human = datetime.now().strftime("%H:%M:%S")
                log_line = (f"{ts_human} — ALERT #{self.alert_count}: "
                            f"{count} persons (limit {self.max_limit})")
                print(f"[ALERT] #{self.alert_count} — {count} persons exceed limit {self.max_limit}")
                ts_csv = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._csv_wr.writerow([self.alert_count, ts_csv, img_path, count])
                self._csv_fh.flush()
        elif self._state == self._OVERCAPACITY:
            if count <= self.max_limit:
                self._state = self._NORMAL
                print(f"[RESOLVED] Alert #{self.alert_count} resolved — "
                      f"count back to {count} (limit {self.max_limit}). Re-armed.")
        return log_line

    def _save_snapshot(self, frame, count, zone_norm, zone_tracks):
        try:
            ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"occupancy_alert_{self.alert_count}_{ts}.jpg"
            path  = os.path.join(self.alert_dir, fname)
            snap  = _render_snapshot(frame, zone_norm, zone_tracks,
                                     count, self.max_limit, self.alert_count)
            snap_copy = snap.copy()
            threading.Thread(
                target=lambda: cv2.imwrite(path,snap_copy,[cv2.IMWRITE_JPEG_QUALITY,90]),
                daemon=True).start()
            print(f"[SAVED] {fname}")
            return path
        except Exception as e:
            print(f"[ERROR] Alert snapshot failed: {e}"); return ""

    def close(self):
        try: self._csv_fh.flush(); self._csv_fh.close()
        except Exception: pass


# ============================================================================
# MAIN DETECTOR
# ============================================================================
class OccupancyDetector:
    def __init__(self, model_path, video_src, zone_norm=None,
                 max_limit=OCCUPANCY_MAX_LIMIT, output_file=None, rtsp_mode=False):
        self.video_src   = video_src
        self.output_file = output_file
        self.rtsp_mode   = rtsp_mode
        self.is_camera   = video_src.startswith("/dev/video")
        self.max_limit   = max_limit
        self.zone_norm   = zone_norm or DEFAULT_ZONE_NORM

        self.lock          = threading.Lock()
        self.frame_count   = 0
        self.fps           = 0.0
        self.last_fps_time = time.time()

        self.ml_input_w, self.ml_input_h = 640, 360
        self.zone_mask = _build_zone_mask(self.zone_norm, self.ml_input_w, self.ml_input_h)

        self.zone_tracks = []
        self.current_occ = 0
        self.max_occ     = 0
        self.alert_log   = []

        self._occ_window = deque(maxlen=OCC_WINDOW)

        self._media_configured = False
        self._summary_printed  = False
        self.alert_manager = OccupancyAlertManager(ALERT_DIR, max_limit)

        # NPU-only invoke-time accounting (used for an accurate NPU% figure,
        # independent of whatever sysfs counters are or aren't present).
        self.start_time          = time.time()
        self.total_npu_invoke_ms = 0.0
        self.invoke_count        = 0

        self._load_model(model_path)

        # System resource monitor (CPU / NPU / GPU / memory)
        self.monitor = SystemResourceMonitor()
        self.monitor.start()

        self.tracker = ByteTracker()
        print(f"[INFO] Tracker: ByteTrack v8 "
              f"(min_hits={BT_MIN_HITS}, max_age={BT_MAX_AGE}, "
              f"ghost={GHOST_MAX_AGE}, centre_dist={MAX_CENTRE_DIST}px)")
        print(f"[INFO] Count median window: {OCC_WINDOW} frames")

        if self.rtsp_mode:
            self._build_rtsp_pipeline()
        else:
            self._build_display_pipeline()

    def _load_model(self, model_path):
        print(f"[INFO] Loading: {model_path}")
        os.makedirs("/tmp/npu_cache", exist_ok=True)
        os.environ["VIV_VX_CACHE_BINARY_GRAPH_DIR"]    = "/tmp/npu_cache"
        os.environ["VIV_VX_ENABLE_CACHE_GRAPH_BINARY"] = "1"

        # STRICT NPU-ONLY: no CPU interpreter fallback. If the vx delegate
        # cannot be loaded, this is a fatal configuration error — exit
        # instead of silently continuing on (much slower) CPU inference.
        try:
            delegate = load_delegate('libvx_delegate.so')
            self.interpreter = Interpreter(
                model_path, experimental_delegates=[delegate])
            print("[INFO] NPU delegate loaded — running NPU-only inference")
        except Exception as e:
            print(f"[ERROR] Failed to load NPU (vx) delegate: {e}")
            print("[ERROR] This build is NPU-only (no CPU fallback). Exiting.")
            raise SystemExit(1)

        self.interpreter.allocate_tensors()
        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        s = self.input_details[0]['shape']
        self.in_h, self.in_w = int(s[1]), int(s[2])
        in_dtype = self.input_details[0]['dtype']
        self.scale_params = {'scale': None, 'zero_point': 0}
        try:
            qp = self.output_details[0].get('quantization_parameters', {})
            if qp.get('scales'):      self.scale_params['scale']      = float(qp['scales'][0])
            if qp.get('zero_points'): self.scale_params['zero_point'] = int(qp['zero_points'][0])
        except Exception:
            pass
        self.preprocessor  = CPUPreprocessor(self.in_w, self.in_h, in_dtype)
        self.postprocessor = OptimizedPostprocessor(
            conf_threshold=CONF_THRESHOLD_LOW, nms_threshold=NMS_THRESHOLD, topk=800)
        dummy,_,_,_ = self.preprocessor.process(np.zeros((480,640,3),dtype=np.uint8))
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy)
        self.interpreter.invoke()
        print("[INFO] Model ready")

    def _source_str(self):
        if self.is_camera:
            return (f"v4l2src device={self.video_src} ! "
                    f"video/x-raw,width={WIDTH},height={HEIGHT},framerate=30/1")
        return (f"filesrc location={self.video_src} ! qtdemux ! h264parse ! "
                f"vpudec ! imxvideoconvert_g2d ! "
                f"video/x-raw,width={WIDTH},height={HEIGHT}")

    def _build_display_pipeline(self):
        src = self._source_str()
        if self.output_file:
            p = (f"{src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! tee name=t "
                 f"t. ! queue max-size-buffers=2 leaky=downstream ! cairooverlay name=overlay ! "
                 f"tee name=out "
                 f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! mp4mux ! filesink location={self.output_file} "
                 f"out. ! queue ! autovideosink sync=false "
                 f"t. ! queue max-size-buffers=10 ! imxvideoconvert_g2d ! "
                 f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                 f"videoconvert ! video/x-raw,format=RGB ! "
                 f"appsink name=ml_sink emit-signals=true drop=true max-buffers=2 sync=false")
        else:
            p = (f"{src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! tee name=t "
                 f"t. ! queue max-size-buffers=2 leaky=downstream ! cairooverlay name=overlay ! autovideosink sync=false "
                 f"t. ! queue max-size-buffers=10 ! imxvideoconvert_g2d ! "
                 f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                 f"videoconvert ! video/x-raw,format=RGB ! "
                 f"appsink name=ml_sink emit-signals=true drop=true max-buffers=2 sync=false")
        print("[INFO] Mode: DISPLAY" + (" + SAVE" if self.output_file else ""))
        self.pipeline = Gst.parse_launch(p)
        overlay = self.pipeline.get_by_name("overlay")
        if overlay:
            overlay.connect("draw", self._draw_overlay)
            overlay.connect("caps-changed", self._on_caps_changed)
        ml_sink = self.pipeline.get_by_name("ml_sink")
        if ml_sink:
            ml_sink.connect("new-sample", self._on_ml_sample)
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

    def _build_rtsp_pipeline(self):
        self.server  = GstRtspServer.RTSPServer()
        self.server.set_service(RTSP_PORT)
        factory = GstRtspServer.RTSPMediaFactory()
        factory.set_shared(True); factory.set_latency(200)
        src = self._source_str()
        if self.output_file:
            launch = (
                f"( {src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! cairooverlay name=overlay ! "
                f"videoconvert ! video/x-raw,format=I420 ! tee name=out "
                f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! mp4mux ! filesink location={self.output_file} "
                f"out. ! queue ! vpuenc_h264 bitrate=5000 ! h264parse ! rtph264pay name=pay0 pt=96 config-interval=1 "
                f"t. ! queue max-size-buffers=10 ! imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true max-buffers=2 sync=false )"
            )
        else:
            launch = (
                f"( {src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! cairooverlay name=overlay ! "
                f"videoconvert ! video/x-raw,format=I420 ! "
                f"vpuenc_h264 bitrate=5000 ! h264parse ! rtph264pay name=pay0 pt=96 config-interval=1 "
                f"t. ! queue max-size-buffers=10 ! imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true max-buffers=2 sync=false )"
            )
        factory.set_launch(launch)
        factory.connect("media-configure", self._on_media_configure)
        mounts = self.server.get_mount_points()
        mounts.add_factory(RTSP_MOUNT, factory)
        self.server.attach(None)
        print("[INFO] Mode: RTSP" + (" + SAVE" if self.output_file else ""))
        print(f"[RTSP] rtsp://0.0.0.0:{RTSP_PORT}{RTSP_MOUNT}")

    def _on_media_configure(self, factory, media):
        if self._media_configured: return
        self._media_configured = True
        element = media.get_element()
        if not element:
            print("[WARN] media.get_element() returned None"); return
        overlay = element.get_by_name("overlay")
        if overlay:
            overlay.connect("draw", self._draw_overlay)
            overlay.connect("caps-changed", self._on_caps_changed)
            print("[RTSP] cairooverlay signals connected")
        ml_sink = element.get_by_name("ml_sink")
        if ml_sink:
            ml_sink.connect("new-sample", self._on_ml_sample)
            print("[RTSP] ml_sink signal connected")
        print("[RTSP] Pipeline configured")

    def _on_caps_changed(self, overlay, caps):
        s = caps.get_structure(0)
        print(f"[INFO] Overlay: {s.get_value('width')}x{s.get_value('height')}")

    def _on_bus_message(self, bus, message):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("\n[INFO] EOS"); self._print_summary()
            self.pipeline.set_state(Gst.State.NULL); self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err,dbg = message.parse_error()
            print(f"[ERROR] {err}: {dbg}")
            self.pipeline.set_state(Gst.State.NULL); self.loop.quit()

    def _on_ml_sample(self, appsink):
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            now = time.time(); dt = now - self.last_fps_time
            self.fps = 10/dt if dt > 0 else 0
            self.last_fps_time = now

        sample = appsink.emit("pull-sample")
        if not sample: return Gst.FlowReturn.OK
        buf = sample.get_buffer(); caps = sample.get_caps()
        ret, mem = buf.map(Gst.MapFlags.READ)
        if not ret: return Gst.FlowReturn.OK
        s = caps.get_structure(0)
        h,w = s.get_value("height"), s.get_value("width")
        frame = np.ndarray((h,w,3), dtype=np.uint8, buffer=mem.data).copy()
        buf.unmap(mem)

        # ── Inference (NPU-only) ─────────────────────────────────────────
        inp,scale,pad_x,pad_y = self.preprocessor.process(frame)
        self.interpreter.set_tensor(self.input_details[0]['index'], inp)
        t0 = time.time()
        self.interpreter.invoke()
        inf_ms = (time.time() - t0) * 1000
        self.total_npu_invoke_ms += inf_ms
        self.invoke_count += 1
        out = self.interpreter.get_tensor(self.output_details[0]['index'])

        boxes,scores,_ = self.postprocessor.process(
            out, (self.ml_input_h,self.ml_input_w),
            (self.in_h,self.in_w), self.scale_params, scale, pad_x, pad_y)

        all_dets   = [[*box,score] for box,score in zip(boxes,scores)]
        all_tracks = self.tracker.update(all_dets)

        # Zone filtering + deduplication
        zone_tracks = [(tid,bbox) for tid,bbox in all_tracks
                       if _box_zone_overlap_frac(bbox,self.zone_mask) >= ZONE_OVERLAP_FRAC]
        zone_tracks = _deduplicate_zone_tracks(zone_tracks)

        # Stable count via median window
        self._occ_window.append(len(zone_tracks))
        count = int(np.median(list(self._occ_window)))

        if count > self.max_occ:
            self.max_occ = count

        # Alert — purely count driven
        log_line = self.alert_manager.update(
            frame, count, zone_norm=self.zone_norm, zone_tracks=zone_tracks)
        if log_line is not None:
            self.alert_log.append(log_line)
            if len(self.alert_log) > 5: self.alert_log.pop(0)

        with self.lock:
            self.zone_tracks = zone_tracks
            self.current_occ = count

        if self.frame_count % 30 == 1:
            total = len(self.tracker.trackers)
            confirmed = sum(1 for t in self.tracker.trackers if t.hits >= BT_MIN_HITS)
            ghosting  = sum(1 for t in self.tracker.trackers
                           if t.hits >= BT_MIN_HITS and t.time_since_update > 1)
            res = self.monitor.get_latest()
            elapsed = time.time() - self.start_time
            npu_pct = (round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
                       if elapsed > 0 else 0.0)
            print(f"[{self.frame_count}] det:{len(boxes)} "
                  f"trk_total:{total} trk_confirmed:{confirmed} trk_ghosting:{ghosting} "
                  f"zone:{len(zone_tracks)} count:{count}/{self.max_limit} "
                  f"max:{self.max_occ} alerts:{self.alert_manager.alert_count} "
                  f"state:{self.alert_manager._state} fps:{self.fps:.1f} inf:{inf_ms:.1f}ms "
                  f"| CPU:{res['cpu_percent']}% NPU:{npu_pct}% "
                  f"GPU:{res['gpu_percent']}% MEM:{res['memory_used_mb']}MB")

        return Gst.FlowReturn.OK

    def _draw_overlay(self, overlay, ctx, ts, dur):
        sx = WIDTH  / self.ml_input_w
        sy = HEIGHT / self.ml_input_h
        with self.lock:
            zone_tracks = list(self.zone_tracks)
            current_occ = self.current_occ
            alert_log   = list(self.alert_log)

        am         = self.alert_manager
        over_limit = am.active

        # ── Header bar ──────────────────────────────────────────────────────
        ctx.set_source_rgba(0,0,0,0.7)
        ctx.rectangle(0,0,640,95); ctx.fill()
        src  = "CAM"  if self.is_camera else "VIDEO"
        mode = "RTSP" if self.rtsp_mode else "DISPLAY"
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_source_rgb(0,1,0); ctx.set_font_size(18)
        ctx.move_to(10,25)
        ctx.show_text(f"{src}|{mode}  Frame:{self.frame_count}  "
                      f"In-Zone:{current_occ}/{self.max_limit}  "
                      f"Max:{self.max_occ}  Alerts:{am.alert_count}")
        ctx.set_source_rgb(0,1,1); ctx.set_font_size(15)
        ctx.move_to(10,48)
        ctx.show_text(f"FPS:{self.fps:.1f}   "
                      f"{'!! OVER LIMIT' if over_limit else 'NORMAL'}")
        ctx.set_source_rgb(1,1,1); ctx.set_font_size(13)
        ctx.move_to(10,66)
        ctx.show_text(f"Limit:{self.max_limit}   Zone pts:{len(self.zone_norm)}")

        # ── Resource usage line (CPU / NPU / GPU / memory) ─────────────────
        res = self.monitor.get_latest()
        elapsed = time.time() - self.start_time
        npu_disp = (round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
                    if elapsed > 0 else 0.0)
        ctx.set_source_rgb(0.6, 1.0, 0.6); ctx.set_font_size(14)
        ctx.move_to(10, 88)
        ctx.show_text(
            f"CPU:{res['cpu_percent']}%  NPU:{npu_disp}%  "
            f"GPU:{res['gpu_percent']}%  MEM:{res['memory_used_mb']:.0f}MB"
        )

        # ── Over-limit banner (top-right) ───────────────────────────────────
        if over_limit:
            ctx.set_source_rgba(0.9,0,0,0.90)
            ctx.rectangle(WIDTH-340,0,340,36); ctx.fill()
            ctx.set_source_rgb(1,1,1); ctx.set_font_size(17)
            ctx.move_to(WIDTH-330,25)
            ctx.show_text(f"!! OVER LIMIT: {current_occ}/{self.max_limit}")

        # ── Zone polygon ────────────────────────────────────────────────────
        pts = [(int(x*WIDTH),int(y*HEIGHT)) for x,y in self.zone_norm]
        ctx.move_to(*pts[0])
        for px,py in pts[1:]: ctx.line_to(px,py)
        ctx.close_path()
        if over_limit:
            ctx.set_source_rgba(1,0,0,0.18); ctx.fill_preserve()
            ctx.set_source_rgba(1,0,0,0.9)
        else:
            ctx.set_source_rgba(0,0.86,1,0.12); ctx.fill_preserve()
            ctx.set_source_rgba(0,0.86,1,0.7)
        ctx.set_line_width(3); ctx.stroke()
        lx=int(pts[0][0]+6); ly=int(pts[0][1]+24)
        ctx.set_source_rgb(1,1,1); ctx.set_font_size(15)
        ctx.move_to(lx,ly); ctx.show_text("MONITORED ZONE")

        # ── Bounding boxes ───────────────────────────────────────────────────
        ctx.set_line_width(2)
        for tid,bbox in zone_tracks:
            x1,y1,x2,y2 = bbox
            bx=int(x1*sx); by=int(y1*sy); bw=int((x2-x1)*sx); bh=int((y2-y1)*sy)
            ctx.set_source_rgb(1,0.2,0.2)
            ctx.rectangle(bx,by,bw,bh); ctx.stroke()
            label=f"ID{tid}"; lw=len(label)*11+8
            ctx.set_source_rgba(0,0,0,0.75)
            ctx.rectangle(bx,by-24,lw,22); ctx.fill()
            ctx.set_source_rgb(1,1,1); ctx.set_font_size(16)
            ctx.move_to(bx+4,by-6); ctx.show_text(label)

        # ── Alert log ────────────────────────────────────────────────────────
        if alert_log:
            log_h = len(alert_log)*28+10
            ctx.set_source_rgba(0,0,0,0.7)
            ctx.rectangle(0,HEIGHT-log_h,460,log_h); ctx.fill()
            for i,entry in enumerate(alert_log):
                ctx.set_source_rgb(1,0.4,0.4); ctx.set_font_size(16)
                ctx.move_to(10, HEIGHT-(len(alert_log)-i)*28+20)
                ctx.show_text(f"! {entry}")

    def _print_summary(self):
        if self._summary_printed:
            return
        self._summary_printed = True

        self.monitor.stop()
        res = self.monitor.get_results()
        elapsed = time.time() - self.start_time
        npu_percent = res.get('npu_percent')
        avg_inf_ms  = (self.total_npu_invoke_ms / self.invoke_count
                       if self.invoke_count else 0.0)
        if elapsed > 0 and self.invoke_count > 0:
            # Cross-check against actual accumulated interpreter.invoke() time —
            # this is the most reliable NPU utilization figure since it doesn't
            # depend on optional sysfs counters being present on the board.
            npu_percent = round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)

        print("\n"+"="*60)
        print(f"Frames    : {self.frame_count}")
        print(f"Max count : {self.max_occ}")
        print(f"Alerts    : {self.alert_manager.alert_count}")
        print(f"Alert dir : {ALERT_DIR}/")
        print(f"CSV log   : {self.alert_manager.csv_path}")
        print("-"*60)
        print("System Resources (NPU-only inference):")
        print(f"  CPU   : {res.get('cpu_percent')}%")
        print(f"  NPU   : {npu_percent}%  "
              f"(invokes:{self.invoke_count}, avg {avg_inf_ms:.1f} ms/inf)")
        print(f"  GPU   : {res.get('gpu_percent')}%")
        print(f"  Memory: {res.get('memory_used_mb')} MB avg | "
              f"{res.get('peak_memory_mb')} MB peak")
        print("="*60)
        self.alert_manager.close()

    def run(self):
        self.loop = GLib.MainLoop()
        print(f"\n[INFO] Input : {'Camera' if self.is_camera else 'Video'} — {self.video_src}")
        print(f"[INFO] Output: {'RTSP' if self.rtsp_mode else 'Display'}"
              + (f" + file {self.output_file}" if self.output_file else ""))
        print(f"[INFO] Zone  : {len(self.zone_norm)}-point polygon, limit={self.max_limit}")
        if not self.rtsp_mode:
            self.pipeline.set_state(Gst.State.PLAYING)
        else:
            print(f"[INFO] RTSP URL: rtsp://<board-ip>:{RTSP_PORT}{RTSP_MOUNT}")
            print("[INFO] Waiting for client …")
        try:
            self.loop.run()
        except KeyboardInterrupt:
            print("\n[INFO] Stopped")
        finally:
            self._print_summary()
            if not self.rtsp_mode:
                self.pipeline.set_state(Gst.State.NULL)


# ============================================================================
# POLYGON HELPERS
# ============================================================================
def parse_polygon(s):
    try:
        vals = [float(v.strip()) for v in s.split(',')]
        if len(vals) < 6 or len(vals) % 2 != 0:
            raise ValueError("Need >= 3 x,y pairs")
        return [(vals[i],vals[i+1]) for i in range(0,len(vals),2)]
    except Exception as e:
        print(f"[ERROR] Invalid --zone: {e}"); raise SystemExit(1)

def select_polygon_interactively(video_path, w=640, h=360):
    cap = cv2.VideoCapture(video_path)
    ret,frame = cap.read(); cap.release()
    if not ret:
        print("[ERROR] Cannot read frame"); raise SystemExit(1)
    frame = cv2.resize(frame,(w,h))
    pts = []; clone = frame.copy()
    def cb(event,x,y,flags,param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y))
            cv2.circle(frame,(x,y),5,(0,255,0),-1)
            if len(pts)>1: cv2.line(frame,pts[-2],pts[-1],(0,255,0),2)
            cv2.imshow(win,frame)
    win = "Select Zone — ENTER=confirm, R=reset, Q=quit"
    cv2.namedWindow(win); cv2.setMouseCallback(win,cb)
    cv2.putText(frame,"Click zone points. ENTER=confirm, R=reset",
                (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,255),2)
    cv2.imshow(win,frame)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k==13 and len(pts)>=3: break
        elif k==ord('r'):
            pts.clear(); frame[:]=clone[:]
            cv2.putText(frame,"Click zone points. ENTER=confirm, R=reset",
                        (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,255),2)
            cv2.imshow(win,frame)
        elif k==ord('q'):
            cv2.destroyAllWindows(); raise SystemExit(0)
    cv2.destroyAllWindows()
    norm = [(x/w,y/h) for x,y in pts]
    print(f"[INFO] Zone (normalised): {norm}")
    return norm


# ============================================================================
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Occupancy Counting v8 — stable tracking, pure count-driven alerts",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-m','--model',     required=True)
    p.add_argument('-v','--video',     default=CAMERA)
    p.add_argument('-o','--output',    default=None)
    p.add_argument('-r','--rtsp',      action='store_true')
    p.add_argument('--zone',           default=None)
    p.add_argument('--select-zone',    action='store_true')
    p.add_argument('--max-limit',      type=int, default=OCCUPANCY_MAX_LIMIT)
    a = p.parse_args()

    if a.select_zone:
        zone_norm = select_polygon_interactively(a.video)
    elif a.zone:
        zone_norm = parse_polygon(a.zone)
    else:
        zone_norm = DEFAULT_ZONE_NORM
        print("[INFO] Using default zone polygon.")

    Gst.init(None)
    os.environ["XDG_RUNTIME_DIR"] = "/run/user/0"

    OccupancyDetector(
        model_path  = a.model,
        video_src   = a.video,
        zone_norm   = zone_norm,
        max_limit   = a.max_limit,
        output_file = a.output,
        rtsp_mode   = a.rtsp,
    ).run()
