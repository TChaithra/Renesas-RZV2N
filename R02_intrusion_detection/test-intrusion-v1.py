#!/usr/bin/env python3
"""
Intrusion Detection — NXP i.MX8MP, Cairo overlay, RTSP  [v2]
=============================================================
v2 ADDITIONAL FIXES (on top of v1):
  8. Aggressive NMS threshold lowered to 0.3 → kills duplicate boxes
     on the same person (was 0.45, too loose)
  9. MAX BOX SIZE filter: boxes larger than MAX_BOX_AREA_FRAC of the
     full frame are rejected — eliminates face close-ups that the model
     incorrectly tracks as a full-person intrusion
 10. Per-track ONE-BOX enforcement in zone_tracks: if two zone tracks
     have IoU > SAME_PERSON_IOU they are merged → only one ID shown
 11. BT_MAX_AGE reduced to 30 frames — close-up person occluding scene
     kills tracks anyway; shorter age means faster recovery with lower IDs
 12. ZONE_OVERLAP_FRAC raised to 0.4 — giant close-up boxes that barely
     clip the zone boundary no longer trigger intrusion alerts

Board: python3 intrusion_rtsp_v2.py -m Intrusion.tflite -r
PC   : ffplay -rtsp_transport tcp rtsp://192.168.1.167:8614/intrusion
"""

import os
import time
import threading
import numpy as np
import cairo
import cv2
from datetime import datetime

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import Gst, GLib, GstRtspServer

try:
    from tflite_runtime.interpreter import Interpreter
    from tflite_runtime.interpreter import load_delegate
    NPU_AVAILABLE = True
except ImportError:
    import tflite_runtime.interpreter as tflite
    NPU_AVAILABLE = False

# ============================================================================
# CONFIGURATION
# ============================================================================
CAMERA        = "/dev/video4"
WIDTH, HEIGHT = 1920, 1080

CONF_THRESHOLD     = 0.35   # high-conf gate for ByteTrack stage 1
CONF_THRESHOLD_LOW = 0.15   # low-conf gate for ByteTrack stage 2
NMS_THRESHOLD      = 0.30   # FIX v2: lowered from 0.45 to kill duplicate boxes
                             # on same person (more aggressive suppression)

# Minimum box size on 640x360 ML frame — rejects tiny false-positive blobs
MIN_BOX_WIDTH  = 20
MIN_BOX_HEIGHT = 30

# FIX v2: Maximum box area as fraction of full frame (640*360 = 230400 px)
# Boxes > this fraction are close-up faces/torsos, not real standing intruders
# 0.25 = box must be < 25% of frame (max ~240x240 px equivalent)
MAX_BOX_AREA_FRAC = 0.25

# FIX v2: If two confirmed zone tracks overlap by this IoU they are the same
# physical person -> keep only the one with larger box area
SAME_PERSON_IOU = 0.30

# Intrusion zone - normalised 0..1 over the ML input frame (640x360)
ZONE_X1_NORM = 0.2
ZONE_Y1_NORM = 0.2
ZONE_X2_NORM = 0.8
ZONE_Y2_NORM = 0.8

# Zone overlap fraction: box must overlap zone by this fraction of its own area
# FIX v2: raised to 0.4 - giant close-up boxes barely clipping zone edge
# no longer count as intrusions
ZONE_OVERLAP_FRAC = 0.40

PERSON_CLASS_IDS     = [0]
INTRUSION_OUTPUT_DIR = "intrusion_snapshots"

RTSP_PORT  = "8614"
RTSP_MOUNT = "/intrusion"

# ByteTrack tuning
BT_MAX_AGE        = 30   # FIX v2: reduced from 60 - faster ID recovery after
                          # scene occlusion by close-up person
BT_MIN_HITS       = 3    # frames seen before track is shown (reduces ghosts)
BT_IOU_THRESH_HI  = 0.25
BT_IOU_THRESH_LO  = 0.15

# ============================================================================
# HUNGARIAN ASSIGNMENT  (drop-in replacement for broken greedy version)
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
    # Pure-numpy fallback (still better than original greedy sort)
    def _linear_assignment(cost_matrix):
        """Augmenting-path Hungarian — O(n^3), exact."""
        if cost_matrix.size == 0:
            return []
        n_rows, n_cols = cost_matrix.shape
        n = max(n_rows, n_cols)
        # Pad to square
        C = np.full((n, n), cost_matrix.max() + 1.0)
        C[:n_rows, :n_cols] = cost_matrix

        u = np.zeros(n + 1)
        v = np.zeros(n + 1)
        p = np.zeros(n + 1, dtype=int)   # col assignment
        way = np.zeros(n + 1, dtype=int)

        for i in range(1, n + 1):
            p[0] = i
            j0 = 0
            minval = np.full(n + 1, np.inf)
            used = np.zeros(n + 1, dtype=bool)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = np.inf
                j1 = -1
                for j in range(1, n + 1):
                    if not used[j]:
                        cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                        if cur < minval[j]:
                            minval[j] = cur
                            way[j] = j0
                        if minval[j] < delta:
                            delta = minval[j]
                            j1 = j
                for j in range(n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minval[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while j0:
                p[j0] = p[way[j0]]
                j0 = way[j0]

        matches = []
        for j in range(1, n + 1):
            if p[j] != 0 and p[j] - 1 < n_rows and j - 1 < n_cols:
                matches.append((p[j] - 1, j - 1))
        return matches
    print("[INFO] Using pure-numpy Hungarian assignment")


# ============================================================================
# KALMAN FILTER  (tuned for smoother, less jittery bboxes)
# ============================================================================
class KalmanBoxTracker:
    """
    Tracks one bounding box [x1,y1,x2,y2] with a Kalman filter.
    State : [cx, cy, area, ratio, vx, vy, va]

    Changes vs original:
     - P initial velocity uncertainty reduced (1e3 vs 1e4) → less initial jitter
     - Q velocity noise reduced (0.001 vs 0.01) → smoother prediction
    """
    _count = 0

    def __init__(self, bbox):
        self.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]], dtype=np.float32)

        self.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]], dtype=np.float32)

        self.R = np.diag([1., 1., 10., 10.]).astype(np.float32)

        # FIX: reduced velocity process noise → smoother bbox motion
        self.Q = np.diag([1., 1., 1., 1., 0.001, 0.001, 0.00001]).astype(np.float32)

        # FIX: reduced initial velocity uncertainty → less initial jitter
        self.P = np.diag([10., 10., 10., 10., 1e3, 1e3, 1e3]).astype(np.float32)

        self.x = np.zeros((7, 1), dtype=np.float32)
        m = self._bbox_to_z(bbox)
        self.x[:4] = m

        self.time_since_update = 0
        self.hit_streak        = 0
        self.hits              = 0
        self.age               = 0

        self.id    = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1

    @staticmethod
    def _bbox_to_z(bbox):
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2.
        cy = y1 + h / 2.
        area = float(w * h)
        ratio = w / float(h) if h > 0 else 1.
        return np.array([[cx], [cy], [area], [ratio]], dtype=np.float32)

    @staticmethod
    def _z_to_bbox(x):
        cx, cy, area, ratio = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        area  = max(area, 1.)
        ratio = max(ratio, 0.1)
        w = np.sqrt(area * ratio)
        h = area / w
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

    def predict(self):
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.age += 1
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._z_to_bbox(self.x)

    def update(self, bbox):
        self.time_since_update = 0
        self.hits       += 1
        self.hit_streak += 1
        z = self._bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7, dtype=np.float32) - K @ self.H) @ self.P

    def get_state(self):
        return self._z_to_bbox(self.x)

    def get_centroid(self):
        bbox = self.get_state()
        return (int((bbox[0] + bbox[2]) / 2),
                int((bbox[1] + bbox[3]) / 2))


# ============================================================================
# IoU HELPER
# ============================================================================
def _iou_batch(bb_test, bb_gt):
    bb_gt   = bb_gt[np.newaxis, :, :]
    bb_test = bb_test[:, np.newaxis, :]
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = ((bb_test[..., 2] - bb_test[..., 0]) *
                 (bb_test[..., 3] - bb_test[..., 1]))
    area_gt   = ((bb_gt[..., 2]   - bb_gt[..., 0]) *
                 (bb_gt[..., 3]   - bb_gt[..., 1]))
    return inter / (area_test + area_gt - inter + 1e-6)


# ============================================================================
# ZONE OVERLAP TEST  (replaces centroid-only check)
# ============================================================================
def _box_zone_overlap_frac(box, zone_x1, zone_y1, zone_x2, zone_y2):
    """Return what fraction of `box` overlaps the zone. Range 0..1."""
    bx1, by1, bx2, by2 = box
    ix1 = max(bx1, zone_x1);  iy1 = max(by1, zone_y1)
    ix2 = min(bx2, zone_x2);  iy2 = min(by2, zone_y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    box_area = max((bx2 - bx1) * (by2 - by1), 1)
    return inter / box_area


# ============================================================================
# SAME-PERSON DEDUPLICATION  (FIX v2)
# ============================================================================
def _deduplicate_zone_tracks(zone_tracks, iou_threshold=SAME_PERSON_IOU):
    """
    Given a list of (track_id, bbox) that are all in-zone, remove duplicates
    where two different track IDs are overlapping the same physical person.

    When two boxes have IoU > iou_threshold:
      - Keep the one with the LARGER box area (more complete person view)
      - Discard the smaller one
    Returns a filtered list of (track_id, bbox).
    """
    if len(zone_tracks) <= 1:
        return zone_tracks

    boxes  = np.array([t[1] for t in zone_tracks], dtype=np.float32)
    areas  = ((boxes[:, 2] - boxes[:, 0]) *
              (boxes[:, 3] - boxes[:, 1]))

    n = len(zone_tracks)
    suppressed = [False] * n

    # Compare every pair
    for i in range(n):
        if suppressed[i]:
            continue
        for j in range(i + 1, n):
            if suppressed[j]:
                continue
            # Compute IoU between box i and box j
            ix1 = max(boxes[i, 0], boxes[j, 0])
            iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2])
            iy2 = min(boxes[i, 3], boxes[j, 3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            iou   = inter / (areas[i] + areas[j] - inter + 1e-6)
            if iou > iou_threshold:
                # Suppress the smaller box
                if areas[i] >= areas[j]:
                    suppressed[j] = True
                else:
                    suppressed[i] = True
                    break  # i is gone, move to next i

    return [t for t, s in zip(zone_tracks, suppressed) if not s]


# ============================================================================
# BYTETRACK TRACKER  (fixed: uses all detections, not just zone-filtered)
# ============================================================================
class ByteTracker:
    """
    Pure-numpy ByteTrack with Hungarian assignment.

    KEY CHANGE: receives ALL person detections (not just zone-filtered).
    Zone filtering is done AFTER tracking. This means:
      - tracks survive brief zone exits → no ID restarts
      - IDs are stable even when a person walks to zone boundary
    """
    def __init__(self, max_age=BT_MAX_AGE, min_hits=BT_MIN_HITS,
                 iou_thresh_hi=BT_IOU_THRESH_HI,
                 iou_thresh_lo=BT_IOU_THRESH_LO):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_thresh_hi = iou_thresh_hi
        self.iou_thresh_lo = iou_thresh_lo
        self.trackers      = []
        self.frame_count   = 0
        KalmanBoxTracker._count = 0

    def update(self, detections_with_scores):
        """
        detections_with_scores : list of [x1,y1,x2,y2,score]  (ALL persons)
        Returns list of (track_id, bbox [x1,y1,x2,y2]) for confirmed tracks.
        """
        self.frame_count += 1

        # Predict all existing tracks
        predicted_boxes = []
        alive = []
        for t in self.trackers:
            pred = t.predict()
            if not np.any(np.isnan(pred)):
                predicted_boxes.append(pred)
                alive.append(t)
        self.trackers = alive

        dets_hi = [d for d in detections_with_scores if d[4] >= CONF_THRESHOLD]
        dets_lo = [d for d in detections_with_scores
                   if CONF_THRESHOLD_LOW <= d[4] < CONF_THRESHOLD]

        dets_hi_arr = np.array([d[:4] for d in dets_hi]) if dets_hi else np.empty((0,4))
        dets_lo_arr = np.array([d[:4] for d in dets_lo]) if dets_lo else np.empty((0,4))
        pred_arr    = np.array(predicted_boxes)           if predicted_boxes else np.empty((0,4))

        unmatched_trackers = list(range(len(self.trackers)))
        unmatched_dets_hi  = list(range(len(dets_hi)))

        # Stage 1: high-conf detections → existing tracks  (Hungarian)
        if len(dets_hi_arr) > 0 and len(pred_arr) > 0:
            iou_mat  = _iou_batch(dets_hi_arr, pred_arr)
            cost_mat = 1. - iou_mat
            matched  = _linear_assignment(cost_mat)

            matched_t, matched_d = set(), set()
            for d_idx, t_idx in matched:
                if iou_mat[d_idx, t_idx] >= self.iou_thresh_hi:
                    self.trackers[t_idx].update(dets_hi_arr[d_idx])
                    matched_t.add(t_idx)
                    matched_d.add(d_idx)

            unmatched_trackers = [i for i in range(len(self.trackers))
                                  if i not in matched_t]
            unmatched_dets_hi  = [i for i in range(len(dets_hi_arr))
                                  if i not in matched_d]

        # Stage 2: low-conf detections → remaining tracks  (Hungarian)
        if len(dets_lo_arr) > 0 and len(unmatched_trackers) > 0:
            rem_pred  = pred_arr[unmatched_trackers]
            iou_mat2  = _iou_batch(dets_lo_arr, rem_pred)
            cost_mat2 = 1. - iou_mat2
            matched2  = _linear_assignment(cost_mat2)

            matched_t2 = set()
            for d_idx, r_idx in matched2:
                t_idx = unmatched_trackers[r_idx]
                if iou_mat2[d_idx, r_idx] >= self.iou_thresh_lo:
                    self.trackers[t_idx].update(dets_lo_arr[d_idx])
                    matched_t2.add(r_idx)

            unmatched_trackers = [unmatched_trackers[i]
                                  for i in range(len(unmatched_trackers))
                                  if i not in matched_t2]

        # Age unmatched; remove old tracks
        for t_idx in unmatched_trackers:
            self.trackers[t_idx].time_since_update += 1
        self.trackers = [t for t in self.trackers
                         if t.time_since_update <= self.max_age]

        # New tracks for unmatched high-conf detections
        for d_idx in unmatched_dets_hi:
            self.trackers.append(KalmanBoxTracker(dets_hi_arr[d_idx]))

        # Return confirmed tracks as list of (id, bbox)
        result = []
        for t in self.trackers:
            if (t.time_since_update == 0 and
                    (t.hit_streak >= self.min_hits or
                     self.frame_count <= self.min_hits)):
                bbox = t.get_state().astype(int).tolist()
                result.append((t.id, bbox))
        return result


# ============================================================================
# CPU PREPROCESSOR  (unchanged)
# ============================================================================
class CPUPreprocessor:
    def __init__(self, target_width, target_height, input_dtype):
        self.target_width  = target_width
        self.target_height = target_height
        self.input_dtype   = input_dtype
        self.output_buffer = np.zeros(
            (1, target_height, target_width, 3), dtype=input_dtype)

    def process(self, frame):
        orig_h, orig_w = frame.shape[:2]
        target_h, target_w = self.target_height, self.target_width
        scale  = min(target_w / orig_w, target_h / orig_h)
        new_w  = int(orig_w * scale)
        new_h  = int(orig_h * scale)
        pad_x  = (target_w - new_w) // 2
        pad_y  = (target_h - new_h) // 2
        if new_w != orig_w or new_h != orig_h:
            frame = cv2.resize(frame, (new_w, new_h),
                               interpolation=cv2.INTER_LINEAR)
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = frame
        if self.input_dtype == np.uint8:
            np.copyto(self.output_buffer[0], padded)
        elif self.input_dtype == np.int8:
            np.subtract(padded, 128, out=self.output_buffer[0], casting='unsafe')
        else:
            self.output_buffer[0] = padded.astype(np.float32) / 255.0
        return self.output_buffer, scale, pad_x, pad_y


# ============================================================================
# POSTPROCESSOR  (added minimum box size filter)
# ============================================================================
class OptimizedPostprocessor:
    def __init__(self, conf_threshold=0.1, nms_threshold=0.45,
                 topk=500, person_class_ids=None):
        self.conf_threshold   = conf_threshold
        self.nms_threshold    = nms_threshold
        self.topk             = topk
        self.person_class_ids = person_class_ids or PERSON_CLASS_IDS

    def _nms_numpy(self, boxes, scores, iou_threshold):
        if boxes.shape[0] == 0:
            return np.array([], dtype=int)
        x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
        areas = (x2-x1+1)*(y2-y1+1)
        order = scores.argsort()[::-1]
        keep  = []
        while order.size > 0:
            i = order[0]; keep.append(i)
            if order.size == 1: break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w   = np.maximum(0.0, xx2-xx1+1)
            h   = np.maximum(0.0, yy2-yy1+1)
            inter = w * h
            iou   = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(iou <= iou_threshold)[0] + 1]
        return np.array(keep, dtype=int)

    def process(self, output_data, frame_shape, input_shape,
                scale_params, scale, pad_x, pad_y):
        out = output_data
        if scale_params['scale'] is not None:
            out = (out.astype(np.float32)
                   - scale_params['zero_point']) * scale_params['scale']
        out = np.squeeze(out)
        if len(out.shape) == 2 and out.shape[1] > out.shape[0]:
            out = out.T
        if out.ndim == 1:
            out = np.expand_dims(out, 0)
        if out.shape[0] == 0 or out.shape[1] < 5:
            return [], [], []

        frame_h, frame_w = frame_shape
        in_h, in_w       = input_shape

        class_scores = out[:, 4:]
        max_scores   = class_scores.max(axis=1)
        class_ids    = class_scores.argmax(axis=1)

        conf_mask = max_scores > self.conf_threshold
        if not np.any(conf_mask):
            return [], [], []

        valid = np.where(conf_mask)[0]
        valid = valid[np.isin(class_ids[valid], self.person_class_ids)]
        if len(valid) == 0:
            return [], [], []

        sel_scores = max_scores[valid]
        sel_cls    = class_ids[valid]
        sel_preds  = out[valid, :4]

        if sel_scores.shape[0] > self.topk:
            idx        = np.argpartition(-sel_scores, self.topk)[:self.topk]
            sel_scores = sel_scores[idx]
            sel_cls    = sel_cls[idx]
            sel_preds  = sel_preds[idx]

        cx = (sel_preds[:,0]*in_w - pad_x) / scale
        cy = (sel_preds[:,1]*in_h - pad_y) / scale
        bw = (sel_preds[:,2]*in_w) / scale
        bh = (sel_preds[:,3]*in_h) / scale

        x1 = np.clip(cx-bw/2.0, 0, frame_w-1)
        y1 = np.clip(cy-bh/2.0, 0, frame_h-1)
        x2 = np.clip(cx+bw/2.0, 0, frame_w-1)
        y2 = np.clip(cy+bh/2.0, 0, frame_h-1)

        # Filter tiny boxes — almost always false positives
        width_mask  = (x2 - x1) >= MIN_BOX_WIDTH
        height_mask = (y2 - y1) >= MIN_BOX_HEIGHT

        # FIX v2: filter giant boxes — close-up faces/torsos filling the frame
        # These are not valid standing-person detections inside the zone
        frame_area  = frame_w * frame_h
        box_areas   = (x2 - x1) * (y2 - y1)
        size_mask   = width_mask & height_mask & (box_areas < MAX_BOX_AREA_FRAC * frame_area)

        if not np.any(size_mask):
            return [], [], []

        x1, y1, x2, y2 = x1[size_mask], y1[size_mask], x2[size_mask], y2[size_mask]
        sel_scores = sel_scores[size_mask]
        sel_cls    = sel_cls[size_mask]

        boxes = np.stack([x1,y1,x2,y2], axis=1).astype(np.float32)
        keep  = self._nms_numpy(boxes, sel_scores.astype(np.float32),
                                self.nms_threshold)
        if keep.size == 0:
            return [], [], []

        final_boxes  = boxes[keep].astype(np.int32).tolist()
        final_scores = sel_scores[keep].tolist()
        final_cls    = sel_cls[keep].tolist()
        return final_boxes, final_scores, final_cls


# ============================================================================
# MAIN DETECTOR
# ============================================================================
class IntrusionDetector:
    def __init__(self, model_path, video_src, output_file=None, rtsp_mode=False):
        self.video_src   = video_src
        self.output_file = output_file
        self.rtsp_mode   = rtsp_mode
        self.is_camera   = video_src.startswith("/dev/video")

        self.lock          = threading.Lock()
        self.frame_count   = 0
        self.fps           = 0.0
        self.actual_fps    = 30.0
        self.last_fps_time = time.time()

        self.ml_input_w, self.ml_input_h = 640, 360

        # FIX: store (track_id, bbox) pairs for zone intruders only
        self.zone_tracks     = []   # list of (track_id, bbox) in zone
        self.tracked_objects = {}   # { track_id -> bbox } — all confirmed tracks

        self.intrusion_ids    = set()
        self.saved_events     = set()
        self.total_intrusions = 0
        self.alert_log        = []

        self._media_configured = False

        self.snapshots_dir = INTRUSION_OUTPUT_DIR
        os.makedirs(self.snapshots_dir, exist_ok=True)
        print(f"[INFO] Snapshots dir : {self.snapshots_dir}/")

        self._load_model(model_path)

        # FIX: ByteTracker now receives ALL detections
        self.tracker = ByteTracker(
            max_age      = BT_MAX_AGE,
            min_hits     = BT_MIN_HITS,
            iou_thresh_hi = BT_IOU_THRESH_HI,
            iou_thresh_lo = BT_IOU_THRESH_LO,
        )
        print("[INFO] Tracker: ByteTrack (fixed — all-detect mode)")

        if self.rtsp_mode:
            self._build_rtsp_pipeline()
        else:
            self._build_display_pipeline()

    # ------------------------------------------------------------------
    def _load_model(self, model_path):
        print(f"[INFO] Loading: {model_path}")
        os.makedirs("/tmp/npu_cache", exist_ok=True)
        os.environ["VIV_VX_CACHE_BINARY_GRAPH_DIR"]    = "/tmp/npu_cache"
        os.environ["VIV_VX_ENABLE_CACHE_GRAPH_BINARY"] = "1"

        if NPU_AVAILABLE:
            try:
                delegate = load_delegate('libvx_delegate.so')
                self.interpreter = Interpreter(
                    model_path, experimental_delegates=[delegate])
                print("[INFO] NPU enabled")
            except Exception as e:
                print(f"[WARN] NPU failed: {e} — using CPU")
                self.interpreter = Interpreter(model_path, num_threads=4)
        else:
            self.interpreter = tflite.Interpreter(model_path, num_threads=4)
            print("[INFO] Using CPU")

        self.interpreter.allocate_tensors()
        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        s = self.input_details[0]['shape']
        self.in_h, self.in_w = int(s[1]), int(s[2])
        in_dtype = self.input_details[0]['dtype']

        self.scale_params = {'scale': None, 'zero_point': 0}
        try:
            qp = self.output_details[0].get('quantization_parameters', {})
            if qp.get('scales'):
                self.scale_params['scale'] = float(qp['scales'][0])
            if qp.get('zero_points'):
                self.scale_params['zero_point'] = int(qp['zero_points'][0])
        except Exception:
            pass

        self.preprocessor  = CPUPreprocessor(self.in_w, self.in_h, in_dtype)
        self.postprocessor = OptimizedPostprocessor(
            conf_threshold   = CONF_THRESHOLD_LOW,
            nms_threshold    = NMS_THRESHOLD,
            topk             = 500,
            person_class_ids = PERSON_CLASS_IDS,
        )

        dummy, _, _, _ = self.preprocessor.process(
            np.zeros((480, 640, 3), dtype=np.uint8))
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy)
        self.interpreter.invoke()
        print("[INFO] Model ready")

    # ------------------------------------------------------------------
    def _source_str(self):
        if self.is_camera:
            return (f"v4l2src device={self.video_src} ! "
                    f"video/x-raw,width={WIDTH},height={HEIGHT},framerate=30/1")
        return (f"filesrc location={self.video_src} ! qtdemux ! h264parse ! "
                f"vpudec ! imxvideoconvert_g2d ! "
                f"video/x-raw,width={WIDTH},height={HEIGHT}")

    # ------------------------------------------------------------------
    def _build_display_pipeline(self):
        src = self._source_str()
        if self.output_file:
            p = (
                f"{src} ! "
                f"imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                f"tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                f"cairooverlay name=overlay ! "
                f"tee name=out "
                f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! "
                f"mp4mux ! filesink location={self.output_file} "
                f"out. ! queue ! autovideosink sync=false "
                f"t. ! queue max-size-buffers=10 ! "
                f"imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true "
                f"max-buffers=2 sync=false"
            )
        else:
            p = (
                f"{src} ! "
                f"imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                f"tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                f"cairooverlay name=overlay ! autovideosink sync=false "
                f"t. ! queue max-size-buffers=10 ! "
                f"imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true "
                f"max-buffers=2 sync=false"
            )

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

    # ------------------------------------------------------------------
    def _build_rtsp_pipeline(self):
        self.server = GstRtspServer.RTSPServer()
        self.server.set_service(RTSP_PORT)

        factory = GstRtspServer.RTSPMediaFactory()
        factory.set_shared(True)
        factory.set_latency(200)

        src = self._source_str()

        if self.output_file:
            launch = (
                f"( {src} ! "
                f"imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                f"tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                f"cairooverlay name=overlay ! "
                f"videoconvert ! video/x-raw,format=I420 ! "
                f"tee name=out "
                f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! "
                f"mp4mux ! filesink location={self.output_file} "
                f"out. ! queue ! vpuenc_h264 bitrate=5000 ! h264parse ! "
                f"rtph264pay name=pay0 pt=96 config-interval=1 "
                f"t. ! queue max-size-buffers=10 ! "
                f"imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true "
                f"max-buffers=2 sync=false )"
            )
        else:
            launch = (
                f"( {src} ! "
                f"imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                f"tee name=t "
                f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                f"cairooverlay name=overlay ! "
                f"videoconvert ! video/x-raw,format=I420 ! "
                f"vpuenc_h264 bitrate=5000 ! h264parse ! "
                f"rtph264pay name=pay0 pt=96 config-interval=1 "
                f"t. ! queue max-size-buffers=10 ! "
                f"imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true "
                f"max-buffers=2 sync=false )"
            )

        factory.set_launch(launch)
        factory.connect("media-configure", self._on_media_configure)

        mounts = self.server.get_mount_points()
        mounts.add_factory(RTSP_MOUNT, factory)
        self.server.attach(None)

        print("[INFO] Mode: RTSP" + (" + SAVE" if self.output_file else ""))
        print(f"[RTSP] rtsp://0.0.0.0:{RTSP_PORT}{RTSP_MOUNT}")

    # ------------------------------------------------------------------
    def _on_media_configure(self, factory, media):
        if self._media_configured:
            return
        self._media_configured = True

        element = media.get_element()
        if not element:
            print("[WARN] media.get_element() returned None")
            return

        overlay = element.get_by_name("overlay")
        if overlay:
            overlay.connect("draw", self._draw_overlay)
            overlay.connect("caps-changed", self._on_caps_changed)
            print("[RTSP] cairooverlay signals connected")
        else:
            print("[WARN] 'overlay' element not found in media bin")

        ml_sink = element.get_by_name("ml_sink")
        if ml_sink:
            ml_sink.connect("new-sample", self._on_ml_sample)
            print("[RTSP] ml_sink signal connected")
        else:
            print("[WARN] 'ml_sink' element not found in media bin")

        print("[RTSP] Pipeline configured — client may connect")

    def _on_caps_changed(self, overlay, caps):
        s = caps.get_structure(0)
        print(f"[INFO] Overlay resolution: "
              f"{s.get_value('width')}x{s.get_value('height')}")

    def _on_bus_message(self, bus, message):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("\n[INFO] EOS")
            self._print_summary()
            self.pipeline.set_state(Gst.State.NULL)
            self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = message.parse_error()
            print(f"[ERROR] {err}: {dbg}")
            self.pipeline.set_state(Gst.State.NULL)
            self.loop.quit()

    # ------------------------------------------------------------------
    def _on_ml_sample(self, appsink):
        self.frame_count += 1

        if self.frame_count % 10 == 0:
            now = time.time()
            dt  = now - self.last_fps_time
            self.fps           = 10 / dt if dt > 0 else 0
            self.actual_fps    = self.fps if self.fps > 0 else 30.0
            self.last_fps_time = now

        sample = appsink.emit("pull-sample")
        if not sample:
            return Gst.FlowReturn.OK

        buf  = sample.get_buffer()
        caps = sample.get_caps()
        ret, mem = buf.map(Gst.MapFlags.READ)
        if not ret:
            return Gst.FlowReturn.OK

        s = caps.get_structure(0)
        h, w = s.get_value("height"), s.get_value("width")
        frame = np.ndarray((h, w, 3), dtype=np.uint8, buffer=mem.data).copy()
        buf.unmap(mem)

        # ── Inference ─────────────────────────────────────────────────────
        inp, scale, pad_x, pad_y = self.preprocessor.process(frame)
        self.interpreter.set_tensor(self.input_details[0]['index'], inp)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_details[0]['index'])

        person_boxes, person_scores, _ = self.postprocessor.process(
            out,
            (self.ml_input_h, self.ml_input_w),
            (self.in_h, self.in_w),
            self.scale_params, scale, pad_x, pad_y,
        )

        # ── Zone pixel boundaries ──────────────────────────────────────────
        zone_x1 = int(ZONE_X1_NORM * self.ml_input_w)
        zone_y1 = int(ZONE_Y1_NORM * self.ml_input_h)
        zone_x2 = int(ZONE_X2_NORM * self.ml_input_w)
        zone_y2 = int(ZONE_Y2_NORM * self.ml_input_h)

        # ── FIX: send ALL detections to ByteTracker ────────────────────────
        all_dets = [[*box, score]
                    for box, score in zip(person_boxes, person_scores)]

        # ByteTracker → list of (track_id, bbox)
        all_tracks = self.tracker.update(all_dets)   # [(id, [x1,y1,x2,y2]), ...]

        # ── FIX: zone filter on tracks (bbox overlap, not centroid) ────────
        zone_tracks   = []
        for tid, bbox in all_tracks:
            overlap = _box_zone_overlap_frac(
                bbox, zone_x1, zone_y1, zone_x2, zone_y2)
            if overlap >= ZONE_OVERLAP_FRAC:
                zone_tracks.append((tid, bbox))

        # ── FIX v2: remove duplicate boxes on the same physical person ────
        zone_tracks   = _deduplicate_zone_tracks(zone_tracks)
        intrusion_ids = {tid for tid, _ in zone_tracks}

        # ── Intrusion events — one snapshot per unique track ID ───────────
        for tid, bbox in zone_tracks:
            if tid not in self.saved_events:
                self._save_snapshot(frame, bbox, tid)
                self.saved_events.add(tid)
                self.total_intrusions += 1
                ts_human = datetime.now().strftime("%H:%M:%S")
                self.alert_log.append(f"{ts_human} — Intruder detected")
                if len(self.alert_log) > 5:
                    self.alert_log.pop(0)
                print(f"[INTRUSION] ID{tid} @ frame {self.frame_count}")

        with self.lock:
            self.zone_tracks  = zone_tracks
            self.intrusion_ids = intrusion_ids

        if self.frame_count % 30 == 1:
            print(f"[{self.frame_count}] all_det:{len(person_boxes)} "
                  f"all_trk:{len(all_tracks)} "
                  f"zone:{len(zone_tracks)} "
                  f"events:{self.total_intrusions} "
                  f"fps:{self.fps:.1f}")

        return Gst.FlowReturn.OK

    # ------------------------------------------------------------------
    def _save_snapshot(self, frame, box, oid):
        try:
            x1, y1, x2, y2 = box
            ts       = datetime.now()
            ts_str   = ts.strftime("%Y%m%d_%H%M%S_%f")
            ts_human = ts.strftime("%Y-%m-%d %H:%M:%S")

            crop = frame[max(0, y1):min(self.ml_input_h, y2),
                         max(0, x1):min(self.ml_input_w, x2)]
            crop_file = None
            if crop.size > 0:
                crop_file = f"intrusion_ID{oid}_{ts_str}.png"
                cv2.imwrite(
                    os.path.join(self.snapshots_dir, crop_file),
                    cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            full_frame = frame.copy()
            cv2.rectangle(full_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            full_file = f"full_frame_ID{oid}_{ts_str}.png"
            cv2.imwrite(
                os.path.join(self.snapshots_dir, full_file),
                cv2.cvtColor(full_frame, cv2.COLOR_RGB2BGR))

            log_path     = os.path.join(self.snapshots_dir, "intrusion_log.csv")
            write_header = not os.path.exists(log_path)
            with open(log_path, "a") as f:
                if write_header:
                    f.write("timestamp,tracker_id,frame,"
                            "box_x1,box_y1,box_x2,box_y2,"
                            "crop_file,full_frame_file\n")
                f.write(f"{ts_human},{oid},{self.frame_count},"
                        f"{x1},{y1},{x2},{y2},"
                        f"{crop_file},{full_file}\n")

            print(f"[SAVED] {ts_human} | ID{oid} | "
                  f"frame:{self.frame_count} | box:({x1},{y1},{x2},{y2})")
        except Exception as e:
            print(f"[ERROR] Snapshot: {e}")

    # ------------------------------------------------------------------
    def _draw_overlay(self, overlay, ctx, ts, dur):
        sx = WIDTH  / self.ml_input_w
        sy = HEIGHT / self.ml_input_h

        with self.lock:
            zone_tracks   = list(self.zone_tracks)
            intrusion_ids = set(self.intrusion_ids)
            alert_log     = list(self.alert_log)

        n_intruding = len(intrusion_ids)

        # ── Header bar ────────────────────────────────────────────────────
        ctx.set_source_rgba(0, 0, 0, 0.7)
        ctx.rectangle(0, 0, 560, 75)
        ctx.fill()

        src  = "CAM"  if self.is_camera else "VIDEO"
        mode = "RTSP" if self.rtsp_mode else "DISPLAY"

        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL,
                             cairo.FONT_WEIGHT_BOLD)
        ctx.set_source_rgb(0, 1, 0)
        ctx.set_font_size(18)
        ctx.move_to(10, 25)
        ctx.show_text(
            f"{src}|{mode}  Frame:{self.frame_count}  "
            f"In-Zone:{len(zone_tracks)}  Events:{self.total_intrusions}"
        )
        ctx.set_source_rgb(0, 1, 1)
        ctx.set_font_size(16)
        ctx.move_to(10, 48)
        ctx.show_text(f"FPS: {self.fps:.1f}")
        ctx.set_source_rgb(1, 1, 1)
        ctx.move_to(10, 68)
        ctx.show_text(
            f"Zone ({ZONE_X1_NORM:.1f},{ZONE_Y1_NORM:.1f})"
            f"→({ZONE_X2_NORM:.1f},{ZONE_Y2_NORM:.1f})"
        )

        # ── Saved counter (top-right) ─────────────────────────────────────
        ctx.set_source_rgba(0, 0, 0, 0.7)
        ctx.rectangle(WIDTH - 230, 0, 230, 36)
        ctx.fill()
        ctx.set_source_rgb(1, 1, 1)
        ctx.set_font_size(16)
        ctx.move_to(WIDTH - 220, 25)
        ctx.show_text(f"Saved: {len(self.saved_events)}")

        # ── Intrusion alert banner ────────────────────────────────────────
        if n_intruding > 0:
            ctx.set_source_rgba(0.9, 0, 0, 0.85)
            ctx.rectangle(WIDTH - 230, 40, 230, 32)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_font_size(15)
            ctx.move_to(WIDTH - 220, 62)
            ctx.show_text(f"!! INTRUSION: {n_intruding} person(s)")

        # ── Restricted zone border + fill ─────────────────────────────────
        zx1 = int(ZONE_X1_NORM * WIDTH);  zy1 = int(ZONE_Y1_NORM * HEIGHT)
        zx2 = int(ZONE_X2_NORM * WIDTH);  zy2 = int(ZONE_Y2_NORM * HEIGHT)

        if n_intruding > 0:
            ctx.set_source_rgba(1, 0, 0, 0.18)
            ctx.rectangle(zx1, zy1, zx2 - zx1, zy2 - zy1)
            ctx.fill()
            ctx.set_source_rgba(1, 0, 0, 0.9)
        else:
            ctx.set_source_rgba(1, 0, 0, 0.4)

        ctx.set_line_width(3)
        ctx.rectangle(zx1, zy1, zx2 - zx1, zy2 - zy1)
        ctx.stroke()
        ctx.set_font_size(15)
        ctx.move_to(zx1 + 6, zy1 + 22)
        ctx.show_text("RESTRICTED ZONE")

        # ── FIX: draw bboxes from zone_tracks — each ID appears exactly once
        ctx.set_line_width(2)
        for tid, bbox in zone_tracks:
            x1, y1, x2, y2 = bbox
            bx = int(x1 * sx);  by = int(y1 * sy)
            bw = int((x2 - x1) * sx);  bh = int((y2 - y1) * sy)

            ctx.set_source_rgb(1, 0, 0)
            ctx.rectangle(bx, by, bw, bh)
            ctx.stroke()

            label = f"ID{tid}"
            lw    = len(label) * 11 + 8
            ctx.set_source_rgba(0, 0, 0, 0.75)
            ctx.rectangle(bx, by - 24, lw, 22)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_font_size(16)
            ctx.move_to(bx + 4, by - 6)
            ctx.show_text(label)

        # ── Alert log — bottom-left ────────────────────────────────────────
        if alert_log:
            log_h = len(alert_log) * 28 + 10
            ctx.set_source_rgba(0, 0, 0, 0.7)
            ctx.rectangle(0, HEIGHT - log_h, 420, log_h)
            ctx.fill()
            for i, entry in enumerate(alert_log):
                ctx.set_source_rgb(1, 0.4, 0.4)
                ctx.set_font_size(16)
                ctx.move_to(10, HEIGHT - (len(alert_log) - i) * 28 + 20)
                ctx.show_text(f"! {entry}")

    # ------------------------------------------------------------------
    def _print_summary(self):
        print("\n" + "="*50)
        print(f"Frames: {self.frame_count} | Events: {self.total_intrusions}")
        print(f"Saved : {self.snapshots_dir}/")
        print("="*50)

    # ------------------------------------------------------------------
    def run(self):
        self.loop = GLib.MainLoop()

        print(f"\n[INFO] Input : {'Camera' if self.is_camera else 'Video'} "
              f"— {self.video_src}")
        print(f"[INFO] Output: {'RTSP' if self.rtsp_mode else 'Display'}"
              + (f" + file {self.output_file}" if self.output_file else ""))

        if not self.rtsp_mode:
            print("[INFO] Starting display pipeline …")
            self.pipeline.set_state(Gst.State.PLAYING)
        else:
            print(f"[INFO] RTSP server listening on port {RTSP_PORT}")
            print(f"[INFO] Stream URL: rtsp://<board-ip>:{RTSP_PORT}{RTSP_MOUNT}")
            print("[INFO] Waiting for client …\n")

        try:
            self.loop.run()
        except KeyboardInterrupt:
            print("\n[INFO] Stopped")
        finally:
            self._print_summary()
            if not self.rtsp_mode:
                self.pipeline.set_state(Gst.State.NULL)


# ============================================================================
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('-m', '--model',  required=True)
    p.add_argument('-v', '--video',  default=CAMERA)
    p.add_argument('-o', '--output', default=None)
    p.add_argument('-r', '--rtsp',   action='store_true')
    a = p.parse_args()

    Gst.init(None)
    os.environ["XDG_RUNTIME_DIR"] = "/run/user/0"
    IntrusionDetector(a.model, a.video, a.output, a.rtsp).run()
