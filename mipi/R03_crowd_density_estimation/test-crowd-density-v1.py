#!/usr/bin/env python3
"""
Crowd Density Estimation — NXP i.MX8MP, Cairo overlay, RTSP  [v5]
===================================================================
Same crowd-density MATH as crowd_density.py (self-calibrating
PerspectiveCalibrator, vectorized grid density, connected-region
hotspot detection) — pipeline architecture from intrusion_rtsp_v3.py,
and now the TRACKER + FLICKER FIX from intrusion_rtsp_v3.py too:

  * Tracking: ByteTrack (Kalman + two-stage Hungarian association)
    replaces the old SORT tracker. Stage 1 matches high-confidence
    detections; stage 2 re-matches leftover tracks against LOW-confidence
    detections the postprocessor would otherwise discard. This directly
    targets occlusion in dense crowds — a person partially blocked by
    someone in front of them dips below CONF_THRESHOLD for a few frames
    under plain SORT and loses their track (new ID on re-appearance);
    ByteTrack's stage 2 usually keeps the same ID through that gap.

  * Flicker/ghost-box fix: ByteTracker.update() only returns tracks that
    were matched to a REAL detection this frame (time_since_update == 0)
    AND have hit_streak >= BT_MIN_HITS (3). Kalman-coasted predictions
    (no detection this frame) are never drawn and never fed into the
    density grid — this is what removes the flashing/ghost boxes that a
    naive "draw every live track" approach produces every time a
    detection is briefly missed.

  * Same-person dedupe: after tracking, two track IDs with high IoU are
    merged (larger box kept) — catches duplicate boxes on one physical
    person without collapsing two distinct, closely-packed people, which
    is the specific failure mode the old blanket dedupe_rects()-on-
    tracked-output could hit in dense crowds.

  * Single GStreamer pipeline, `tee`'d in hardware:
      - one branch -> cairooverlay -> hardware vpuenc_h264 -> record/RTSP
      - one branch -> imxvideoconvert_g2d (GPU downscale) -> appsink (ML)
    No second/third Python-side encode pipeline, no AsyncWriter thread,
    no separate MJPEG/RTSP server class pushing frames from Python.

  * Overlay is drawn with Cairo vector calls directly into the hardware
    video path (cairooverlay), not cv2.rectangle/putText on a raw numpy
    1080p buffer, and not the manual half-res cv2.blendLinear heatmap
    trick from crowd_density.py OPT2/OPT6. Cairo alpha-fill replaces
    that entirely — cheaper and matches the intrusion reference exactly.

  * Inference is synchronous inside the `new-sample` appsink callback
    (strict NPU-only, same as intrusion v3) instead of an async thread
    + queue + INFER_EVERY_N throttle. The pipeline itself paces frame
    delivery, so the extra threading layer isn't needed.

  * SystemResourceMonitor (CPU/NPU/GPU/mem) ported unchanged from the
    intrusion reference.

  * NPU fallback: NONE. Strict-NPU-only — tflite_runtime + the vx
    delegate are hard requirements; missing either is a fatal exit,
    never a silent CPU-interpreter fallback.

Board: python3 crowd_density_v3.py -m yolov8n_int8_320.tflite -r
PC   : ffplay -rtsp_transport tcp rtsp://<board-ip>:8615/crowd
"""

import os
import sys
import time
import math
import threading
from datetime import datetime
from collections import deque

import numpy as np
import cairo
import cv2
import psutil

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import Gst, GLib, GstRtspServer

# ── Strict NPU-only import — no CPU-interpreter fallback anywhere ───────────
from tflite_runtime.interpreter import Interpreter, load_delegate

# ============================================================================
# CONFIGURATION
# ============================================================================
CAMERA        = "/dev/video3"
WIDTH, HEIGHT = 1920, 1080

MODEL_INPUT_SIZE = 320
CONF_THRESHOLD     = 0.40   # high-conf gate for ByteTrack stage 1
CONF_THRESHOLD_LOW = 0.15   # low-conf gate for ByteTrack stage 2 (occlusion recovery)
NMS_THRESHOLD      = 0.45

PERSON_MIN_HEIGHT_FRAC = 0.06
PERSON_MAX_ASPECT      = 1.40
PERSON_MAX_WIDTH_FRAC  = 0.60
PERSON_CLASS_IDS       = [0]

# Max box area as fraction of the ML frame — rejects only extreme
# close-ups (a face/torso pressed right up against the lens), NOT
# ordinary near-camera people. Raised from the intrusion reference's
# 0.25: that value assumes a fixed intrusion zone where anyone that
# close is almost certainly a false positive. A crowd/office camera has
# legitimate people sitting near the lens, and 0.25 was rejecting them
# outright — that was the #1 cause of "detections too rare" with people
# in the foreground never getting boxed at all.
MAX_BOX_AREA_FRAC = 0.75

# Same-person dedup: if two confirmed tracks overlap by this IoU after
# tracking, they're almost certainly one physical person with two boxes
# (not two people standing close together) — keep the larger box.
# Deliberately lower than the old crowd_density.py 0.55 dedupe (which
# risked merging two distinct, closely-packed people) but not as
# aggressive as intrusion's 0.30, since crowd scenes have legitimately
# adjacent people more often than intrusion zones do.
SAME_PERSON_IOU = 0.40

# ML working resolution — GPU-downscaled by imxvideoconvert_g2d before
# it ever reaches Python/appsink (mirrors intrusion's ml_input_w/h)
ML_W, ML_H = 640, 360

# Crowd grid / density (unchanged from crowd_density.py)
CROWD_GRID_ROWS           = 6
CROWD_GRID_COLS           = 8
CROWD_MIN_HOTSPOT_CELLS   = 3
CROWD_ANALYSIS_EVERY_N    = 10   # recompute the density grid every N ml_sink samples

PERSON_REAL_HEIGHT_M      = 1.7
CROWD_NEIGHBOR_RADIUS_M   = 1.0
DENSITY_MODERATE          = 1.0
DENSITY_HIGH              = 2.5
CALIB_BANDS               = 16
CALIB_PER_BAND            = 48
CALIB_MIN_SAMPLES         = 80
CALIB_MIN_BANDS           = 3
CALIB_DEFAULT_PERSON_FRAC = 0.18

# ByteTrack tuning — ported from intrusion_rtsp_v3.py. BT_MIN_HITS=3 is the
# key anti-flicker/anti-ghost knob: a track isn't drawn/counted until it's
# been genuinely re-detected 3 frames running, not just Kalman-coasted.
#
# BT_MAX_AGE=20 (raised from the intrusion reference's 8): small/distant/
# edge-of-frame people routinely have gaps where the detector emits NOTHING
# for several frames (not just a low-confidence box ByteTrack's stage-2 can
# recover — a genuine absence). 8 frames (~0.6s @13fps) was too short a
# grace period and caused constant ID churn on background people even
# though the near-camera person (large, always detected) stayed rock
# solid on one ID the whole time. Raising this is free: display only ever
# shows tracks with time_since_update==0 (see ByteTracker.update), so a
# track quietly surviving longer in the background changes nothing on
# screen — it only means a person gets their OLD id back instead of a new
# one when detection resumes.
BT_MAX_AGE       = 20    # frames a track survives with no matching detection
BT_MIN_HITS      = 3     # frames seen before a track is shown (kills ghosts)
BT_IOU_THRESH_HI = 0.25  # stage-1 (high-conf) match gate
BT_IOU_THRESH_LO = 0.15  # stage-2 (low-conf / occlusion recovery) match gate

CROWD_OUTPUT_DIR = "crowd_density_snapshots"

RTSP_PORT  = "8615"
RTSP_MOUNT = "/crowd"


# ============================================================================
# IoU / assignment helpers
# ============================================================================
def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def dedupe_rects(rects, iou_thresh=0.55, containment_thresh=0.85, max_containment_area_ratio=6.0):
    """NMS-style dedup on raw per-frame detections (pre-tracking). Also
    catches containment (small box nested in a larger one), not just IoU —
    see _deduplicate_tracks for why IoU alone isn't enough, and why
    containment is gated by a size-ratio cap (a small distant person
    shouldn't be deleted just because their box falls inside a giant
    near-camera person's silhouette)."""
    if not rects:
        return []
    rects = [list(map(int, r)) for r in rects]
    areas = [max(1, (r[2] - r[0]) * (r[3] - r[1])) for r in rects]
    order = sorted(range(len(rects)), key=lambda i: areas[i], reverse=True)
    kept = []
    for idx in order:
        box = rects[idx]
        dup = False
        for k in kept:
            iou = _iou_xyxy(box, rects[k])
            ix1, iy1 = max(box[0], rects[k][0]), max(box[1], rects[k][1])
            ix2, iy2 = min(box[2], rects[k][2]), min(box[3], rects[k][3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            containment = inter / max(1, areas[idx])
            size_ratio = areas[k] / max(1, areas[idx])  # kept box is always >= area (sorted desc)
            if iou >= iou_thresh or (containment >= containment_thresh
                                      and size_ratio <= max_containment_area_ratio):
                dup = True
                break
        if not dup:
            kept.append(idx)
    return [rects[i] for i in kept]


def _iou_batch(bb_test, bb_gt):
    """IoU matrix, shape (len(bb_test), len(bb_gt)). Ported from intrusion ref."""
    bb_gt = bb_gt[np.newaxis, :, :]
    bb_test = bb_test[:, np.newaxis, :]
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    return inter / (area_test + area_gt - inter + 1e-6)


# ── Hungarian assignment — ported from intrusion_rtsp_v3.py (drop-in
# replacement for a greedy assign; exact optimum instead of first-match) ──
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
        """Augmenting-path Hungarian — O(n^3), exact."""
        if cost_matrix.size == 0:
            return []
        n_rows, n_cols = cost_matrix.shape
        n = max(n_rows, n_cols)
        C = np.full((n, n), cost_matrix.max() + 1.0)
        C[:n_rows, :n_cols] = cost_matrix

        u = np.zeros(n + 1)
        v = np.zeros(n + 1)
        p = np.zeros(n + 1, dtype=int)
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


def _deduplicate_tracks(tracks, iou_threshold=SAME_PERSON_IOU, containment_threshold=0.85,
                         max_containment_area_ratio=6.0):
    """
    Given confirmed (track_id, bbox) pairs, merge duplicate boxes that
    belong to the same physical person. Two merge conditions:
      1. High IoU (SAME_PERSON_IOU) — two similarly-sized overlapping boxes.
      2. High containment — a small box sits almost entirely inside a much
         larger box (e.g. a face detection nested inside a full-body
         detection of the same person). IoU alone misses this case: a
         small box fully inside a big one can have LOW IoU (the union is
         dominated by the big box) even though it's clearly a duplicate.
    Keeps the larger box in both cases.

    Containment is gated by max_containment_area_ratio: a near-camera
    person's box can be 10-20x larger than a small/distant background
    person's box purely from perspective, and the distant person's box
    can easily fall mostly inside that silhouette without being the same
    person. A real single-person double-detection (e.g. face box nested
    in body box) is rarely more than ~5-6x apart in area. Above that
    ratio we only merge on IoU, never on containment — this stops the
    dedupe pass from silently deleting real background people standing
    near/behind a large foreground person.
    """
    if len(tracks) <= 1:
        return tracks
    boxes = np.array([t[1] for t in tracks], dtype=np.float32)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    n = len(tracks)
    suppressed = [False] * n
    for i in range(n):
        if suppressed[i]:
            continue
        for j in range(i + 1, n):
            if suppressed[j]:
                continue
            ix1 = max(boxes[i, 0], boxes[j, 0]); iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2]); iy2 = min(boxes[i, 3], boxes[j, 3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            iou = inter / (areas[i] + areas[j] - inter + 1e-6)
            larger_area = max(areas[i], areas[j])
            smaller_area = min(areas[i], areas[j])
            containment = inter / (smaller_area + 1e-6)
            size_ratio = larger_area / (smaller_area + 1e-6)
            is_dup = iou > iou_threshold or (
                containment > containment_threshold and size_ratio <= max_containment_area_ratio
            )
            if is_dup:
                if areas[i] >= areas[j]:
                    suppressed[j] = True
                else:
                    suppressed[i] = True
                    break
    return [t for t, s in zip(tracks, suppressed) if not s]


# ============================================================================
# KALMAN FILTER — ported unchanged from intrusion_rtsp_v3.py (tuned for
# smoother, less jittery boxes: lower initial velocity uncertainty and
# lower velocity process noise than the old crowd SORT tracker had).
# ============================================================================
class KalmanBoxTracker:
    """Tracks one bbox [x1,y1,x2,y2]. State: [cx, cy, area, ratio, vx, vy, va]."""
    _count = 0

    def __init__(self, bbox):
        self.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)

        self.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]], dtype=np.float32)

        self.R = np.diag([1., 1., 10., 10.]).astype(np.float32)
        self.Q = np.diag([1., 1., 1., 1., 0.001, 0.001, 0.00001]).astype(np.float32)
        self.P = np.diag([10., 10., 10., 10., 1e3, 1e3, 1e3]).astype(np.float32)

        self.x = np.zeros((7, 1), dtype=np.float32)
        self.x[:4] = self._bbox_to_z(bbox)

        self.time_since_update = 0
        self.hit_streak = 0
        self.hits = 0
        self.age = 0

        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1

    @staticmethod
    def _bbox_to_z(bbox):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w / 2., y1 + h / 2.
        area = float(w * h)
        ratio = w / float(h) if h > 0 else 1.
        return np.array([[cx], [cy], [area], [ratio]], dtype=np.float32)

    @staticmethod
    def _z_to_bbox(x):
        cx, cy, area, ratio = float(x[0, 0]), float(x[1, 0]), float(x[2, 0]), float(x[3, 0])
        area = max(area, 1.); ratio = max(ratio, 0.1)
        w = np.sqrt(area * ratio); h = area / w
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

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
        self.hits += 1
        self.hit_streak += 1
        z = self._bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7, dtype=np.float32) - K @ self.H) @ self.P

    def get_state(self):
        return self._z_to_bbox(self.x)


# ============================================================================
# BYTETRACK — ported from intrusion_rtsp_v3.py. Two-stage association: a
# high-confidence pass (normal SORT-style matching), then a second pass
# that re-matches leftover tracks against LOW-confidence detections the
# postprocessor would otherwise have thrown away. This is what fixes
# occlusion-driven track loss in dense crowds — a partially-blocked person
# who dips below CONF_THRESHOLD for a few frames still gets picked back up
# in stage 2 instead of dying and re-spawning as a new ID.
#
# Flicker/ghost fix: update() only returns tracks that were matched THIS
# frame (time_since_update == 0) AND have hit_streak >= min_hits. Kalman-
# coasted predictions (no real detection this frame) are never drawn or
# fed into the density grid — this is what kills overlay flicker.
# ============================================================================
class ByteTracker:
    def __init__(self, max_age=BT_MAX_AGE, min_hits=BT_MIN_HITS,
                 iou_thresh_hi=BT_IOU_THRESH_HI, iou_thresh_lo=BT_IOU_THRESH_LO):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_thresh_hi = iou_thresh_hi
        self.iou_thresh_lo = iou_thresh_lo
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def update(self, detections_with_scores):
        """
        detections_with_scores: list of [x1,y1,x2,y2,score] (ALL persons,
        not pre-filtered by confidence — that split happens here).
        Returns list of (track_id, bbox) for confirmed, freshly-matched tracks.
        """
        self.frame_count += 1

        predicted_boxes, alive = [], []
        for t in self.trackers:
            pred = t.predict()
            if not np.any(np.isnan(pred)):
                predicted_boxes.append(pred)
                alive.append(t)
        self.trackers = alive

        dets_hi = [d for d in detections_with_scores if d[4] >= CONF_THRESHOLD]
        dets_lo = [d for d in detections_with_scores
                   if CONF_THRESHOLD_LOW <= d[4] < CONF_THRESHOLD]

        dets_hi_arr = np.array([d[:4] for d in dets_hi]) if dets_hi else np.empty((0, 4))
        dets_lo_arr = np.array([d[:4] for d in dets_lo]) if dets_lo else np.empty((0, 4))
        pred_arr = np.array(predicted_boxes) if predicted_boxes else np.empty((0, 4))

        unmatched_trackers = list(range(len(self.trackers)))
        unmatched_dets_hi = list(range(len(dets_hi)))

        # Stage 1: high-conf detections -> existing tracks (Hungarian)
        if len(dets_hi_arr) > 0 and len(pred_arr) > 0:
            iou_mat = _iou_batch(dets_hi_arr, pred_arr)
            cost_mat = 1. - iou_mat
            matched = _linear_assignment(cost_mat)

            matched_t, matched_d = set(), set()
            for d_idx, t_idx in matched:
                if iou_mat[d_idx, t_idx] >= self.iou_thresh_hi:
                    self.trackers[t_idx].update(dets_hi_arr[d_idx])
                    matched_t.add(t_idx)
                    matched_d.add(d_idx)

            unmatched_trackers = [i for i in range(len(self.trackers)) if i not in matched_t]
            unmatched_dets_hi = [i for i in range(len(dets_hi_arr)) if i not in matched_d]

        # Stage 2: low-conf detections -> remaining tracks (Hungarian) —
        # the occlusion-recovery pass that plain SORT doesn't have.
        if len(dets_lo_arr) > 0 and len(unmatched_trackers) > 0:
            rem_pred = pred_arr[unmatched_trackers]
            iou_mat2 = _iou_batch(dets_lo_arr, rem_pred)
            cost_mat2 = 1. - iou_mat2
            matched2 = _linear_assignment(cost_mat2)

            matched_t2 = set()
            for d_idx, r_idx in matched2:
                t_idx = unmatched_trackers[r_idx]
                if iou_mat2[d_idx, r_idx] >= self.iou_thresh_lo:
                    self.trackers[t_idx].update(dets_lo_arr[d_idx])
                    matched_t2.add(r_idx)

            unmatched_trackers = [unmatched_trackers[i]
                                   for i in range(len(unmatched_trackers))
                                   if i not in matched_t2]

        for t_idx in unmatched_trackers:
            self.trackers[t_idx].time_since_update += 1
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]

        for d_idx in unmatched_dets_hi:
            self.trackers.append(KalmanBoxTracker(dets_hi_arr[d_idx]))

        result = []
        for t in self.trackers:
            if (t.time_since_update == 0 and
                    (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                bbox = t.get_state().astype(int).tolist()
                result.append((t.id, bbox))
        return result


# ============================================================================
# Self-calibrating perspective (unchanged math, operates in ML coord space)
# ============================================================================
class PerspectiveCalibrator:
    def __init__(self, frame_h, moderate, high, radius_m,
                 n_bands=CALIB_BANDS, per_band=CALIB_PER_BAND):
        self.frame_h = frame_h
        self.n_bands = n_bands
        self.band_h = max(1, frame_h // n_bands)
        self.bands = [deque(maxlen=per_band) for _ in range(n_bands)]
        self.total = 0
        self._a = 0.0
        self._b = float(frame_h) * CALIB_DEFAULT_PERSON_FRAC
        self._const_h = None
        self.ready = False
        self.moderate = moderate
        self.high = high
        self.radius_m = radius_m
        self.last_peak_density = 0.0

    def update(self, rects, frame_h=None):
        if frame_h and frame_h != self.frame_h:
            self.frame_h = frame_h
            self.band_h = max(1, frame_h // self.n_bands)
        for x1, y1, x2, y2 in rects:
            h = y2 - y1
            if h < 8:
                continue
            foot = min(self.frame_h - 1, max(0, int(y2)))
            b = min(self.n_bands - 1, foot // self.band_h)
            self.bands[b].append(float(h))
            self.total += 1

    def refit(self):
        ys, hs, ws = [], [], []
        for b in range(self.n_bands):
            d = self.bands[b]
            if len(d) >= 3:
                ys.append((b + 0.5) * self.band_h)
                hs.append(float(np.median(np.fromiter(d, np.float32))))
                ws.append(len(d))
        self._const_h = float(np.median(hs)) if hs else None
        enough = self.total >= CALIB_MIN_SAMPLES
        if enough and len(ys) >= CALIB_MIN_BANDS:
            try:
                a, b = np.polyfit(np.asarray(ys, np.float64), np.asarray(hs, np.float64),
                                   1, w=np.asarray(ws, np.float64))
                self._a, self._b = float(a), float(b)
                self.ready = True
            except Exception:
                if self._const_h:
                    self._a, self._b = 0.0, self._const_h
                    self.ready = True
        elif enough and self._const_h:
            self._a, self._b = 0.0, self._const_h
            self.ready = True
        else:
            self.ready = False

    def expected_height(self, y):
        h = self._a * y + self._b
        return float(min(max(h, 8.0), self.frame_h))

    def ppm(self, y):
        return self.expected_height(y) / PERSON_REAL_HEIGHT_M

    def status(self):
        if self.ready:
            return "calibrated"
        return f"refining {min(99, int(self.total / max(1, CALIB_MIN_SAMPLES) * 100))}%"


def _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot):
    regions = []
    visited = np.zeros_like(crowd_mask, dtype=bool)
    for sr in range(grid_r):
        for sc in range(grid_c):
            if crowd_mask[sr, sc] == 1 and not visited[sr, sc]:
                stack = [(sr, sc)]; region = []
                while stack:
                    cr, cc = stack.pop()
                    if (cr < 0 or cr >= grid_r or cc < 0 or cc >= grid_c
                            or visited[cr, cc] or crowd_mask[cr, cc] == 0):
                        continue
                    visited[cr, cc] = True; region.append((cr, cc))
                    stack.extend([(cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)])
                if len(region) >= min_hotspot:
                    regions.append(region)
    return regions


def analyze_crowd_density(rects, frame_w, frame_h, grid_r, grid_c, min_hotspot, calib):
    """
    Vectorized grid person-density analysis — identical math to
    crowd_density.py's OPT-4 version, operating directly in ML
    coordinate space (frame_w x frame_h = ML_W x ML_H) instead of a
    separate EDGE_ANALYSIS copy — one less resize, same result.
    """
    cell_h = max(1, frame_h // grid_r)
    cell_w = max(1, frame_w // grid_c)

    calib.update(rects, frame_h)
    calib.refit()

    feet = [(0.5 * (x1 + x2), float(y2)) for x1, y1, x2, y2 in rects]
    n = len(feet)
    radius_m = calib.radius_m
    area_m2 = math.pi * radius_m * radius_m

    density_grid = np.zeros((grid_r, grid_c), dtype=np.float32)
    peak_density = 0.0

    if n:
        fx = np.array([f[0] for f in feet], dtype=np.float32)
        fy = np.array([f[1] for f in feet], dtype=np.float32)
        ppm = np.array([calib.ppm(float(y)) for y in fy], dtype=np.float32)

        dx = fx[:, None] - fx[None, :]
        dy = fy[:, None] - fy[None, :]
        ppm_avg = 0.5 * (ppm[:, None] + ppm[None, :])
        np.maximum(ppm_avg, 1e-6, out=ppm_avg)
        dist_m = np.hypot(dx, dy) / ppm_avg

        counts = (dist_m <= radius_m).sum(axis=1)
        local_density = counts.astype(np.float32) / area_m2
        peak_density = float(local_density.max())

        for (fxi, fyi), dens in zip(feet, local_density):
            gc_ = min(grid_c - 1, max(0, int(fxi // cell_w)))
            gr_ = min(grid_r - 1, max(0, int(fyi // cell_h)))
            val = float(dens) / max(0.01, calib.high)
            if val > density_grid[gr_, gc_]:
                density_grid[gr_, gc_] = val

        if density_grid.max() > 0:
            density_grid = cv2.dilate(density_grid, np.ones((3, 3), np.float32))
        density_grid = np.clip(density_grid, 0.0, 1.0)

    calib.last_peak_density = peak_density
    threshold = calib.moderate / max(0.01, calib.high)
    crowd_mask = (density_grid >= threshold).astype(np.uint8)
    if peak_density >= calib.high:
        level = 'high'
    elif peak_density >= calib.moderate:
        level = 'moderate'
    else:
        level = 'normal'
    hotspot_regions = _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot)
    crowd_pct = float(crowd_mask.sum()) / (grid_r * grid_c) * 100.0
    return density_grid, threshold, hotspot_regions, crowd_pct, level


# ============================================================================
# CPU preprocessor (letterbox + quantize) — ported from intrusion reference
# ============================================================================
class CPUPreprocessor:
    def __init__(self, target_width, target_height, input_dtype):
        self.target_width = target_width
        self.target_height = target_height
        self.input_dtype = input_dtype
        self.output_buffer = np.zeros((1, target_height, target_width, 3), dtype=input_dtype)

    def process(self, frame):
        orig_h, orig_w = frame.shape[:2]
        target_h, target_w = self.target_height, self.target_width
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        pad_x, pad_y = (target_w - new_w) // 2, (target_h - new_h) // 2
        if new_w != orig_w or new_h != orig_h:
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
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
# Person postprocessor — same filters as crowd_density.py (min height frac,
# max aspect, max width frac) applied in ML coordinate space
# ============================================================================
class PersonPostprocessor:
    """
    Gates at CONF_THRESHOLD_LOW (not CONF_THRESHOLD) and returns scores
    alongside boxes — ByteTracker needs the low-confidence detections too,
    it does its own hi/lo split internally (see ByteTracker.update).
    """
    def __init__(self, conf_threshold=CONF_THRESHOLD_LOW, nms_threshold=NMS_THRESHOLD,
                 person_class_ids=None):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.person_class_ids = person_class_ids or PERSON_CLASS_IDS

    def process(self, output_data, scale_params, frame_w, frame_h,
                model_size, scale, pad_x, pad_y):
        out = output_data
        if scale_params['scale'] is not None:
            out = (out.astype(np.float32) - scale_params['zero_point']) * scale_params['scale']
        out = np.squeeze(out)
        if out.ndim == 2 and out.shape[0] < out.shape[1]:
            out = out.T
        if out.ndim == 1:
            out = np.expand_dims(out, 0)
        if out.shape[0] == 0 or out.shape[1] < 5:
            return [], []

        if out.shape[1] > 5:
            cids = np.argmax(out[:, 4:], axis=1)
            scores = out[:, 4:][np.arange(len(out)), cids]
            mask = (scores > self.conf_threshold) & np.isin(cids, self.person_class_ids)
        else:
            scores = out[:, 4]
            mask = scores > self.conf_threshold

        filt, fscores = out[mask], scores[mask]
        if len(filt) == 0:
            return [], []

        xc, yc, w, h = filt[:, 0], filt[:, 1], filt[:, 2], filt[:, 3]
        S = model_size
        if np.max(filt[:, :4]) <= 1.01:
            xc, yc, w, h = xc * S, yc * S, w * S, h * S
        xc = (xc - pad_x) / scale
        yc = (yc - pad_y) / scale
        w = w / scale
        h = h / scale
        x1 = (xc - w / 2).astype(int)
        y1 = (yc - h / 2).astype(int)
        boxes = [[x1[i], y1[i], int(w[i]), int(h[i])] for i in range(len(filt))]
        idx = cv2.dnn.NMSBoxes(boxes, fscores.tolist(), self.conf_threshold, self.nms_threshold)

        boxes_out, scores_out = [], []
        if len(idx):
            min_h = PERSON_MIN_HEIGHT_FRAC * frame_h
            max_w = PERSON_MAX_WIDTH_FRAC * frame_w
            max_area = MAX_BOX_AREA_FRAC * frame_w * frame_h
            for i in np.array(idx).flatten():
                x, y, bw, bh = boxes[i]
                if bh < min_h:
                    continue
                if bw > PERSON_MAX_ASPECT * bh:
                    continue
                if bw > max_w:
                    continue
                if bw * bh > max_area:
                    # Close-up face/torso filling the frame — not a valid
                    # standing-person detection. Ported from intrusion FIX v2.
                    continue
                x1c = max(0, min(frame_w - 1, x))
                y1c = max(0, min(frame_h - 1, y))
                x2c = max(0, min(frame_w - 1, x + bw))
                y2c = max(0, min(frame_h - 1, y + bh))
                boxes_out.append([x1c, y1c, x2c, y2c])
                scores_out.append(float(fscores[i]))
        return boxes_out, scores_out


# ============================================================================
# SYSTEM RESOURCE MONITOR — ported unchanged from intrusion_rtsp_v3.py
# ============================================================================
class SystemResourceMonitor:
    def __init__(self):
        self._running = False
        self._thread = None
        self._samples = []
        self._lock = threading.Lock()
        self._process = psutil.Process(os.getpid())
        self.total_cores = psutil.cpu_count(logical=True)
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
                self._npu_idle_path = p; self.npu_available = True
                print(f"[INFO] NPU Monitor: idle at {p}"); break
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
                self._gpu_idle_path = p; self.gpu_available = True; break
        if not self.gpu_available and self._npu_load_path:
            self.gpu_available = True

    def _parse_idle_ns(self, content):
        vals = {}
        for line in content.strip().split('\n'):
            sep = ':' if ':' in line else ('=' if '=' in line else None)
            if sep:
                k, v = line.split(sep, 1)
                try:
                    vals[k.strip().lower()] = int(v.strip().replace('ns', '').replace(',', '').strip())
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
                    d_on = on - self._prev_npu_on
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
                     if any(k in l.lower() for k in ['gc7000', 'gc520', 'gpu', '3d', '2d', 'g2d']) and '%' in l]
                if g:
                    return max(g)
            except Exception:
                pass
        return 0.0

    def _sample_loop(self):
        while self._running:
            try:
                pc = psutil.cpu_percent(interval=None, percpu=True)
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
            self.avg_active_cores = round(sum(s['active_cores'] for s in self._samples) / n)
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
            'cpu_percent': round(self.avg_cpu, 1), 'npu_percent': round(self.avg_npu, 1),
            'gpu_percent': round(self.avg_gpu, 1), 'active_cores': self.avg_active_cores,
            'total_cores': self.total_cores, 'memory_used_mb': round(self.avg_memory_mb, 1),
            'peak_memory_mb': round(self.peak_memory_mb, 1),
        }

    def get_latest(self):
        with self._lock:
            if not self._samples:
                return {'cpu_percent': 0.0, 'npu_percent': 0.0, 'gpu_percent': 0.0, 'memory_used_mb': 0.0}
            s = self._samples[-1]
            return {'cpu_percent': round(s['cpu'], 1), 'npu_percent': round(s['npu'], 1),
                    'gpu_percent': round(s['gpu'], 1), 'memory_used_mb': round(s['memory_mb'], 1)}


# ============================================================================
# MAIN DETECTOR — architecture mirrors IntrusionDetector 1:1
# ============================================================================
class CrowdDensityDetector:
    def __init__(self, model_path, video_src, output_file=None, rtsp_mode=False,
                 grid_rows=CROWD_GRID_ROWS, grid_cols=CROWD_GRID_COLS,
                 min_hotspot=CROWD_MIN_HOTSPOT_CELLS,
                 density_moderate=DENSITY_MODERATE, density_high=DENSITY_HIGH,
                 neighbor_radius=CROWD_NEIGHBOR_RADIUS_M):
        self.video_src = video_src
        self.output_file = output_file
        self.rtsp_mode = rtsp_mode
        self.is_camera = video_src.startswith("/dev/video")

        self.grid_rows, self.grid_cols = grid_rows, grid_cols
        self.min_hotspot = min_hotspot

        self.lock = threading.Lock()
        self.frame_count = 0
        self.fps = 0.0
        self.last_fps_time = time.time()

        self.ml_input_w, self.ml_input_h = ML_W, ML_H

        # Shared render state (consumed by _draw_overlay)
        self.tracked_rects = []
        self.tracked_tracks = []  # [(track_id, bbox), ...] — confirmed, non-coasted only
        self.density_grid = None
        self.threshold = 0.10
        self.hotspot_regions = []
        self.crowd_pct = 0.0
        self.current_level = 'normal'
        self.alert_log = []
        self.crowd_alerts = 0
        self._alert_active = False

        self._media_configured = False
        self._summary_printed = False

        self.start_time = time.time()
        self.total_npu_invoke_ms = 0.0
        self.invoke_count = 0

        self.snapshots_dir = CROWD_OUTPUT_DIR
        os.makedirs(self.snapshots_dir, exist_ok=True)
        print(f"[INFO] Snapshots dir : {self.snapshots_dir}/")

        self._load_model(model_path)

        self.monitor = SystemResourceMonitor()
        self.monitor.start()

        self.tracker = ByteTracker(
            max_age=BT_MAX_AGE, min_hits=BT_MIN_HITS,
            iou_thresh_hi=BT_IOU_THRESH_HI, iou_thresh_lo=BT_IOU_THRESH_LO,
        )
        self.calib = PerspectiveCalibrator(self.ml_input_h, density_moderate,
                                            density_high, neighbor_radius)
        print("[INFO] Tracker: ByteTrack (hi/lo two-stage, confirmed-only display)")

        if self.rtsp_mode:
            self._build_rtsp_pipeline()
        else:
            self._build_display_pipeline()

    # ------------------------------------------------------------------
    def _load_model(self, model_path):
        print(f"[INFO] Loading: {model_path}")
        os.makedirs("/tmp/npu_cache", exist_ok=True)
        os.environ["VIV_VX_CACHE_BINARY_GRAPH_DIR"] = "/tmp/npu_cache"
        os.environ["VIV_VX_ENABLE_CACHE_GRAPH_BINARY"] = "1"

        # STRICT NPU-ONLY — identical policy to crowd_density.py: no CPU
        # interpreter fallback exists anywhere in this file.
        try:
            delegate = load_delegate('libvx_delegate.so')
            self.interpreter = Interpreter(model_path, experimental_delegates=[delegate])
            print("[INFO] NPU delegate loaded — running NPU-only inference")
        except Exception as e:
            print(f"[ERROR] Failed to load NPU (vx) delegate: {e}")
            print("[ERROR] This build is NPU-only (no CPU fallback). Exiting.")
            sys.exit(1)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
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

        self.preprocessor = CPUPreprocessor(self.in_w, self.in_h, in_dtype)
        self.postprocessor = PersonPostprocessor(CONF_THRESHOLD_LOW, NMS_THRESHOLD, PERSON_CLASS_IDS)

        dummy, _, _, _ = self.preprocessor.process(np.zeros((self.ml_input_h, self.ml_input_w, 3), dtype=np.uint8))
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy)
        self.interpreter.invoke()
        print("[INFO] Model ready")

    # ------------------------------------------------------------------
    def _source_str(self):
        if self.is_camera:
            return (f"v4l2src device={self.video_src} ! "
                    f"video/x-raw,width={WIDTH},height={HEIGHT},framerate=30/1")
        return (f"filesrc location={self.video_src} ! qtdemux ! h264parse ! "
                f"vpudec ! imxvideoconvert_g2d ! video/x-raw,width={WIDTH},height={HEIGHT}")

    # ------------------------------------------------------------------
    def _ml_branch(self):
        # GPU (G2D) downscale to ML resolution BEFORE it reaches Python —
        # mirrors intrusion's ml_sink branch exactly.
        return (f"imxvideoconvert_g2d ! "
                f"video/x-raw,width={self.ml_input_w},height={self.ml_input_h},format=RGB16 ! "
                f"videoconvert ! video/x-raw,format=RGB ! "
                f"appsink name=ml_sink emit-signals=true drop=true max-buffers=2 sync=false")

    def _build_display_pipeline(self):
        src = self._source_str()
        if self.output_file:
            p = (f"{src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                 f"tee name=t "
                 f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                 f"cairooverlay name=overlay ! tee name=out "
                 f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! "
                 f"mp4mux ! filesink location={self.output_file} "
                 f"out. ! queue ! autovideosink sync=false "
                 f"t. ! queue max-size-buffers=10 ! {self._ml_branch()}")
        else:
            p = (f"{src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                 f"tee name=t "
                 f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                 f"cairooverlay name=overlay ! autovideosink sync=false "
                 f"t. ! queue max-size-buffers=10 ! {self._ml_branch()}")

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
            launch = (f"( {src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                      f"tee name=t "
                      f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                      f"cairooverlay name=overlay ! "
                      f"videoconvert ! video/x-raw,format=I420 ! tee name=out "
                      f"out. ! queue ! vpuenc_h264 bitrate=8000 ! h264parse ! "
                      f"mp4mux ! filesink location={self.output_file} "
                      f"out. ! queue ! vpuenc_h264 bitrate=5000 ! h264parse ! "
                      f"rtph264pay name=pay0 pt=96 config-interval=1 "
                      f"t. ! queue max-size-buffers=10 ! {self._ml_branch()} )")
        else:
            launch = (f"( {src} ! imxvideoconvert_g2d ! video/x-raw,format=BGRx ! "
                      f"tee name=t "
                      f"t. ! queue max-size-buffers=2 leaky=downstream ! "
                      f"cairooverlay name=overlay ! "
                      f"videoconvert ! video/x-raw,format=I420 ! "
                      f"vpuenc_h264 bitrate=5000 ! h264parse ! "
                      f"rtph264pay name=pay0 pt=96 config-interval=1 "
                      f"t. ! queue max-size-buffers=10 ! {self._ml_branch()} )")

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
        ml_sink = element.get_by_name("ml_sink")
        if ml_sink:
            ml_sink.connect("new-sample", self._on_ml_sample)
            print("[RTSP] ml_sink signal connected")
        print("[RTSP] Pipeline configured — client may connect")

    def _on_caps_changed(self, overlay, caps):
        s = caps.get_structure(0)
        print(f"[INFO] Overlay resolution: {s.get_value('width')}x{s.get_value('height')}")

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
        """
        Synchronous NPU inference inside the appsink callback — same
        threading model as the intrusion reference. No async thread,
        no INFER_EVERY_N throttle: GStreamer paces frame delivery.
        """
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            now = time.time()
            dt = now - self.last_fps_time
            self.fps = 10 / dt if dt > 0 else 0
            self.last_fps_time = now

        sample = appsink.emit("pull-sample")
        if not sample:
            return Gst.FlowReturn.OK

        buf = sample.get_buffer()
        caps = sample.get_caps()
        ret, mem = buf.map(Gst.MapFlags.READ)
        if not ret:
            return Gst.FlowReturn.OK

        s = caps.get_structure(0)
        h, w = s.get_value("height"), s.get_value("width")
        frame = np.ndarray((h, w, 3), dtype=np.uint8, buffer=mem.data).copy()
        buf.unmap(mem)

        # ── Inference (NPU-only) ────────────────────────────────────────
        inp, scale, pad_x, pad_y = self.preprocessor.process(frame)
        self.interpreter.set_tensor(self.input_details[0]['index'], inp)
        t0 = time.time()
        self.interpreter.invoke()
        inf_ms = (time.time() - t0) * 1000
        self.total_npu_invoke_ms += inf_ms
        self.invoke_count += 1
        out = self.interpreter.get_tensor(self.output_details[0]['index'])

        rects, scores = self.postprocessor.process(out, self.scale_params, w, h,
                                                     MODEL_INPUT_SIZE, scale, pad_x, pad_y)
        # NMS-style dedupe on the raw per-frame detections (pre-tracking)
        if rects:
            deduped = dedupe_rects(rects)
            # dedupe_rects doesn't carry scores through, so re-pair by box
            score_by_box = {tuple(r): s for r, s in zip(rects, scores)}
            rects = deduped
            scores = [score_by_box.get(tuple(r), 0.0) for r in deduped]

        # ── ByteTrack: hi/lo two-stage association (see ByteTracker.update).
        # Only returns tracks matched THIS frame with hit_streak >= min_hits
        # — that's what makes the overlay flicker-free (no coasted/ghost boxes).
        all_dets = [[*box, score] for box, score in zip(rects, scores)]
        all_tracks = self.tracker.update(all_dets)          # [(id, [x1,y1,x2,y2]), ...]

        # Same-person dedupe: merge two track IDs on one physical person
        # (keeps the larger box), rather than a generic IoU box-merge —
        # avoids collapsing two distinct, closely-packed people in a crowd.
        all_tracks = _deduplicate_tracks(all_tracks)
        tracked_boxes = [bbox for _, bbox in all_tracks]

        # ── Density grid recompute every CROWD_ANALYSIS_EVERY_N samples ─
        if self.frame_count % CROWD_ANALYSIS_EVERY_N == 0 or self.frame_count == 1:
            (density_grid, threshold, hotspot_regions,
             crowd_pct, level) = analyze_crowd_density(
                tracked_boxes, w, h, self.grid_rows, self.grid_cols, self.min_hotspot, self.calib)
            with self.lock:
                self.density_grid = density_grid
                self.threshold = threshold
                self.hotspot_regions = hotspot_regions
                self.crowd_pct = crowd_pct
                self.current_level = level

        with self.lock:
            self.tracked_tracks = all_tracks
            self.tracked_rects = tracked_boxes

        # ── Alert on HIGH density (edge-triggered, like crowd_density.py) ─
        with self.lock:
            level_now = self.current_level
            hotspots_now = list(self.hotspot_regions)
            pct_now = self.crowd_pct
        if level_now == 'high':
            if not self._alert_active:
                self._alert_active = True
                self.crowd_alerts += 1
                ts_human = datetime.now().strftime("%H:%M:%S")
                msg = f"{len(hotspots_now)} hotspot(s), {pct_now:.0f}% dense"
                with self.lock:
                    self.alert_log.append(f"{ts_human} — {msg}")
                    if len(self.alert_log) > 5:
                        self.alert_log.pop(0)
                self._save_snapshot(frame, msg, self.crowd_alerts)
                print(f"[CROWD ALERT] {msg} @ frame {self.frame_count}")
        else:
            self._alert_active = False

        if self.frame_count % 30 == 1:
            res = self.monitor.get_latest()
            elapsed = time.time() - self.start_time
            npu_pct = (round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
                       if elapsed > 0 else 0.0)
            print(f"[{self.frame_count}] det:{len(rects)} trk:{len(tracked_boxes)} "
                  f"level:{level_now.upper()} hotspots:{len(hotspots_now)} "
                  f"fps:{self.fps:.1f} inf:{inf_ms:.1f}ms "
                  f"| CPU:{res['cpu_percent']}% NPU:{npu_pct}% "
                  f"GPU:{res['gpu_percent']}% MEM:{res['memory_used_mb']}MB")

        return Gst.FlowReturn.OK

    # ------------------------------------------------------------------
    def _save_snapshot(self, frame, label, uid):
        try:
            ts = datetime.now()
            ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")
            ts_human = ts.strftime("%Y-%m-%d %H:%M:%S")
            snap = frame.copy()
            cv2.rectangle(snap, (0, 0), (snap.shape[1], 40), (0, 0, 200), -1)
            cv2.putText(snap, f"CROWD ALERT | {label}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            fname = f"crowd_{uid}_{ts_str}.jpg"

            def _write():
                cv2.imwrite(os.path.join(self.snapshots_dir, fname),
                            cv2.cvtColor(snap, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            threading.Thread(target=_write, daemon=True).start()

            log_path = os.path.join(self.snapshots_dir, "crowd_log.csv")
            write_header = not os.path.exists(log_path)
            with open(log_path, "a") as f:
                if write_header:
                    f.write("timestamp,alert_id,frame,label,file\n")
                f.write(f"{ts_human},{uid},{self.frame_count},{label},{fname}\n")
            print(f"[SAVED] {ts_human} | alert{uid} | frame:{self.frame_count}")
        except Exception as e:
            print(f"[ERROR] Snapshot: {e}")

    # ------------------------------------------------------------------
    def _draw_overlay(self, overlay, ctx, ts, dur):
        """
        Cairo vector drawing directly into the hardware video path —
        replaces crowd_density.py's numpy blendLinear heatmap trick and
        cv2.rectangle/putText calls entirely.
        """
        sx = WIDTH / self.ml_input_w
        sy = HEIGHT / self.ml_input_h

        with self.lock:
            tracked_tracks = list(self.tracked_tracks)
            tracked_rects = list(self.tracked_rects)
            density_grid = self.density_grid
            threshold = self.threshold
            hotspot_regions = list(self.hotspot_regions)
            crowd_pct = self.crowd_pct
            level = self.current_level
            alert_log = list(self.alert_log)

        cell_w = self.ml_input_w / max(1, self.grid_cols)
        cell_h = self.ml_input_h / max(1, self.grid_rows)

        # ── Heatmap grid cells (replaces the blendLinear half-res trick) ──
        if density_grid is not None:
            std_d = float(np.std(density_grid)) or 0.01
            for r in range(density_grid.shape[0]):
                for c in range(density_grid.shape[1]):
                    val = float(density_grid[r, c])
                    if val < 0.03:
                        continue
                    if val >= threshold:
                        ratio = float(np.clip((val - threshold) / max(0.01, std_d), 0.0, 1.0))
                        color = (1.0, 165.0 / 255.0 * (1 - ratio), 0.0)
                        alpha = 0.25 + 0.15 * ratio
                    elif val >= threshold * 0.6:
                        color = (0.0, 220.0 / 255.0, 1.0)
                        alpha = 0.12
                    else:
                        color = (0.0, 1.0, 100.0 / 255.0)
                        alpha = 0.08
                    ctx.set_source_rgba(*color, alpha)
                    ctx.rectangle(c * cell_w * sx, r * cell_h * sy, cell_w * sx, cell_h * sy)
                    ctx.fill()

        # ── Hotspot region boxes (orange) ──────────────────────────────
        ctx.set_line_width(3)
        for region in hotspot_regions:
            min_r = min(cc[0] for cc in region); max_r = max(cc[0] for cc in region)
            min_c = min(cc[1] for cc in region); max_c = max(cc[1] for cc in region)
            rx1, ry1 = min_c * cell_w * sx, min_r * cell_h * sy
            rx2, ry2 = (max_c + 1) * cell_w * sx, (max_r + 1) * cell_h * sy
            avg_d = (float(np.mean([density_grid[r, c] for r, c in region]))
                     if density_grid is not None else 0.0)
            ctx.set_source_rgba(1.0, 165 / 255.0, 0.0, 0.9)
            ctx.rectangle(rx1, ry1, rx2 - rx1, ry2 - ry1)
            ctx.stroke()
            label = f"Crowd ({len(region)} cells, {avg_d:.0%})"
            lw = len(label) * 9 + 8
            ctx.set_source_rgba(1.0, 165 / 255.0, 0.0, 0.9)
            ctx.rectangle(rx1, max(0, ry1 - 22), lw, 20)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_font_size(14)
            ctx.move_to(rx1 + 4, max(15, ry1 - 6))
            ctx.show_text(label)

        # ── Person boxes (red) with track ID labels ──────────────────────
        ctx.set_line_width(2)
        for tid, bbox in tracked_tracks:
            x1, y1, x2, y2 = bbox
            bx, by = x1 * sx, y1 * sy
            bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
            ctx.set_source_rgb(1, 0, 0)
            ctx.rectangle(bx, by, bw, bh)
            ctx.stroke()

            label = f"ID{tid}"
            lw = len(label) * 9 + 8
            ctx.set_source_rgba(0, 0, 0, 0.7)
            ctx.rectangle(bx, max(0, by - 20), lw, 18)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_font_size(13)
            ctx.move_to(bx + 4, max(13, by - 6))
            ctx.show_text(label)

        # ── Header bar ──────────────────────────────────────────────────
        ctx.set_source_rgba(0, 0, 0, 0.7)
        ctx.rectangle(0, 0, 560, 95)
        ctx.fill()

        src = "CAM" if self.is_camera else "VIDEO"
        mode = "RTSP" if self.rtsp_mode else "DISPLAY"
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_source_rgb(0, 1, 0)
        ctx.set_font_size(18)
        ctx.move_to(10, 25)
        ctx.show_text(f"{src}|{mode}  Frame:{self.frame_count}  "
                       f"People:{len(tracked_rects)}  Alerts:{self.crowd_alerts}")
        ctx.set_source_rgb(0, 1, 1)
        ctx.set_font_size(16)
        ctx.move_to(10, 48)
        ctx.show_text(f"FPS: {self.fps:.1f}")
        sc_color = ((1, 0, 0) if level == 'high' else
                    (1, 165 / 255.0, 0) if level == 'moderate' else (0, 1, 0))
        ctx.set_source_rgb(*sc_color)
        ctx.move_to(10, 68)
        ctx.show_text(f"Density: {level.upper()} {self.calib.last_peak_density:.1f}/m2 "
                       f"| Hotspots:{len(hotspot_regions)} | Calib:{self.calib.status()}")

        res = self.monitor.get_latest()
        elapsed = time.time() - self.start_time
        npu_disp = (round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
                    if elapsed > 0 else 0.0)
        ctx.set_source_rgb(0.6, 1.0, 0.6)
        ctx.set_font_size(14)
        ctx.move_to(10, 88)
        ctx.show_text(f"CPU:{res['cpu_percent']}%  NPU:{npu_disp}%  "
                       f"GPU:{res['gpu_percent']}%  MEM:{res['memory_used_mb']:.0f}MB")

        # ── Alert banner ────────────────────────────────────────────────
        if level == 'high':
            ctx.set_source_rgba(0.9, 0, 0, 0.85)
            ctx.rectangle(0, 0, WIDTH, 40)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_font_size(18)
            ctx.move_to(10, 28)
            ctx.show_text(f"CROWD ALERT: {len(hotspot_regions)} hotspot(s), {crowd_pct:.0f}% dense")

        # ── Alert log — bottom-left ────────────────────────────────────
        if alert_log:
            log_h = len(alert_log) * 28 + 10
            ctx.set_source_rgba(0, 0, 0, 0.7)
            ctx.rectangle(0, HEIGHT - log_h, 480, log_h)
            ctx.fill()
            for i, entry in enumerate(alert_log):
                ctx.set_source_rgb(1, 0.6, 0.2)
                ctx.set_font_size(15)
                ctx.move_to(10, HEIGHT - (len(alert_log) - i) * 28 + 20)
                ctx.show_text(f"! {entry}")

    # ------------------------------------------------------------------
    def _print_summary(self):
        if self._summary_printed:
            return
        self._summary_printed = True
        self.monitor.stop()
        res = self.monitor.get_results()
        elapsed = time.time() - self.start_time
        npu_percent = res.get('npu_percent')
        avg_inf_ms = (self.total_npu_invoke_ms / self.invoke_count if self.invoke_count else 0.0)
        if elapsed > 0 and self.invoke_count > 0:
            npu_percent = round((self.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)

        print("\n" + "=" * 50)
        print(f"Frames: {self.frame_count} | Alerts: {self.crowd_alerts}")
        print(f"Saved : {self.snapshots_dir}/")
        print("-" * 50)
        print("System Resources (NPU-only inference):")
        print(f"  CPU   : {res.get('cpu_percent')}%")
        print(f"  NPU   : {npu_percent}%  (invokes:{self.invoke_count}, avg {avg_inf_ms:.1f} ms/inf)")
        print(f"  GPU   : {res.get('gpu_percent')}%")
        print(f"  Memory: {res.get('memory_used_mb')} MB avg | {res.get('peak_memory_mb')} MB peak")
        print("=" * 50)

    # ------------------------------------------------------------------
    def run(self):
        self.loop = GLib.MainLoop()
        print(f"\n[INFO] Input : {'Camera' if self.is_camera else 'Video'} — {self.video_src}")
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
    p.add_argument('-m', '--model', required=True)
    p.add_argument('-v', '--video', default=CAMERA)
    p.add_argument('-o', '--output', default=None)
    p.add_argument('-r', '--rtsp', action='store_true')
    p.add_argument('--grid-rows', type=int, default=CROWD_GRID_ROWS)
    p.add_argument('--grid-cols', type=int, default=CROWD_GRID_COLS)
    p.add_argument('--min-hotspot', type=int, default=CROWD_MIN_HOTSPOT_CELLS)
    p.add_argument('--density-moderate', type=float, default=DENSITY_MODERATE)
    p.add_argument('--density-high', type=float, default=DENSITY_HIGH)
    p.add_argument('--neighbor-radius', type=float, default=CROWD_NEIGHBOR_RADIUS_M)
    a = p.parse_args()

    Gst.init(None)
    os.environ["XDG_RUNTIME_DIR"] = "/run/user/0"
    CrowdDensityDetector(
        a.model, a.video, a.output, a.rtsp,
        grid_rows=a.grid_rows, grid_cols=a.grid_cols, min_hotspot=a.min_hotspot,
        density_moderate=a.density_moderate, density_high=a.density_high,
        neighbor_radius=a.neighbor_radius,
    ).run()
