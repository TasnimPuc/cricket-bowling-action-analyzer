"""Pose inside delivery windows: YOLOX person boxes + RTMPose COCO-17 keypoints (rtmlib, ONNX Runtime),
a greedy IoU tracker, bowler selection, and MediaPipe world landmarks (metric 3-D) on the bowler crop."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)
MP_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{m}/float16/latest/pose_landmarker_{m}.task"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class PoseRunner:
    def __init__(self, cfg, device="cuda"):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()                       # use the CUDA/cuDNN libraries that ship with torch
            except Exception:
                pass
        dev = "cuda" if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        from rtmlib import Body
        body = Body(mode=cfg.pose_mode, backend="onnxruntime", device=dev)
        self.det, self.pose = body.det_model, body.pose_model
        self.max_persons = cfg.max_persons
        self.mp = None
        if cfg.use_mediapipe_3d:
            try:
                self.mp = self._mediapipe(cfg.mediapipe_model)
            except Exception as e:
                log.warning("MediaPipe unavailable (%s: %s) -> 2-D angles only", type(e).__name__, str(e)[:120])
        log.info("pose: rtmlib %s on %s, MediaPipe 3-D %s", cfg.pose_mode, dev, "on" if self.mp else "off")

    @staticmethod
    def _mediapipe(model):
        import urllib.request
        from pathlib import Path

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        f = Path(f"/tmp/pose_landmarker_{model}.task")
        if not f.exists():
            urllib.request.urlretrieve(MP_URL.format(m=model), f)
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(f)),
                                            running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                            min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)
        return mp, vision.PoseLandmarker.create_from_options(opts)

    def frame(self, img):
        boxes = np.asarray(self.det(img), np.float32).reshape(-1, 4)
        if len(boxes) > self.max_persons:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-area)[:self.max_persons]]
        if not len(boxes):
            return boxes, np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
        kp, sc = self.pose(img, bboxes=boxes.tolist())
        return boxes, np.asarray(kp, np.float32)[:, :17], np.asarray(sc, np.float32)[:, :17]

    def world(self, img, box, pad=0.25):
        """MediaPipe on a padded crop -> world landmarks [33,3] (m) and visibility [33] (nan if no pose)."""
        nan = np.full((33, 3), np.nan, np.float32), np.zeros(33, np.float32)
        if self.mp is None:
            return nan
        mp, lm = self.mp
        H, W = img.shape[:2]
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        x1, y1 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h))
        x2, y2 = int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
        crop = np.ascontiguousarray(img[y1:y2, x1:x2, ::-1])
        if crop.size == 0:
            return nan
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        if not r.pose_world_landmarks:
            return nan
        p = r.pose_world_landmarks[0]
        return (np.array([[q.x, q.y, q.z] for q in p], np.float32),
                np.array([getattr(q, "visibility", 1.0) or 0.0 for q in p], np.float32))


def track(frames):
    """frames: list of (boxes, kps, scores) -> list of tracks {t: (box, kp, sc)} (greedy IoU, max 5-frame gap)."""
    tracks, last = [], []
    for t, (boxes, kps, scs) in enumerate(frames):
        used = set()
        for tr in sorted(range(len(tracks)), key=lambda i: -len(tracks[i])):
            if t - last[tr] > 5:
                continue
            pb = tracks[tr][last[tr]][0]
            best, bi = 0.3, -1
            for j, b in enumerate(boxes):
                if j not in used:
                    v = iou(pb, b)
                    if v > best:
                        best, bi = v, j
            if bi >= 0:
                tracks[tr][t] = (boxes[bi], kps[bi], scs[bi])
                last[tr] = t
                used.add(bi)
        for j, b in enumerate(boxes):
            if j not in used:
                tracks.append({t: (b, kps[j], scs[j])})
                last.append(t)
    return tracks


def arm_activity(tr, T):
    """How much a track looks like a bowler: wrist height above the head of either arm (torso units)."""
    from .biomech import COCO, wrist_height
    if len(tr) < 0.3 * T:
        return -np.inf
    kp = np.full((T, 17, 2), np.nan, np.float32)
    for t, (_, k, s) in tr.items():
        kp[t] = np.where((s >= 0.3)[:, None], k, np.nan)
    h = np.fmax(wrist_height(kp, COCO, "left"), wrist_height(kp, COCO, "right"))
    return float(np.nanmax(h)) if np.isfinite(h).any() else -np.inf


def pick_bowler(tracks, T, ann_boxes=None):
    """-> (index of the bowler track by heuristic, index matching the annotated bowler boxes or None)."""
    acts = [arm_activity(tr, T) for tr in tracks]
    heur = int(np.argmax(acts)) if tracks and np.isfinite(max(acts)) else None
    ann = None
    if ann_boxes:
        sc = []
        for tr in tracks:
            v = [iou(tr[t][0], ann_boxes[t]) for t in tr if t in ann_boxes]
            sc.append(np.mean(v) if v else 0.0)
        if sc and max(sc) >= 0.3:
            ann = int(np.argmax(sc))
    return heur, ann
