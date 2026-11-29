"""Stage B: for each delivery window, pose -> bowler -> elbow angles (2-D RTMPose and 3-D MediaPipe).
Results are cached per video (local + bucket), so a restarted run continues with the next video."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .biomech import COCO, MP, analyse
from .pose import pick_bowler, track

log = logging.getLogger(__name__)


def _key(video, windows, cfg):
    s = json.dumps(dict(w=windows, m=cfg.pose_mode, mp=cfg.use_mediapipe_3d, mm=cfg.mediapipe_model, p=cfg.pad_s,
                        n=cfg.max_persons), sort_keys=True)
    return f"pose/{video}-{hashlib.sha1(s.encode()).hexdigest()[:8]}.pkl"


def _finish(frames, imgs, runner, ann_boxes, t0, fps):
    T = len(frames)
    tracks = track(frames)
    heur, ann = pick_bowler(tracks, T, {t - t0: b for t, b in ann_boxes.items()} if ann_boxes else None)
    chosen = ann if ann is not None else heur
    kp = np.full((T, 17, 2), np.nan, np.float32)
    sc = np.zeros((T, 17), np.float32)
    w3 = np.full((T, 33, 3), np.nan, np.float32)
    v3 = np.zeros((T, 33), np.float32)
    if chosen is not None:
        tr = tracks[chosen]
        for t, (box, k, s) in tr.items():
            kp[t], sc[t] = k, s
        br = analyse(kp, sc, COCO, fps, None, 5, 15.0, 0.3)["br"]        # 3-D only around the release (saves time)
        lo, hi = (br - int(1.0 * fps), br + int(0.3 * fps)) if br >= 0 else (0, T)
        for t, (box, k, s) in tr.items():
            if lo <= t <= hi:
                w3[t], v3[t] = runner.world(imgs[t], box)
    return dict(kp2d=kp, sc2d=sc, w3d=w3, vis3d=v3, n_tracks=len(tracks),
                bowler_by="annotation" if ann is not None else ("heuristic" if heur is not None else "none"),
                heuristic_agrees=(heur == ann) if ann is not None else None)


def process_video(cfg, video, path, windows, fps, runner, ann_boxes=None):
    """windows: list of [start, end] frames. -> list of delivery dicts with landmark arrays."""
    import cv2
    pad = int(round(cfg.pad_s * fps))
    wins = sorted([max(0, s - pad), e + pad, s, e] for s, e in windows)
    res, cur, frames, imgs = [], 0, [], []
    cap = cv2.VideoCapture(str(path))
    t = 0
    while cur < len(wins):
        a, b, s, e = wins[cur]
        if t < a:
            if not cap.grab():
                break
            t += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        if t <= b:
            frames.append(runner.frame(img))
            imgs.append(img)
        t += 1
        if t > b:
            d = _finish(frames, imgs, runner, {k: v for k, v in (ann_boxes or {}).items() if a <= k <= b}, a, fps)
            d.update(video=video, start=s, end=e, first_frame=a, fps=fps)
            res.append(d)
            frames, imgs = [], []
            cur += 1
            while cur < len(wins) and wins[cur][0] < t:       # overlapping windows: re-read is not possible -> clip
                wins[cur][0] = t
                if wins[cur][0] > wins[cur][1]:
                    cur += 1
    if frames:
        a, b, s, e = wins[cur]
        d = _finish(frames, imgs, runner, {}, a, fps)
        d.update(video=video, start=s, end=e, first_frame=a, fps=fps)
        res.append(d)
    cap.release()
    return res


def deliveries(cfg, plan: pd.DataFrame, out: Path, store, runner_fn, ann_boxes: dict):
    """plan rows: video, path, split, fps, windows (list), source. -> list of delivery dicts (all videos)."""
    allres = []
    for r in plan.itertuples(index=False):
        key = _key(r.video, r.windows, cfg)
        f = out / key
        if not f.exists() and store is not None:
            store.get(key, f)
        if f.exists():
            res = pickle.loads(f.read_bytes())
        else:
            log.info("pose: %s (%d windows)", r.video, len(r.windows))
            res = process_video(cfg, r.video, r.path, r.windows, r.fps, runner_fn(), ann_boxes.get(r.video))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
            if store is not None:
                store.put(f, key)
        for d in res:
            d.update(split=r.split, window_source=r.source)
        allres.extend(res)
    return allres


def measure(dels, cfg, release_gt: dict | None = None) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dels):
        r2 = analyse(d["kp2d"], d["sc2d"], COCO, d["fps"], None, cfg.smooth_frames, cfg.icc_limit_deg, 0.3)
        has3 = np.isfinite(d["w3d"]).all(-1).any(-1).sum() >= 8
        r3 = analyse(d["w3d"], d["vis3d"], MP, d["fps"], r2["arm"], cfg.smooth_frames, cfg.icc_limit_deg,
                     cfg.min_visibility) if has3 else None
        prim = r3 if (r3 is not None and r3["reliable"]) else r2
        row = dict(id=i, video=d["video"], split=d["split"], window_source=d["window_source"], start=d["start"],
                   end=d["end"], fps=round(d["fps"], 2), bowler_by=d["bowler_by"], heuristic_agrees=d["heuristic_agrees"],
                   arm=r2["arm"], br_frame=d["first_frame"] + prim["br"] if prim["br"] >= 0 else -1,
                   phase_frames=prim["phase_frames"], ext_2d=r2["extension_deg"],
                   ext_3d=r3["extension_deg"] if r3 else np.nan, extension_deg=prim["extension_deg"],
                   method="3d" if prim is r3 else "2d", reliable=prim["reliable"], flex_uah=prim["flex_uah"],
                   flex_max=prim["flex_max"], flex_br=prim["flex_br"], visibility=prim["mean_arm_visibility"],
                   note=prim["note"])
        if release_gt and (d["video"], d["start"]) in release_gt and row["br_frame"] >= 0:
            row["release_error_frames"] = row["br_frame"] - release_gt[(d["video"], d["start"])]
        row["above_limit"] = bool(row["reliable"] and np.isfinite(row["extension_deg"]) and
                                  row["extension_deg"] > cfg.icc_limit_deg)
        rows.append(row)
    return pd.DataFrame(rows)
