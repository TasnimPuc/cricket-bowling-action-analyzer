"""DeepSportradar cricket bowl-release dataset: 40 broadcast clips (~2 overs each). Annotations (JSON per video)
mark the frames of each bowling action ("is bowling" / "bowl release") under "event" and player boxes with roles
under "person". Official splits: 18 train, 8 test, 14 challenge (labels hidden). Licence CC BY-NC-ND 4.0
(research only) -> only aggregate numbers and skeleton plots leave this pipeline, never frames."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRAIN = {"20221001_4139131_2overs", "20221119_4139084_2overs", "20221203_4139091_2overs", "20221203_4142743_2overs",
         "20221203_4139088_2overs", "20221203_4139162_2overs", "20221203_4139164_2overs", "20221105_4142385_2overs",
         "20221203_4143496_2overs", "20221112_4142388_2overs", "20221203_4142744_2overs", "20221203_4139090_2overs",
         "20221112_4139153_2overs", "20220327_3916886_2overs", "20221126_4155987_2overs", "20221112_4142735_2overs",
         "20221112_4155986_2overs", "20221001_4139132_2overs"}
TEST = {"20221126_4139157_2overs", "20221126_4139156_2overs", "20221203_4142396_2overs", "20221105_4139079_2overs",
        "20221203_4139160_2overs", "20221203_4156185_2overs", "20221112_4142385_2overs", "20221001_4139134_2overs"}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def find_root(cfg) -> Path:
    for d in cfg.local_dirs:
        d = Path(d)
        if d.exists() and any(p.suffix.lower() in VIDEO_EXT for p in d.rglob("*")):
            return d
    import kagglehub
    return Path(kagglehub.dataset_download(cfg.kaggle_dataset))


def catalogue(root: Path) -> pd.DataFrame:
    vids = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in VIDEO_EXT:
            vids.setdefault(p.stem, p)
    anns = {p.stem: p for p in Path(root).rglob("*.json")}
    rows = []
    for v, p in sorted(vids.items()):
        split = "train" if v in TRAIN else "test" if v in TEST else "challenge"
        a = anns.get(v)
        if split != "challenge" and a is None:
            split = "challenge"                          # unlabelled -> inference only
        rows.append(dict(video=v, path=str(p), ann=str(a) if a is not None else "", split=split))
    df = pd.DataFrame(rows)
    log.info("videos: %s", df.split.value_counts().to_dict() if len(df) else {})
    return df


def _texts(x):
    if isinstance(x, str):
        yield x.lower()
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _texts(k)
            yield from _texts(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _texts(v)


def _boxes(x):
    """(box, role-text) pairs found anywhere in a person record."""
    if isinstance(x, dict):
        box = next((x[k] for k in ("bbox", "box", "bb", "xyxy", "rect") if k in x), None)
        if box is not None and len(box) == 4:
            yield [float(v) for v in box], " ".join(_texts({k: v for k, v in x.items() if k not in ("bbox", "box")}))
        for v in x.values():
            if isinstance(v, (dict, list)):
                yield from _boxes(v)
    elif isinstance(x, list):
        if len(x) == 4 and all(isinstance(v, (int, float)) for v in x):
            yield [float(v) for v in x], ""
        else:
            for v in x:
                yield from _boxes(v)


def read_annotation(path, n_frames: int):
    """-> frame labels [n] (1 = bowling action), release flags [n], bowler boxes {frame: xyxy}."""
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    lab = np.zeros(n_frames, np.int8)
    rel = np.zeros(n_frames, np.int8)
    for k, v in (a.get("event") or {}).items():
        try:
            f = int(k)
        except (TypeError, ValueError):
            continue
        if 0 <= f < n_frames:
            lab[f] = 1
            if any("release" in t for t in _texts(v)):
                rel[f] = 1
    bowler = {}
    for k, v in (a.get("person") or {}).items():
        try:
            f = int(k)
        except (TypeError, ValueError):
            continue
        for box, role in _boxes(v):
            if "bowl" in role:
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:                  # xywh -> xyxy
                    x2, y2 = x1 + x2, y1 + y2
                bowler[f] = [x1, y1, x2, y2]
    return lab, rel, bowler


def segments(mask, merge_gap: int = 0, min_len: int = 1):
    """Binary per-frame mask -> list of [start, end] (inclusive), gaps <= merge_gap merged, short ones dropped."""
    m = np.asarray(mask).astype(bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    out = [[int(s[0]), int(e[0])]]
    for a, b in zip(s[1:], e[1:]):
        if a - out[-1][1] - 1 <= merge_gap:
            out[-1][1] = int(b)
        else:
            out.append([int(a), int(b)])
    return [x for x in out if x[1] - x[0] + 1 >= min_len]


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return dict(frames=n, fps=fps if 1 < fps < 400 else 25.0, width=w, height=h)
