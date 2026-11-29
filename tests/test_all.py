"""Synthetic broadcast videos (frame index encoded as pixel blocks, a bright 'bowler' square during each
delivery), synthetic annotations and a mock pose model with a known elbow extension: detector training + resume,
PQ metric, bowler selection, UAH/release detection and the ICC extension."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.biomech import COCO, MP, analyse
from src.config import Config
from src.data import TEST, TRAIN, read_annotation, segments
from src.detector import pq

FPS, N, WINS, WLEN = 25, 520, (100, 300), 40
TR, TE = sorted(TRAIN)[:6], sorted(TEST)[:2]
CHUCK = {TR[0], TE[0]}                                    # these videos bend-and-straighten the elbow by 20°


def arm_pose(tau, chuck, z=False):
    """Skeleton at frame tau of a delivery (COCO-17 order, y down). Right arm bowls."""
    a = np.radians(-90 + 6 * tau)
    phi = np.radians(30 - 20 * np.clip((tau - 15) / 13, 0, 1)) if chuck else np.radians(10)
    k = np.zeros((17, 3))
    sh_r, sh_l = np.array([0.2, 0, 0]), np.array([-0.2, 0, 0])
    el = sh_r + 0.3 * np.array([np.cos(a), -np.sin(a), 0])
    wr = el + 0.28 * np.array([np.cos(a + phi), -np.sin(a + phi), 0])
    k[5], k[6], k[8], k[10] = sh_l, sh_r, el, wr
    k[7], k[9] = sh_l + [0, .3, 0], sh_l + [0, .58, 0]
    k[11], k[12] = [-0.15, 0.55, 0], [0.15, 0.55, 0]
    k[13], k[14], k[15], k[16] = [-.15, 1, 0], [.15, 1, 0], [-.15, 1.4, 0], [.15, 1.4, 0]
    k[0:5] = [0, -0.25, 0]
    return k if z else k[:, :2]


def test_biomech_extension_2d_and_3d():
    T = 40
    for chuck, lo, hi in ((True, 15, 25), (False, -0.1, 3)):
        kp = np.stack([arm_pose(t, chuck) for t in range(T)]) * 200 + 300      # pixels
        r2 = analyse(kp, np.ones((T, 17)), COCO, 25.0)
        assert r2["arm"] == "right" and 10 <= r2["uah"] <= 17 and r2["uah"] < r2["br"]
        assert lo <= r2["extension_deg"] <= hi and r2["reliable"]
        w = np.zeros((T, 33, 3))
        k3 = np.stack([arm_pose(t, chuck, z=True) for t in range(T)])
        for c, m in ((5, 11), (6, 12), (7, 13), (8, 14), (9, 15), (10, 16), (11, 23), (12, 24)):
            w[:, m] = k3[:, c]
        r3 = analyse(w, np.ones((T, 33)), MP, 25.0)
        assert abs(r3["extension_deg"] - r2["extension_deg"]) < 1e-3


def test_pq_and_segments():
    assert segments([0, 1, 1, 0, 1, 0, 0, 1], merge_gap=1) == [[1, 4], [7, 7]]
    r = pq([[0, 9], [50, 59]], [[0, 9], [20, 29]])
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 1 and abs(r["pq"] - 0.5) < 1e-9


def _bits(img, t):
    for b in range(16):
        r, c = divmod(b, 8)
        img[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = 255 if (t >> b) & 1 else 0


def decode_t(img):
    t = 0
    for b in range(16):
        r, c = divmod(b, 8)
        if img[r * 8 + 2:(r + 1) * 8 - 2, c * 8 + 2:(c + 1) * 8 - 2].mean() > 128:
            t |= 1 << b
    return t


def _dataset(root):
    import cv2
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for v in TR + TE + ["20210109_3648673_2overs"]:
        w = cv2.VideoWriter(str(root / f"{v}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 64))
        ev, person = {}, {}
        for t in range(N):
            img = np.full((64, 64, 3), 60, np.uint8)
            img[16:] = rng.integers(40, 90, (48, 64, 3))
            _bits(img, t)
            for s in WINS:
                if s <= t < s + WLEN:
                    img[30:60, 20:44] = 230                       # the delivery is visible on screen
                    ev[str(t)] = "bowl release" if t == s + 28 else "is bowling"
                    if v == TR[1]:
                        person[str(t)] = [{"bbox": [100, 80, 60, 140], "role": "Bowler"}]   # xywh
            w.write(img)
        w.release()
        if v in TR or v in TE:
            (root / f"{v}.json").write_text(json.dumps({"event": ev, "person": person}))
    return root


class MockPose:
    """Two people: a static batsman and a bowler whose right arm follows arm_pose() inside each window."""

    def __init__(self):
        self.video_chuck = None

    def _tau(self, img):
        t = decode_t(img)
        for s in WINS:
            if s - 15 <= t < s + WLEN + 15:
                return t - s
        return None

    def frame(self, img):
        tau = self._tau(img)
        chuck = getattr(self, "chuck", False)
        k = arm_pose(np.clip(tau if tau is not None else 0, 0, WLEN), chuck) * 100 + [130, 120]
        bat = arm_pose(0, False) * 60 + [400, 100]
        boxes = np.array([[90, 80, 170, 280], [370, 70, 430, 200]], np.float32)
        kps = np.stack([k, bat]).astype(np.float32)
        return boxes, kps, np.ones((2, 17), np.float32)

    def world(self, img, box):
        if box[0] > 300:
            return np.full((33, 3), np.nan), np.zeros(33)
        tau = self._tau(img)
        k3 = arm_pose(np.clip(tau if tau is not None else 0, 0, WLEN), getattr(self, "chuck", False), z=True)
        w = np.zeros((33, 3))
        for c, m in ((5, 11), (6, 12), (7, 13), (8, 14), (9, 15), (10, 16), (11, 23), (12, 24)):
            w[m] = k3[c]
        return w, np.ones(33)


def _backbone():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(4), torch.nn.Flatten()).eval()


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "data")], epochs=3, windows_per_epoch=48, batch_size=8,
                seq_len=64, hidden=32, val_videos=1, img_size=32, local_store=str(tmp / "bucket"),
                thresholds=(0.3, 0.5), min_len_s=(0.6,), merge_gap_s=(0.2, 0.5))
    base.update(kw)
    return Config(**base)


def test_annotation_parsing(tmp_path):
    root = _dataset(tmp_path / "data")
    lab, rel, bow = read_annotation(root / f"{TR[1]}.json", N)
    assert segments(lab) == [[100, 139], [300, 339]] and np.flatnonzero(rel).tolist() == [128, 328]
    assert bow[100] == [100, 80, 160, 220]                      # xywh converted to xyxy


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(tmp_path, mode):
    from src.pipeline import run
    root = _dataset(tmp_path / "data")
    cfg = _cfg(tmp_path)
    kw = dict(root=root, pose_runner=MockPose(), backbone_fn=_backbone)
    s = run(cfg, **kw) if mode == "run" else _steps(cfg, **kw)
    o = tmp_path / "o"
    t = pd.read_csv(o / "tables" / "deliveries.csv")
    assert set(t.window_source) <= {"annotated", "detected"}
    t = t[t.window_source == "annotated"]
    assert len(t) == 2 * len(TR + TE) and t.reliable.all()
    assert (t.arm == "right").all() and (t.method == "3d").all()
    assert t.extension_deg.max() < 5                                       # mock bowls legally unless chuck=True
    assert (t.release_error_frames.abs() <= 3).all()
    assert (t[t.bowler_by == "annotation"].heuristic_agrees == True).all()  # noqa: E712
    d = pd.read_csv(o / "tables" / "detector.csv")
    assert set(d.split) == {"validation", "test"}
    assert (o / "model" / "bowl_window_detector.pth").exists() and "Panoptic Quality" in (o / "report" / "REPORT.md").read_text()
    assert list((tmp_path / "bucket").rglob("last.pt")) and list((tmp_path / "bucket").rglob("pose/*.pkl"))


def test_chucker_flagged_and_resume(tmp_path):
    from src.detector import history
    from src.pipeline import run
    root = _dataset(tmp_path / "data")
    m = MockPose(); m.chuck = True
    run(_cfg(tmp_path, epochs=2, analyse=("test",)), root=root, pose_runner=m, backbone_fn=_backbone)
    t = pd.read_csv(tmp_path / "o" / "tables" / "deliveries.csv")
    assert (t.extension_deg > 15).all() and t.above_limit.all()
    run(_cfg(tmp_path, work_dir=str(tmp_path / "o2"), epochs=3, analyse=("test",)), root=root, pose_runner=m,
        backbone_fn=_backbone)
    h = history(tmp_path / "o2" / "ckpt")
    assert list(h.epoch) == [1, 2, 3] and list(h.source) == ["checkpoint", "checkpoint", "this session"]


def _steps(cfg, **kw):
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    return exec_steps(root / "src" / "pipeline.py", cfg, **kw)["result"]
