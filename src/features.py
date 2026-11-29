"""Per-frame image features from a frozen ImageNet CNN (every `frame_stride`-th frame), cached per video
locally and in the bucket so a restarted session never decodes a video twice."""
from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def backbone(name: str, device, weights=True):
    import torch
    import torchvision
    fn = getattr(torchvision.models, name)
    m = fn(weights="DEFAULT" if weights else None)
    for attr in ("classifier", "fc", "head", "heads"):
        if hasattr(m, attr):
            setattr(m, attr, torch.nn.Identity())
            break
    m = m.to(device).eval()
    return m.half() if device.type == "cuda" else m


def _frames(path, stride, size, q, stop):
    import cv2
    cap = cv2.VideoCapture(str(path))
    i = 0
    while not stop.is_set():
        if i % stride:
            if not cap.grab():
                break
        else:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            q.put((i, f))
        i += 1
    cap.release()
    q.put(None)


def extract(path, n_frames, model, device, stride=2, size=224, batch=128) -> np.ndarray:
    import torch
    n_out = -(-n_frames // stride)
    q, stop = queue.Queue(maxsize=batch * 4), threading.Event()
    th = threading.Thread(target=_frames, args=(path, stride, size, q, stop), daemon=True)
    th.start()
    feats, buf = [], []

    def flush():
        x = (np.stack(buf).astype(np.float32) / 255 - MEAN) / STD
        t = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device)
        with torch.no_grad():
            t = t.half() if device.type == "cuda" else t
            feats.append(model(t).float().cpu().numpy().astype(np.float16))
        buf.clear()
    while True:
        item = q.get()
        if item is None:
            break
        buf.append(item[1])
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    stop.set()
    f = np.concatenate(feats) if feats else np.zeros((0, 1), np.float16)
    if len(f) < n_out:                                    # frame count in the header can be a little off
        f = np.concatenate([f, np.repeat(f[-1:], n_out - len(f), 0)]) if len(f) else np.zeros((n_out, 1), np.float16)
    return f[:n_out]


def features_for(cfg, video, path, n_frames, out: Path, store, model_fn, device) -> np.ndarray:
    name = f"{video}_{cfg.backbone}_s{cfg.frame_stride}_{cfg.img_size}.npy"
    f = out / "features" / name
    if not f.exists() and store is not None and store.get(f"features/{name}", f):
        log.info("features of %s restored from bucket", video)
    if f.exists():
        return np.load(f)
    x = extract(path, n_frames, model_fn(), device, cfg.frame_stride, cfg.img_size)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    if store is not None:
        store.put(f, f"features/{name}")
    return x
