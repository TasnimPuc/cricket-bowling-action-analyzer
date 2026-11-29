"""Temporal bowling-window detector on top of frozen per-frame CNN features (TCN + BiGRU), the official
Panoptic-Quality metric, post-processing tuned on validation videos, and a per-frame logistic baseline."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import segments

log = logging.getLogger(__name__)


class WindowNet(nn.Module):
    def __init__(self, d_in, hidden=192, p_drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(p_drop), nn.Linear(d_in, hidden), nn.GELU())
        self.tcn = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in self.tcn])
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                                  # x [B,T,D] -> logits [B,T]
        h = self.inp(x)
        z = h.transpose(1, 2)
        for conv, bn in zip(self.tcn, self.norms):
            z = z + torch.nn.functional.gelu(bn(conv(z)))
        h, _ = self.gru(z.transpose(1, 2))
        return self.out(h).squeeze(-1)


# ------------------------------------------------------------------ metric
def pq(pred_segs, gt_segs, thr=0.5):
    """Panoptic quality for 1-D segments (official challenge metric). -> dict(pq, sq, rq, tp, fp, fn)."""
    def iou(a, b):
        i = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
        return i / ((a[1] - a[0] + 1) + (b[1] - b[0] + 1) - i)
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred_segs) for j, g in enumerate(gt_segs)), reverse=True)
    used_p, used_g, ious = set(), set(), []
    for v, i, j in pairs:
        if v <= thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); ious.append(v)
    tp, fp, fn = len(ious), len(pred_segs) - len(ious), len(gt_segs) - len(ious)
    sq = float(np.mean(ious)) if ious else 0.0
    rq = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) else 1.0
    return dict(pq=sq * rq, sq=sq, rq=rq, tp=tp, fp=fp, fn=fn)


def pq_sum(rows):
    """Aggregate over videos (sum TP/FP/FN, IoU-weighted SQ)."""
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    sq = sum(r["sq"] * r["tp"] for r in rows) / max(tp, 1)
    rq = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) else 1.0
    return dict(pq=sq * rq, sq=sq, rq=rq, tp=tp, fp=fp, fn=fn)


def to_frames(p_strided, n_frames, stride):
    return np.repeat(p_strided, stride)[:n_frames]


def post(prob_frames, fps, thr, min_len_s, gap_s):
    return segments(prob_frames >= thr, merge_gap=int(round(gap_s * fps)), min_len=int(round(min_len_s * fps)))


def tune(probs: dict, labels: dict, fps: dict, cfg):
    """Grid search threshold / min length / merge gap for PQ on the validation videos."""
    best = None
    for t in cfg.thresholds:
        for ml in cfg.min_len_s:
            for g in cfg.merge_gap_s:
                r = pq_sum([pq(post(probs[v], fps[v], t, ml, g), segments(labels[v], merge_gap=2)) for v in probs])
                if best is None or r["pq"] > best[0]["pq"]:
                    best = (r, dict(threshold=t, min_len_s=ml, merge_gap_s=g))
    return best[1], best[0]


# ------------------------------------------------------------------ training
def _ck(cfg, n_videos, d):
    s = json.dumps(dict(b=cfg.backbone, s=cfg.frame_stride, i=cfg.img_size, h=cfg.hidden, L=cfg.seq_len, lr=cfg.lr,
                        bs=cfg.batch_size, w=cfg.windows_per_epoch, seed=cfg.seed, n=n_videos, d=int(d)), sort_keys=True)
    return f"ckpt/{cfg.run_name}-{hashlib.sha1(s.encode()).hexdigest()[:8]}/last.pt"


def _windows(feats, labs, names, L, n, rng, pos_frac=0.6):
    """Random windows, `pos_frac` of them centred near a bowling action (actions are rare)."""
    xs, ys = [], []
    for _ in range(n):
        v = names[rng.integers(len(names))]
        f, y = feats[v], labs[v]
        T = len(f)
        pos = np.flatnonzero(y)
        if len(pos) and rng.random() < pos_frac:
            c = pos[rng.integers(len(pos))] + rng.integers(-L // 3, L // 3 + 1)
            s = int(np.clip(c - L // 2, 0, max(T - L, 0)))
        else:
            s = int(rng.integers(0, max(T - L, 0) + 1))
        a, b = f[s:s + L], y[s:s + L]
        if len(a) < L:
            a = np.pad(a, ((0, L - len(a)), (0, 0)))
            b = np.pad(b, (0, L - len(b)), constant_values=-1)
        xs.append(a); ys.append(b)
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


@torch.no_grad()
def infer(model, f, device, chunk=4096, ctx=128):
    """Full-video probabilities (strided), processed in overlapping chunks."""
    model.eval()
    T = len(f)
    out = np.zeros(T, np.float32)
    for s in range(0, T, chunk):
        a, b = max(0, s - ctx), min(T, s + chunk + ctx)
        x = torch.as_tensor(f[a:b].astype(np.float32), device=device)[None]
        p = torch.sigmoid(model(x))[0].cpu().numpy()
        out[s:min(T, s + chunk)] = p[s - a:s - a + min(chunk, T - s)]
    return out


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, feats: dict, labs: dict, train_v, val_v, val_frames: dict, fps: dict, out_dir: Path, store=None,
          device=None):
    """labs: strided labels. val_frames: full-frame labels for PQ. Best epoch = validation PQ (default post-proc)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    d = next(iter(feats.values())).shape[1]
    model = WindowNet(d, cfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    pos = np.mean([labs[v].mean() for v in train_v])
    pos_w = torch.tensor(min(10.0, (1 - pos) / max(pos, 1e-3)) * 0.4, device=device)
    key = _ck(cfg, len(train_v), d)
    local = out_dir / "last.pt"
    ep0, hist, best = 0, [], {"pq": -1.0, "epoch": 0, "state_dict": None}
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: detector checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optim"])
        ep0, hist, best = ck["epoch"], ck["history"], ck["best"]
        rng.bit_generator.state = ck["rng"]
        log.info("loaded checkpoint: %d of %d epochs already done", ep0, cfg.epochs)
    for h in hist:
        h["source"] = "checkpoint"
    steps = -(-cfg.windows_per_epoch // cfg.batch_size)
    for ep in range(ep0 + 1, cfg.epochs + 1):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = cfg.lr * 0.5 * (1 + np.cos(np.pi * (ep - 1) / cfg.epochs))
        model.train()
        X, Y = _windows(feats, labs, train_v, cfg.seq_len, cfg.windows_per_epoch, rng)
        tl = 0.0
        for b in range(steps):
            x = torch.as_tensor(X[b * cfg.batch_size:(b + 1) * cfg.batch_size], device=device)
            y = torch.as_tensor(Y[b * cfg.batch_size:(b + 1) * cfg.batch_size], device=device)
            x = x + 0.05 * torch.randn_like(x) * x.std()
            logit = model(x)
            m = (y >= 0).float()
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y.clamp(min=0), pos_weight=pos_w,
                                                                   reduction="none") * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        probs = {v: to_frames(infer(model, feats[v], device), len(val_frames[v]), cfg.frame_stride) for v in val_v}
        r = pq_sum([pq(post(probs[v], fps[v], 0.5, 1.0, 0.5), segments(val_frames[v], merge_gap=2)) for v in val_v])
        fr = np.concatenate([probs[v] >= .5 for v in val_v]), np.concatenate([val_frames[v] for v in val_v])
        f1 = 2 * (fr[0] & (fr[1] == 1)).sum() / max(fr[0].sum() + (fr[1] == 1).sum(), 1)
        row = dict(epoch=ep, train_loss=tl / steps, val_pq=r["pq"], val_frame_f1=float(f1), val_tp=r["tp"],
                   val_fp=r["fp"], val_fn=r["fn"], sec=round(time.time() - t0, 1), source="this session")
        hist.append(row)
        if r["pq"] > best["pq"] or (r["pq"] == best["pq"] and best["state_dict"] is None):
            best = {"pq": r["pq"], "epoch": ep, "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        log.info("epoch %d/%d loss %.4f val PQ %.3f frame-F1 %.3f (best %.3f @ %d) %.1fs", ep, cfg.epochs,
                 row["train_loss"], r["pq"], f1, best["pq"], best["epoch"], row["sec"])
        _save(local, dict(epoch=ep, state_dict=model.state_dict(), optim=opt.state_dict(), history=hist, best=best,
                          rng=rng.bit_generator.state))
        if store is not None:
            store.put(local, key)
    h = pd.DataFrame(hist)
    if len(h):
        h["best"] = np.where(h.epoch == best["epoch"], "★", "")
    h.to_csv(out_dir / "history.csv", index=False)
    if best["state_dict"] is not None:
        model.load_state_dict(best["state_dict"])
        log.info("best epoch reloaded: %d (val PQ %.3f)", best["epoch"], best["pq"])
    return model.eval(), best["epoch"]


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})


def baseline(feats, labs, train_v):
    """Per-frame logistic regression on PCA-reduced features (no temporal context)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([feats[v] for v in train_v]).astype(np.float32)
    y = np.concatenate([labs[v] for v in train_v])
    if len(X) > 60000:
        i = np.random.default_rng(0).choice(len(X), 60000, replace=False)
        X, y = X[i], y[i]
    clf = make_pipeline(StandardScaler(), PCA(min(64, X.shape[1], len(X) - 1), random_state=0),
                        LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
    clf.fit(X, y)
    return lambda f: clf.predict_proba(f.astype(np.float32))[:, 1]
