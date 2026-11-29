from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .biomech import COCO, MP, analyse


def _t(df):
    f = lambda v: "–" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def timeline(probs: dict, labels: dict, preds: dict, fps: dict, path, n=4):
    plt = _plt()
    vids = list(probs)[:n]
    if not vids:
        return
    fig, axs = plt.subplots(len(vids), 1, figsize=(11, 1.5 * len(vids)), squeeze=False)
    for ax, v in zip(axs[:, 0], vids):
        t = np.arange(len(probs[v])) / fps[v] / 60
        ax.fill_between(t, 0, labels[v], color="#2ecc71", alpha=.35, step="mid", label="annotated")
        ax.plot(t, probs[v], color="#2c3e50", lw=.7, label="P(bowling)")
        for s, e in preds[v]:
            ax.axvspan(s / fps[v] / 60, e / fps[v] / 60, ymin=.9, ymax=1, color="#c0392b")
        ax.set_ylim(0, 1.05); ax.set_ylabel(v[-14:], fontsize=7)
    axs[-1, 0].set_xlabel("minutes (red bars = detected deliveries)")
    axs[0, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def curves(dels, table: pd.DataFrame, cfg, path, n=6):
    plt = _plt()
    t = table[table.reliable & np.isfinite(table.extension_deg)].sort_values("extension_deg", ascending=False)
    pick = list(t.id[:n // 2]) + list(t.id[-(n - n // 2):]) if len(t) > n else list(t.id)
    if not pick:
        return
    fig, axs = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3), squeeze=False)
    for ax, i in zip(axs[0], pick):
        d, row = dels[i], table.set_index("id").loc[i]
        use3 = row.method == "3d"
        r = analyse(d["w3d"] if use3 else d["kp2d"], d["vis3d"] if use3 else d["sc2d"], MP if use3 else COCO, d["fps"],
                    row.arm, cfg.smooth_frames, cfg.icc_limit_deg, cfg.min_visibility if use3 else 0.3)
        if "curve_flex" not in r:
            continue
        x = (np.arange(len(r["curve_flex"])) - r["br"]) / d["fps"]
        ax.plot(x, r["curve_flex"], label="elbow flexion")
        ax.plot(x, r["curve_elev"], "--", lw=.8, label="upper-arm elevation")
        if r["uah"] >= 0:
            ax.axvline((r["uah"] - r["br"]) / d["fps"], color="orange", lw=1, label="UAH")
        ax.axvline(0, color="red", lw=1, label="release")
        ax.set_xlim(-0.6, 0.3); ax.set_title(f"#{i} ext {row.extension_deg:.1f}° ({row.method})", fontsize=8)
        ax.set_xlabel("s from release")
    axs[0, 0].set_ylabel("degrees"); axs[0, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def stick(d, row, path):
    """Skeleton-only view (no video pixels) of one delivery: bowling arm around release, 2-D."""
    plt = _plt()
    kp = d["kp2d"]
    br = int(row.br_frame - d["first_frame"]) if row.br_frame >= 0 else len(kp) // 2
    idx = [t for t in range(max(0, br - 8), min(len(kp), br + 4), 2)]
    edges = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    fig, axs = plt.subplots(1, len(idx), figsize=(1.6 * len(idx), 2.8), squeeze=False)
    red = {(5, 7), (7, 9)} if row.arm == "left" else {(6, 8), (8, 10)}
    for ax, t in zip(axs[0], idx):
        k = kp[t]
        for a, b in edges:
            ax.plot(k[[a, b], 0], k[[a, b], 1], color="#c0392b" if (a, b) in red else "#555", lw=2)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{(t - br) / d['fps']:+.2f}s", fontsize=7)
    fig.suptitle(f"delivery #{row.id}: bowling arm in red (release at 0 s)", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def hist(table, cfg, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for c, lbl in (("ext_2d", "2-D (RTMPose)"), ("ext_3d", "3-D (MediaPipe world)")):
        v = table.loc[table.reliable, c].dropna() if c in table else []
        if len(v):
            ax.hist(v, bins=np.arange(0, 61, 2.5), alpha=.55, label=f"{lbl}, n={len(v)}")
    ax.axvline(cfg.icc_limit_deg, color="red", ls="--", label=f"ICC limit {cfg.icc_limit_deg:g}°")
    ax.set_xlabel("estimated elbow extension (°)"); ax.set_ylabel("deliveries"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def build(out: Path, s, videos, det_res, det_by_video, table) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    cfg = s["config"]
    rel = table[table.reliable] if len(table) else table
    summ = table.groupby(["split", "window_source"]).agg(
        deliveries=("id", "count"), reliable=("reliable", "sum"),
        median_ext_deg=("extension_deg", "median"), above_limit=("above_limit", "sum"),
        median_phase_frames=("phase_frames", "median")).reset_index() if len(table) else table
    agree = table.heuristic_agrees.dropna() if "heuristic_agrees" in table else pd.Series([], dtype=float)
    rel_err = table.release_error_frames.dropna() if "release_error_frames" in table else pd.Series([], dtype=float)
    md = f"""# Results — Cricket bowling action analyzer

Data: DeepSportradar cricket bowl-release dataset (ACM MMSports 2023; CC BY-NC-ND 4.0, research only):
{len(videos)} broadcast videos ({', '.join(f'{k}: {v}' for k, v in videos.split.value_counts().items())}),
{int(videos.fps.median())} fps median. Only aggregate numbers and skeleton plots are published here.

## A · Where are the deliveries? (temporal detector)
Frozen `{cfg['backbone']}` features every {cfg['frame_stride']} frames → TCN + BiGRU → per-frame P(bowling) →
segments. Post-processing tuned on the {cfg['val_videos']} validation video(s): threshold {s['postproc']['threshold']},
minimum length {s['postproc']['min_len_s']} s, merge gap {s['postproc']['merge_gap_s']} s. Metric: Panoptic Quality
(official challenge metric, IoU > 0.5).

{_t(det_res)}

![timeline](figures/timeline.png)

Per test video:

{_t(det_by_video)}

## B · Elbow extension (ICC {cfg['icc_limit_deg']:g}° rule, screening only)
For each delivery window: YOLOX + RTMPose for every person, IoU tracking, bowler = annotated bowler box (if given)
else the track whose wrist rises highest above the shoulder; MediaPipe world landmarks (3-D, metres) on the bowler
crop. Release = highest wrist of the bowling arm, UAH = upper arm crossing the horizontal before it; extension =
max flexion between UAH and release − flexion at release. `reliable` needs ≥ 3 frames between UAH and release
and visible arm joints.

{_t(summ)}

{f"Bowler choice: the heuristic picks the annotated bowler in **{agree.mean():.0%}** of {len(agree)} annotated deliveries." if len(agree) else ""}
{f"Estimated release vs annotated release frame: median |error| **{rel_err.abs().median():.1f} frames** (n={len(rel_err)})." if len(rel_err) else ""}

![hist](figures/extension_hist.png)
![curves](figures/angle_curves.png)
![stick](figures/stick.png)

Reliable deliveries above {cfg['icc_limit_deg']:g}°: **{int(rel.above_limit.sum()) if len(rel) else 0} of {len(rel)}**.

**Read this before using a number:** broadcast video at {int(videos.fps.median())} fps leaves only a few frames
between UAH and release, a single camera hides the elbow plane, and pose models are not trained on bowling arms.
A flag here means "worth a proper lab test", never "illegal action". The ICC test uses 3-D motion capture.

---
Runtime {s['runtime_min']} min.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
    return md
