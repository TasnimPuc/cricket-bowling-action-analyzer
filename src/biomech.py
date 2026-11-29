"""Elbow-extension measurement in the spirit of the ICC 15° rule.

ICC: elbow extension = the elbow's flexion at the instant the upper arm reaches the horizontal (UAH) ... or the
largest flexion between UAH and ball release (BR) ... minus the flexion at BR. Flexion = 180° - the interior
angle shoulder-elbow-wrist. The ICC measures this with 3-D marker motion capture at >= 250 Hz; broadcast video
(25-50 fps, one camera) can only *screen* actions, so every result carries its frame count and pose quality.

Landmarks: COCO-17 (RTMPose, image pixels) and MediaPipe-33 world landmarks (metres, y pointing down).
"""
from __future__ import annotations

import numpy as np

COCO = dict(l_sh=5, r_sh=6, l_el=7, r_el=8, l_wr=9, r_wr=10, l_hip=11, r_hip=12)
MP = dict(l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16, l_hip=23, r_hip=24)


def interior(a, b, c):
    """Angle at b (degrees) for [...,D] point arrays; nan if any point missing."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def flexion(sh, el, wr):
    return 180.0 - interior(sh, el, wr)


def elevation(sh, el):
    """Upper-arm elevation above the horizontal in degrees (y axis points down in both landmark sets)."""
    d = el - sh
    return np.degrees(np.arcsin(np.clip(-d[..., 1] / (np.linalg.norm(d, axis=-1) + 1e-9), -1, 1)))


def smooth(x, k=5):
    """nan-aware moving median (k odd), then 3-tap mean; gaps of up to k//2 frames are filled."""
    x = np.asarray(x, np.float64)
    if k <= 1 or len(x) < 3:
        return x
    h = k // 2
    pad = np.pad(x, h, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-nan windows -> nan
        m = np.nanmedian(win, axis=1)
        out = np.nanmean(np.lib.stride_tricks.sliding_window_view(np.pad(m, 1, mode="edge"), 3), axis=1)
    out[~np.isfinite(m)] = np.nan
    return out


def arm_points(kp, idx, side):
    s = "l" if side == "left" else "r"
    return kp[:, idx[f"{s}_sh"]], kp[:, idx[f"{s}_el"]], kp[:, idx[f"{s}_wr"]]


def torso(kp, idx):
    sh = (kp[:, idx["l_sh"]] + kp[:, idx["r_sh"]]) / 2
    hp = (kp[:, idx["l_hip"]] + kp[:, idx["r_hip"]]) / 2
    return np.linalg.norm(sh - hp, axis=-1)


def wrist_height(kp, idx, side):
    """Wrist height above the shoulder in torso lengths (positive = above)."""
    sh, _, wr = arm_points(kp, idx, side)
    return (sh[:, 1] - wr[:, 1]) / (np.nanmedian(torso(kp, idx)) + 1e-9)


def bowling_arm(kp, idx):
    hl, hr = wrist_height(kp, idx, "left"), wrist_height(kp, idx, "right")
    ml = np.nanmax(hl) if np.isfinite(hl).any() else -np.inf
    mr = np.nanmax(hr) if np.isfinite(hr).any() else -np.inf
    return "left" if ml > mr else "right"


def analyse(kp, vis, idx, fps, side=None, smooth_k=5, icc=15.0, min_vis=0.5, search_s=1.0):
    """kp [T,K,2|3] landmarks (nan = missing), vis [T,K]. -> dict with UAH/BR frames and elbow extension."""
    kp = np.asarray(kp, np.float64)
    vis = np.asarray(vis, np.float64)
    side = side or bowling_arm(kp, idx)
    sh, el, wr = arm_points(kp, idx, side)
    s = "l" if side == "left" else "r"
    arm_vis = np.nanmean(vis[:, [idx[f"{s}_sh"], idx[f"{s}_el"], idx[f"{s}_wr"]]], 1)
    bad = ~(arm_vis >= min_vis)
    flex = flexion(sh, el, wr)
    elev = elevation(sh, el)
    hgt = wrist_height(kp, idx, side)
    flex[bad], elev[bad], hgt[bad] = np.nan, np.nan, np.nan
    flex, elev, hgt = smooth(flex, smooth_k), smooth(elev, smooth_k), smooth(hgt, smooth_k)
    out = dict(arm=side, frames=len(kp), fps=fps, mean_arm_visibility=float(np.nanmean(arm_vis)) if len(kp) else np.nan,
               br=-1, uah=-1, phase_frames=0, flex_uah=np.nan, flex_max=np.nan, flex_br=np.nan, extension_deg=np.nan,
               reliable=False, note="")
    if not np.isfinite(hgt).any():
        out["note"] = "bowling arm not visible"
        return out
    br = int(np.nanargmax(hgt))                                 # ball release ~ highest wrist in the delivery swing
    n_back = int(round(search_s * fps))
    uah = -1
    for t in range(br, max(-1, br - n_back - 1), -1):
        if np.isfinite(elev[t]) and elev[t] < 0:
            uah = t + 1
            break
    out.update(br=br, curve_flex=flex, curve_elev=elev, curve_height=hgt)
    if uah < 0 or uah > br:
        out["note"] = "upper-arm-horizontal not found before release"
        return out
    seg = flex[uah:br + 1]
    if not np.isfinite(seg).any() or not np.isfinite(flex[br]):
        out["note"] = "elbow angle missing in the UAH-BR phase"
        return out
    fmax = float(np.nanmax(seg))
    ext = max(0.0, fmax - float(flex[br]))
    phase = br - uah + 1
    reliable = phase >= 3 and out["mean_arm_visibility"] >= min_vis
    out.update(uah=uah, phase_frames=phase, flex_uah=float(flex[uah]), flex_max=fmax, flex_br=float(flex[br]),
               extension_deg=ext, reliable=bool(reliable), above_limit=bool(ext > icc),
               note="" if reliable else f"only {phase} frame(s) between UAH and release at {fps:.0f} fps")
    return out
