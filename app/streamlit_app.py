"""Streamlit: upload a clip of ONE delivery -> pose -> elbow flexion curve -> extension vs the ICC 15° limit.

    streamlit run app/streamlit_app.py
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import cv2
import numpy as np
import streamlit as st

from src.biomech import COCO, MP, analyse
from src.pose import pick_bowler, track

st.set_page_config(page_title="বোলিং অ্যাকশন অ্যানালাইজার", page_icon="🏏", layout="wide")
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


@st.cache_resource
def runner(mode, use3d):
    from src.pose import PoseRunner
    return PoseRunner(SimpleNamespace(pose_mode=mode, max_persons=4, use_mediapipe_3d=use3d, mediapipe_model="full"),
                      "cpu")


st.title("🏏 বোলিং অ্যাকশন অ্যানালাইজার (ICC ১৫° নিয়ম — স্ক্রিনিং)")
st.markdown("একটি ডেলিভারির ছোট ভিডিও দাও (১০ সেকেন্ডের কম; পাশ থেকে তোলা ও বেশি fps হলে ভালো)। "
            "মডেল বোলারের হাত খুঁজে কনুই কতটা সোজা হয়েছে তা মাপবে: **upper arm horizontal → ball release**।")
c1, c2 = st.columns(2)
mode = c1.selectbox("পোজ মডেল", ["lightweight", "balanced"], index=0)
use3d = c2.checkbox("MediaPipe 3-D ব্যবহার করো", value=True)
up = st.file_uploader("ভিডিও", type=["mp4", "mov", "avi", "mkv"])
if up is not None:
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix) as f:
        f.write(up.read()); f.flush()
        cap = cv2.VideoCapture(f.name)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        imgs = []
        while len(imgs) < int(10 * fps):
            ok, img = cap.read()
            if not ok:
                break
            if img.shape[1] > 1280:
                img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])))
            imgs.append(img)
        cap.release()
    r = runner(mode, use3d)
    bar = st.progress(0.0, "পোজ খোঁজা হচ্ছে...")
    frames = []
    for i, img in enumerate(imgs):
        frames.append(r.frame(img))
        bar.progress((i + 1) / len(imgs))
    tracks = track(frames)
    heur, _ = pick_bowler(tracks, len(frames))
    if heur is None:
        st.error("বোলার খুঁজে পাওয়া যায়নি — বোলার পুরো ফ্রেমে স্পষ্ট এমন ভিডিও দাও।")
        st.stop()
    T = len(frames)
    kp, sc = np.full((T, 17, 2), np.nan), np.zeros((T, 17))
    w3, v3 = np.full((T, 33, 3), np.nan), np.zeros((T, 33))
    for t, (box, k, s) in tracks[heur].items():
        kp[t], sc[t] = k, s
        if use3d:
            w3[t], v3[t] = r.world(imgs[t], box)
    r2 = analyse(kp, sc, COCO, fps, None, 5, 15.0, 0.3)
    r3 = analyse(w3, v3, MP, fps, r2["arm"], 5, 15.0, 0.5) if use3d and np.isfinite(w3).any() else None
    res = r3 if (r3 is not None and r3["reliable"]) else r2
    m1, m2, m3, m4 = st.columns(4)
    ext = res["extension_deg"]
    m1.metric("কনুই সোজা হওয়া (extension)", f"{ext:.1f}°" if np.isfinite(ext) else "—")
    m2.metric("বোলিং হাত", "ডান" if res["arm"] == "right" else "বাম")
    m3.metric("UAH→release ফ্রেম", res["phase_frames"])
    m4.metric("পদ্ধতি", "3-D" if res is r3 else "2-D")
    if np.isfinite(ext):
        if not res["reliable"]:
            st.warning(f"নির্ভরযোগ্য নয়: {res['note']}")
        elif ext > 15:
            st.error("১৫°-এর বেশি — ল্যাবে 3-D পরীক্ষা করানো উচিত (এটি চূড়ান্ত রায় নয়)।")
        else:
            st.success("১৫°-এর মধ্যে।")
    else:
        st.warning(res["note"] or "মাপা যায়নি")
    if "curve_flex" in res:
        import pandas as pd
        tt = (np.arange(T) - res["br"]) / fps
        st.line_chart(pd.DataFrame({"elbow flexion (°)": res["curve_flex"], "upper-arm elevation (°)": res["curve_elev"]},
                                   index=np.round(tt, 3)))
        sel = [t for t in (res["uah"], (res["uah"] + res["br"]) // 2, res["br"]) if t >= 0]
        cols = st.columns(len(sel))
        red = {(5, 7), (7, 9)} if res["arm"] == "left" else {(6, 8), (8, 10)}
        for col, t in zip(cols, sel):
            img = imgs[t].copy()
            for a, b in EDGES:
                if np.isfinite(kp[t, [a, b]]).all():
                    cv2.line(img, tuple(int(v) for v in kp[t, a]), tuple(int(v) for v in kp[t, b]),
                             (40, 40, 220) if (a, b) in red else (200, 200, 200), 3)
            col.image(img[:, :, ::-1], caption=f"{'UAH' if t == res['uah'] else 'release' if t == res['br'] else 'মাঝে'} "
                                               f"({(t - res['br']) / fps:+.2f}s)", use_container_width=True)
st.info("সাধারণ ভিডিও (২৫–৬০ fps, একটি ক্যামেরা) দিয়ে ICC-র মতো নির্ভুল মাপ সম্ভব নয়; এটি শুধু প্রাথমিক স্ক্রিনিং।")
