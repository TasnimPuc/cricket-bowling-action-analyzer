"""videos -> frozen CNN features (cached) -> temporal bowling-window detector (resumable) -> PQ on the test videos
vs a per-frame baseline -> pose in every delivery window (cached per video) -> elbow extension -> report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import analysis, data, detector, report
from .config import Config
from .detector import history

log = logging.getLogger("cricket")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config, root=None, pose_runner=None, backbone_fn=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d in ("figures", "model", "report", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% Dataset | All 40 videos: 18 train + 8 test with annotations, 14 challenge videos (labels hidden; used for inference only).
    # show: videos.groupby("split").agg(videos=("video", "count"), minutes=("minutes", "sum"), fps=("fps", "median"), actions=("actions", "sum"))
    videos = data.catalogue(root or data.find_root(cfg))
    infos = [data.video_info(p) for p in videos.path]
    videos = videos.assign(**{k: [i[k] for i in infos] for k in ("frames", "fps", "width", "height")})
    videos["minutes"] = videos.frames / videos.fps / 60
    labels, release, bowler_boxes = {}, {}, {}
    for r in videos.itertuples(index=False):
        if r.ann:
            labels[r.video], release[r.video], bowler_boxes[r.video] = data.read_annotation(r.ann, r.frames)
    videos["actions"] = [len(data.segments(labels[v], merge_gap=2)) if v in labels else 0 for v in videos.video]
    if not videos.actions[videos.split == "train"].sum():
        import json as _j
        a = videos.ann[videos.ann != ""]
        keys = list(_j.loads(open(a.iloc[0]).read()).keys()) if len(a) else []
        raise RuntimeError(f"no bowling events parsed from the training annotations (top-level keys: {keys}); "
                           "check src/data.py::read_annotation against the JSON format")
    videos.drop(columns=["path", "ann"]).to_csv(out / "tables" / "videos.csv", index=False)

    # %% Frame features | Frozen ImageNet CNN on every 2nd frame, cached per video in the bucket (a restart never decodes a video twice).
    # show: {"videos": len(feats), "feature_dim": int(next(iter(feats.values())).shape[1]), "strided_frames": int(sum(len(f) for f in feats.values()))}
    from .features import backbone, features_for
    _bb = {}

    def bb():
        if "m" not in _bb:
            _bb["m"] = backbone_fn() if backbone_fn else backbone(cfg.backbone, device)
        return _bb["m"]
    feats = {r.video: features_for(cfg, r.video, r.path, r.frames, out, store, bb, device) for r in videos.itertuples(index=False)}
    _bb.clear()

    # %% Train the window detector (resumable) | TCN + BiGRU on windows of strided features; every epoch is checkpointed to the bucket. Best epoch = validation PQ (★).
    # show: history(out / "ckpt").tail(12)
    st = cfg.frame_stride
    labs_s = {v: labels[v][::st].astype(np.float32) for v in labels}
    for v in labs_s:
        labs_s[v] = labs_s[v][:len(feats[v])]
    fps = dict(zip(videos.video, videos.fps))
    tr_all = sorted(videos.video[videos.split == "train"])
    rng = np.random.default_rng(cfg.seed)
    val_v = sorted(rng.choice(tr_all, min(cfg.val_videos, max(1, len(tr_all) - 1)), replace=False).tolist())
    train_v = [v for v in tr_all if v not in val_v]
    test_v = sorted(videos.video[videos.split == "test"])
    model, best_epoch = detector.train(cfg, feats, labs_s, train_v, val_v, {v: labels[v] for v in val_v}, fps,
                                       out / "ckpt", store, device)

    # %% Evaluate the detector | Post-processing tuned on the validation videos, then Panoptic Quality on the 8 official test videos, against a per-frame logistic-regression baseline.
    # show: det_res
    nfr = dict(zip(videos.video, videos.frames))
    prob = {v: detector.to_frames(detector.infer(model, feats[v], device), nfr[v], st) for v in feats}
    base_fn = detector.baseline(feats, labs_s, train_v)
    bprob = {v: detector.to_frames(base_fn(feats[v]), nfr[v], st) for v in val_v + test_v}
    pp, _ = detector.tune({v: prob[v] for v in val_v}, {v: labels[v] for v in val_v}, fps, cfg)
    bpp, _ = detector.tune({v: bprob[v] for v in val_v}, {v: labels[v] for v in val_v}, fps, cfg)
    preds = {v: detector.post(prob[v], fps[v], pp["threshold"], pp["min_len_s"], pp["merge_gap_s"]) for v in feats}
    rows, per_video = [], []
    for name, P, q in (("TCN+BiGRU (ours)", prob, pp), ("per-frame LogReg (baseline)", bprob, bpp)):
        for split, vs in (("validation", val_v), ("test", test_v)):
            r = [detector.pq(detector.post(P[v], fps[v], q["threshold"], q["min_len_s"], q["merge_gap_s"]),
                             data.segments(labels[v], merge_gap=2)) for v in vs]
            fr = np.concatenate([P[v] >= q["threshold"] for v in vs]), np.concatenate([labels[v] for v in vs]) == 1
            f1 = 2 * (fr[0] & fr[1]).sum() / max(fr[0].sum() + fr[1].sum(), 1)
            rows.append(dict(model=name, split=split, videos=len(vs), frame_f1=float(f1), **detector.pq_sum(r)))
            if split == "test" and name.startswith("TCN"):
                per_video = [dict(video=v, **x) for v, x in zip(vs, r)]
    det_res, det_by_video = pd.DataFrame(rows), pd.DataFrame(per_video)
    det_res.to_csv(out / "tables" / "detector.csv", index=False)
    report.timeline({v: prob[v] for v in test_v}, {v: labels[v] for v in test_v}, preds, fps,
                    out / "figures" / "timeline.png")

    # %% Pose + elbow angles | Each delivery window (annotated for train/test, detected for the 14 challenge videos): RTMPose for every person, bowler track, MediaPipe 3-D on the bowler; cached per video in the bucket.
    # show: table.groupby(["split", "method"]).agg(deliveries=("id", "count"), reliable=("reliable", "sum"), median_ext=("extension_deg", "median"), above_limit=("above_limit", "sum"))
    plan = []
    for r in videos.itertuples(index=False):
        if r.split not in cfg.analyse:
            continue
        if r.video in labels:
            w, src = data.segments(labels[r.video], merge_gap=2), "annotated"
        else:
            w, src = preds[r.video], "detected"
        if w:
            plan.append(dict(video=r.video, path=r.path, split=r.split, fps=r.fps, windows=w, source=src))
    plan = pd.DataFrame(plan)
    if cfg.max_deliveries and len(plan):
        keep, n = [], 0
        for i, w in enumerate(plan.windows):
            if n < cfg.max_deliveries:
                plan.at[i, "windows"] = w[:cfg.max_deliveries - n]
                n += len(plan.at[i, "windows"])
                keep.append(i)
        plan = plan.loc[keep].reset_index(drop=True)
    _pr = {}

    def runner():
        if "r" not in _pr:
            if pose_runner is not None:
                _pr["r"] = pose_runner
            else:
                from .pose import PoseRunner
                _pr["r"] = PoseRunner(cfg, device.type)
        return _pr["r"]
    rel_gt = {}
    for v, rf in release.items():
        for s, e in data.segments(labels[v], merge_gap=2):
            f = np.flatnonzero(rf[s:e + 1])
            if len(f):
                rel_gt[(v, s)] = s + int(np.median(f))
    dels = analysis.deliveries(cfg, plan, out, store, runner, bowler_boxes) if len(plan) else []
    table = analysis.measure(dels, cfg, rel_gt)
    table.to_csv(out / "tables" / "deliveries.csv", index=False)
    if len(table):
        report.hist(table, cfg, out / "figures" / "extension_hist.png")
        report.curves(dels, table, cfg, out / "figures" / "angle_curves.png")
        ok = table[table.reliable]
        if len(ok):
            row = ok.iloc[(ok.extension_deg - ok.extension_deg.median()).abs().argmin()]
            report.stick(dels[int(row.id)], row, out / "figures" / "stick.png")

    # %% Export + report | `.pth` detector (with post-processing), tables, report; optional Hub upload; copy to the bucket.
    md = out / "model"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "d_in": int(next(iter(feats.values())).shape[1]), "hidden": cfg.hidden, "backbone": cfg.backbone,
                "frame_stride": st, "img_size": cfg.img_size, "postproc": pp, "best_epoch": best_epoch,
                "licence_note": "trained on CC BY-NC-ND 4.0 data: research / non-commercial use"}, md / "bowl_window_detector.pth")
    summary = dict(best_epoch=best_epoch, postproc=pp, detector=det_res.to_dict("records"),
                   deliveries=int(len(table)), reliable=int(table.reliable.sum()) if len(table) else 0,
                   runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))
    report.build(out, summary, videos, det_res, det_by_video, table)
    import shutil
    for n in ("deliveries", "detector", "videos"):
        shutil.copy(out / "tables" / f"{n}.csv", out / "report" / f"{n}.csv")
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        summary["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(md / "bowl_window_detector.pth", f"runs/{cfg.run_name}/model/bowl_window_detector.pth")
    t = det_res[(det_res.split == "test") & det_res.model.str.startswith("TCN")]
    log.info("DONE in %.1f min | test PQ %.3f | %d deliveries (%d reliable)", summary["runtime_min"],
             float(t.pq.iloc[0]) if len(t) else float("nan"), summary["deliveries"], summary["reliable"])
    return summary
