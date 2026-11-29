from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # --- data: DeepSportradar cricket bowl-release dataset (40 broadcast videos; 18 train / 8 test annotated,
    #     14 challenge videos without public labels) ---
    kaggle_dataset: str = "dzambrano/cricket-bowlrelease-dataset"
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])
    seed: int = 42

    # --- stage A: per-frame CNN features + temporal bowling-window detector ---
    frame_stride: int = 2                 # features every 2nd frame (predictions are expanded back to all frames)
    img_size: int = 224
    backbone: str = "efficientnet_b0"     # torchvision, ImageNet weights, frozen
    seq_len: int = 256                    # strided frames per training window
    hidden: int = 192
    epochs: int = 40
    windows_per_epoch: int = 400
    batch_size: int = 16
    lr: float = 1e-3
    val_videos: int = 3                   # held out from the 18 training videos for early stopping + tuning
    min_len_s: tuple = (0.6, 1.0, 1.5)    # post-processing grid (tuned on validation videos for PQ)
    merge_gap_s: tuple = (0.2, 0.5, 1.0)
    thresholds: tuple = (0.3, 0.4, 0.5, 0.6, 0.7)

    # --- stage B: pose + elbow angle inside each delivery window ---
    pose_mode: str = "balanced"           # rtmlib YOLOX + RTMPose: lightweight | balanced | performance
    max_persons: int = 6
    use_mediapipe_3d: bool = True         # MediaPipe world landmarks on the bowler crop (metric 3D)
    mediapipe_model: str = "heavy"        # lite | full | heavy
    pad_s: float = 0.4                    # extra time before/after each window
    analyse: tuple = ("train", "test", "challenge")
    max_deliveries: int = 0               # 0 = all
    smooth_frames: int = 5
    icc_limit_deg: float = 15.0
    min_visibility: float = 0.5

    # --- outputs ---
    work_dir: str = "/kaggle/working/cricket"
    hub_model_repo: str = ""              # e.g. "your-hf-user/cricket-bowl-window-detector" (needs HF_TOKEN secret)
    hub_space_repo: str = ""              # e.g. "your-hf-user/bowling-action-analyzer"   (Streamlit, Docker Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket (same bucket as the other projects) -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "cricket-bowling"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
